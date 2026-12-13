"""Compare base Inkling and the lookup SFT adapter on public benchmark samples."""

import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import modal

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/lookup")
volume = modal.Volume.from_name("inkling-lookup", version=2)
app = modal.App("inkling-capability-eval")
image = modal.Image.from_registry(
    "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
).entrypoint([]).env({
    "HF_HOME": str(ROOT / "hf"),
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
})
if modal.is_local():
    image = image.add_local_file(HERE / "evaluate.py", "/opt/lookup/evaluate.py")
SOURCES = {
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy/test"),
    "hellaswag": ("Rowan/hellaswag", "default/validation"),
    "gsm8k": ("openai/gsm8k", "main/test"),
}
ADAPTER = "sft-full/e06aea190c58447387672e8b4b44e09b/adapter/checkpoint-125"
NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def benchmark_rows(count):
    from urllib.request import urlopen

    import pyarrow as pa
    import pyarrow.parquet as pq

    for task, (repo, split) in SOURCES.items():
        url = f"https://huggingface.co/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/{split}/0000.parquet"
        with urlopen(url, timeout=60) as response:
            table = pq.read_table(pa.BufferReader(response.read()))
        indices = sorted(random.Random(814205).sample(range(len(table)), count))
        for index, row in zip(indices, table.take(indices).to_pylist(), strict=True):
            item = {"task": task, "index": index, "source": url}
            if task == "arc_easy":
                choices = row["choices"]
                item.update(prompt=f"Question: {row['question']}\nAnswer:",
                            choices=choices["text"], expected=choices["label"].index(row["answerKey"]))
            elif task == "hellaswag":
                clean = lambda value: " ".join(re.sub(r"\[.*?\]", "", value.replace(" [title]", ". ")).split())
                context = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}"
                item.update(prompt=clean(context), choices=[clean(e) for e in row["endings"]],
                            expected=int(row["label"]))
            else:
                item.update(prompt=row["question"], expected=row["answer"].rsplit("#### ", 1)[1].strip().replace(",", ""))
            yield item


def choice_scores(model, tokenizer, item):
    import torch

    prefix = tokenizer.encode(item["prompt"], add_special_tokens=False)
    sequences = [tokenizer.encode(f"{item['prompt']} {choice}", add_special_tokens=False)
                 for choice in item["choices"]]
    if any(seq[:len(prefix)] != prefix or len(seq) <= len(prefix) for seq in sequences):
        raise ValueError(f"Unexpected token boundary for {item['task']} row {item['index']}")
    width = max(map(len, sequences))
    ids = torch.tensor([seq + [0] * (width - len(seq)) for seq in sequences], device=model.device)
    mask = torch.arange(width, device=model.device) < torch.tensor(
        [len(seq) for seq in sequences], device=model.device
    )[:, None]
    logits = model(input_ids=ids, attention_mask=mask.long(), use_cache=False).logits
    return [
        logits[i, len(prefix) - 1:len(seq) - 1].float().log_softmax(-1)
        .gather(1, ids[i, len(prefix):len(seq), None]).sum().item() / len(choice)
        for i, (seq, choice) in enumerate(zip(sequences, item["choices"], strict=True))
    ]


def math_responses(model, tokenizer, items, max_new_tokens):
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"] + "\nSolve the problem and finish with 'Final answer: <number>'."}],
            add_generation_prompt=True, tokenize=False, reasoning_effort=0.0,
        )
        for item in items
    ]
    inputs = tokenizer(prompts, return_tensors="pt", add_special_tokens=False, padding=True).to(model.device)
    outputs = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


@app.function(image=image, gpu="H200", cpu=4, memory=32768, timeout=2400, retries=0,
              volumes={str(ROOT): volume})
def evaluate_arm(run_id, items, tuned, max_new_tokens=256, batch_size=8, adapter="", label=""):
    import sys

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    sys.path.insert(0, "/opt/lookup")
    from evaluate import MODEL, REVISION

    started = time.monotonic()
    arm = label or ("sft" if tuned else "base")
    folder = ROOT / "capability-eval" / run_id / arm
    folder.mkdir(parents=True)
    tokenizer = AutoProcessor.from_pretrained(MODEL, revision=REVISION).tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0}, dtype=torch.bfloat16
    ).eval()
    if tuned or adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / (adapter or ADAPTER))).eval()

    rows = []
    math = [item for item in items if item["task"] == "gsm8k"]
    with torch.inference_mode(), (folder / "predictions.jsonl").open("w") as output:
        def save(item, predicted, **extra):
            record = dict(item, predicted=predicted, correct=predicted == item["expected"], **extra)
            output.write(json.dumps(record) + "\n")
            output.flush()
            rows.append(record)

        # Verify generation early so a backend incompatibility fails before the likelihood pass.
        for start in range(0, len(math), batch_size):
            batch = math[start:start + batch_size]
            for item, response in zip(batch, math_responses(model, tokenizer, batch, max_new_tokens), strict=True):
                matches = re.findall(rf"(?:final answer\s*:\s*|####\s*)\$?({NUMBER})", response, re.I)
                predicted = matches[-1].replace(",", "") if matches else None
                save(item, predicted, response=response)
            if start % (5 * batch_size) == 0 or start + len(batch) == len(math):
                print(f"{arm}: GSM8K {start + len(batch)}/{len(math)}", flush=True)
        for item in items:
            if item["task"] != "gsm8k":
                scores = choice_scores(model, tokenizer, item)
                save(item, max(range(len(scores)), key=scores.__getitem__), scores=scores)
    volume.commit()
    return {"arm": arm, "elapsed_seconds": time.monotonic() - started,
            "max_new_tokens": max_new_tokens, "batch_size": batch_size, "rows": rows}


def compare(base, sft):
    grouped = defaultdict(list)
    for before, after in zip(base, sft, strict=True):
        if (before["task"], before["index"]) != (after["task"], after["index"]):
            raise ValueError("Benchmark predictions are not paired")
        grouped[before["task"]].append((before, after))
    rng = random.Random(814206)
    summary = {}
    for task, pairs in grouped.items():
        n = len(pairs)
        changes = [int(a["correct"]) - int(b["correct"]) for b, a in pairs]
        draws = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(5000))
        summary[task] = dict(
            n=n, base_accuracy=sum(b["correct"] for b, _ in pairs) / n,
            sft_accuracy=sum(a["correct"] for _, a in pairs) / n,
            difference=sum(changes) / n, ci95=[draws[125], draws[4874]],
            base_parse_failure=sum(b["predicted"] is None for b, _ in pairs) / n,
            sft_parse_failure=sum(a["predicted"] is None for _, a in pairs) / n,
        )
    return summary


@app.local_entrypoint()
def main(output: str, count: int = 200, math_fixture: str = "",
         max_new_tokens: int = 256, batch_size: int = 8, grpo_adapter: str = "", fixture: str = "",
         submit: bool = False):
    if grpo_adapter:
        items = json.loads(Path(fixture).read_text())
        if not items or not submit:
            raise ValueError("GRPO evaluation requires a nonempty fixture and --submit")
        run_id = uuid4().hex
        call = evaluate_arm.spawn(run_id, items, False, max_new_tokens, batch_size,
                                  grpo_adapter, "grpo")
        print(json.dumps({"run_id": run_id, "call_id": call.object_id}), flush=True)
        return
    if math_fixture:
        items = [row for row in json.loads(Path(math_fixture).read_text()) if row["task"] == "gsm8k"]
        if len(items) != count:
            raise ValueError(f"Expected {count} GSM8K items, got {len(items)}")
    else:
        items = list(benchmark_rows(count))
    run_id = uuid4().hex
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "fixture.json").write_text(json.dumps(items, indent=2) + "\n")
    print(f"Benchmark run {run_id}, {len(items)} prompts per checkpoint", flush=True)
    base = evaluate_arm.spawn(run_id, items, False, max_new_tokens, batch_size)
    sft = evaluate_arm.spawn(run_id, items, True, max_new_tokens, batch_size)
    results = {}
    for call in (base, sft):
        result = call.get()
        results[result["arm"]] = result
        (folder / f"{result['arm']}.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = compare(results["base"]["rows"], results["sft"]["rows"])
    (folder / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
