"""Collect fixed, full-vocabulary one-token rollouts for Halo offline GRPO."""

import json
import re
import sys
from collections import Counter
from pathlib import Path


def rewards(item, labels, sampled):
    edges = dict(re.findall(r"^(\w+) -> (\w+)$", item["prompt"], re.MULTILINE))
    hops = {}
    current = item["start"]
    while current not in hops:
        hops[current] = len(hops)
        if current not in edges:
            break
        current = edges[current]

    exact, shaped = [], []
    for token in sampled:
        label = labels.get(token)
        correct = float(label == item["expected"])
        hop = hops.get(item["choices"].get(label))
        distance = abs(hop - item["depth"]) if hop is not None else None
        exact.append(correct)
        shaped.append(1.0 if correct else {1: 0.15, None: 0.0}.get(distance, 0.05))
    return {"exact": exact, "shaped": shaped}


def collect(run_dir, count, adapter="", dataset="original"):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    from evaluate import MODEL, REVISION, examples

    source = Path(__file__).parent / "dataset/train.jsonl"
    if dataset == "hard":
        items = [
            dict(item, instance_id=f"hard-{item['table']}", example_id=f"hard-{item['table']}-h{item['depth']}",
                 start=re.search(r"^Start at (\w+)", item["prompt"], re.MULTILINE)[1])
            for item in examples(814209, count, (4, 5, 6), mode="paired", distractor_rows=32, adjacent_choices=True)
            if item["style"] == "shuffled"
        ]
        with (run_dir / "training_fixture.jsonl").open("x") as output:
            for item in items:
                output.write(json.dumps(item) + "\n")
    else:
        items = [json.loads(line) for line in source.read_text().splitlines()]
    # Draw whole instances so every sampled graph contributes every depth and layout.
    generator = torch.Generator().manual_seed(814205)
    instances = sorted({item["instance_id"] for item in items})
    selected = {instances[i] for i in torch.randperm(len(instances), generator=generator)[:count]}
    tokenizer = AutoProcessor.from_pretrained(MODEL, revision=REVISION).tokenizer
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0}, dtype=torch.bfloat16
    ).eval()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).eval()
    rng = torch.Generator(device=model.device).manual_seed(814206)
    coverage = Counter()
    with torch.inference_mode(), (run_dir / "rollouts.jsonl").open("w") as output:
        for item in items:
            if item["instance_id"] not in selected:
                continue
            prompt = [{"role": "user", "content": item["prompt"]}]
            rendered = tokenizer.apply_chat_template(
                [*prompt, {"role": "assistant", "content": "Answer:"}],
                tokenize=False, continue_final_message=True, reasoning_effort=0.0,
            )
            inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(model.device)
            prefix = inputs.input_ids[0].tolist()
            labels = {}
            for label in item["choices"]:
                ids = tokenizer.encode(f"{rendered} {label}", add_special_tokens=False)
                if not rendered.endswith("Answer:") or ids[:-1] != prefix:
                    raise ValueError(f"Unexpected choice tokenization for {item['example_id']}")
                labels[ids[-1]] = label
            logits = model(**inputs, use_cache=False).logits[0, -1].float()
            probabilities = logits.softmax(dim=-1)
            sampled = torch.multinomial(probabilities, 8, replacement=True, generator=rng).tolist()
            scores = rewards(item, labels, sampled)
            coverage["groups"] += 1
            for name, values in scores.items():
                coverage[f"{name}_mixed"] += min(values) < max(values)
            coverage["all_wrong"] += not any(scores["exact"])
            output.write(json.dumps(dict(
                example_id=item["example_id"], depth=item["depth"], style=item["style"],
                prompt=prompt, prompt_ids=prefix, sampled_ids=sampled, rewards=scores,
                sampled_text=[tokenizer.decode([token]) for token in sampled],
            )) + "\n")
    (run_dir / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(dict(coverage), flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
