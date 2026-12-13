"""Audit the answer-token loss mask and run Halo SFT."""

import json
import sys
from pathlib import Path

REMOTE = Path(__file__).resolve().parent
RECIPE = "inkling2-mini-1gpu-lora.yaml"


def train(run_dir, full=False):
    """Use Halo's trainer and audit its batches before the optimizer sees them."""
    import math
    from itertools import islice
    from unittest.mock import patch

    import torch
    import yaml
    from safetensors.torch import load_file
    from transformers import AutoProcessor

    from evaluate import MODEL, REVISION
    from halo.data.collators.padded import DataCollatorForLanguageModelingWithVarlen

    sys.path.insert(0, "/workspace/scripts/training")
    import sft

    tokenizer = AutoProcessor.from_pretrained(MODEL, revision=REVISION).tokenizer
    train_file = run_dir / "sft.jsonl"
    expected = set()
    with (REMOTE / "dataset/train.jsonl").open() as source, train_file.open("w") as output:
        for line in (source if full else islice(source, 30)):
            row = json.loads(line)
            messages = [{"role": "user", "content": row["prompt"]}]
            prefill = [*messages, {"role": "assistant", "content": "Answer:"}]
            rendered = tokenizer.apply_chat_template(
                prefill, tokenize=False, continue_final_message=True, reasoning_effort=0.0
            )
            prefix = tokenizer.encode(rendered, add_special_tokens=False)
            ids = tokenizer.encode(f"{rendered} {row['expected']}", add_special_tokens=False)
            if not rendered.endswith("Answer:") or ids[:-1] != prefix:
                raise RuntimeError(f"Answer is not one token for {row['example_id']}")
            expected.add(tuple(ids))
            output.write(json.dumps({"messages": messages, "rendered": f"{rendered} {row['expected']}"}) + "\n")

    prepare = sft._prepare_text_data

    def prepare_checked(*args, **kwargs):
        # Preserve the evaluator’s numeric reasoning setting and continuation prefix.
        with patch("halo.data.pipeline.text_rows.tokenize_training_row",
                   lambda row, tokenizer, **kwargs: tokenizer(row["rendered"], add_special_tokens=False)):
            train_set, eval_set, generate_set, collator = prepare(*args, **kwargs)
        if collator is None:
            collator = DataCollatorForLanguageModelingWithVarlen(pad_token_id=tokenizer.pad_token_id)

        def audited_collator(rows):
            batch = collator(rows)
            for ids, mask, labels in zip(
                batch["input_ids"], batch["attention_mask"], batch["labels"], strict=True
            ):
                positions = torch.where(mask.bool())[0]
                target = int(positions[-1])
                if tuple(ids[positions].tolist()) not in expected or labels[target] != ids[target]:
                    raise RuntimeError(
                        f"Expected evaluator tokens, got tail {ids[positions][-12:].tolist()} "
                        f"with target label {labels[target].item()}"
                    )
                # The evaluator supplies the assistant prefill, so exclude it from the loss.
                labels[:target] = -100
                labels[target + 1:] = -100
            return batch

        if full and len(train_set) != 1000:
            raise RuntimeError(f"Expected 1,000 training rows, got {len(train_set)}")
        for dataset in (train_set, eval_set):
            if dataset is not None:
                for row in dataset:
                    audited_collator([row])
        print(f"Verified Halo loss masks against {len(expected)} evaluator prefixes", flush=True)
        return train_set, eval_set, generate_set, audited_collator

    sft._prepare_text_data = prepare_checked
    config = yaml.safe_load((REMOTE / RECIPE).read_text())
    config.pop("assistant_message_template", None)
    steps = 125 if full else 3
    config.update(
        dataset=str(train_file) if full else [str(train_file)], model_revision=REVISION,
        train_on_completions_only=False,
        packing=False, max_length=1024, dataset_num_proc=1, test_size=None if full else 0.1,
        gradient_accumulation_steps=8 if full else 1, warmup_steps=5 if full else 0, max_steps=steps,
        report_to="none", eval_strategy="no", save_strategy="steps", save_steps=25 if full else steps,
        logging_nan_inf_filter=False,
        output_dir=str(run_dir / "adapter"),
    )
    config_path = run_dir / "sft.yaml"
    config_path.write_text(yaml.safe_dump(config))
    sys.argv = [sft.__file__, str(config_path)]
    sft.with_distributed_teardown(sft.main)()

    checkpoint = run_dir / "adapter" / f"checkpoint-{steps}"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    losses = [record["loss"] for record in state["log_history"] if "loss" in record]
    if len(losses) != steps or not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError(f"Expected {steps} finite training losses, got {losses}")
    weights = load_file(checkpoint / "adapter_model.safetensors")
    updates = [weight for name, weight in weights.items() if ".lora_B." in name]
    if not updates or not any(torch.count_nonzero(weight) for weight in updates):
        raise RuntimeError("LoRA B weights are still zero")
    print(f"Training peak allocated GiB: {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
    print(f"Verified {steps} finite training losses and nonzero LoRA updates", flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]), full="--full" in sys.argv[2:])
