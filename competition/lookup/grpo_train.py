"""Run Halo's offline trainer with the exact token IDs from the rollout policy."""

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch


def train(directory, policy, steps, adapter, recipe=None):
    import torch
    import yaml
    from safetensors.torch import load_file

    from evaluate import REVISION
    from halo.trainers.grpo.offline import group_rows

    repo = Path(__file__).resolve().parents[2]
    if not (repo / "scripts/training/grpo/offline.py").is_file():
        repo = Path("/workspace")
    sys.path.insert(0, str(repo / "scripts/training/grpo"))
    import offline

    output = directory / f"{policy}-{steps}"
    output.mkdir()
    groups = [json.loads(line) for line in (directory / "rollouts.jsonl").read_text().splitlines()]
    if not any(len(set(group["rewards"][policy])) > 1 for group in groups):
        raise ValueError(f"No mixed reward groups for {policy}")
    dataset = output / "groups.jsonl"
    # Carry sampled IDs through the script's rendered-text interface. This preserves
    # tokens that cannot round-trip through text and prevents the trainer appending EOS.
    with dataset.open("w") as stream:
        for index, group in enumerate(groups):
            stream.write(json.dumps({
                "prompt": group["prompt"],
                "completions": [[{"role": "assistant", "content": text}] for text in group["sampled_text"]],
                "rewards": group["rewards"][policy],
                "rollout_index": index,
            }) + "\n")

    def render(row, **kwargs):
        group = groups[row["rollout_index"]]
        return {"prompt": json.dumps(group["prompt_ids"]),
                "completions": [str(token) for token in group["sampled_ids"]]}

    def tokenize(prompt, completions, tokenizer, *, max_prompt_length, max_completion_length, **kwargs):
        prefix = json.loads(prompt)
        if len(prefix) > max_prompt_length or max_completion_length != 1:
            raise ValueError("Offline GRPO caps must preserve the complete prefix and sampled token")
        return prefix, [[int(token)] for token in completions]

    if recipe:
        config = yaml.safe_load(Path(recipe).read_text())
        if config["max_steps"] != steps:
            raise ValueError("Steps must match the pinned recipe")
        config.update(dataset=[str(dataset)], output_dir=str(output / "adapter"))
    else:
        recipe = Path(__file__).with_name("inkling2-mini-1gpu-lora.yaml")
        if not recipe.is_file():
            recipe = repo / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
        sft = yaml.safe_load(recipe.read_text())
        options = ("model_name_or_path", "pad_token", "moe_balancing", "use_peft",
                   "lora_dropout", "lora_target_modules", "gradient_checkpointing_kwargs")
        config = {key: sft[key] for key in options}
        config.update(
            dataset=[str(dataset)], model_revision=REVISION, test_size=None,
            dataset_num_proc=1, generate_eval_examples=False, max_prompt_length=1024,
            max_completion_length=1, kl_beta=0.0, advantage_method="z_norm",
            drop_degenerate_groups=False, per_device_train_batch_size=1,
            gradient_accumulation_steps=8, gradient_checkpointing=True, max_steps=steps,
            learning_rate=1e-5, lr_scheduler_type="constant", logging_steps=1,
            output_dir=str(output / "adapter"), report_to="none", eval_strategy="no",
            save_strategy="steps", save_steps=min(25, steps), save_total_limit=2,
            logging_nan_inf_filter=False,
        )
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    original_run = offline.run_trainer

    def run_trainer(trainer, *args, **kwargs):
        if adapter:
            from peft import set_peft_model_state_dict

            result = set_peft_model_state_dict(
                trainer.model, load_file(Path(adapter) / "adapter_model.safetensors")
            )
            if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
                raise ValueError(f"SFT adapter did not load cleanly: {result.unexpected_keys}")
        return original_run(trainer, *args, **kwargs)

    sys.argv = [offline.__file__, str(config_path)]
    with (patch.object(offline, "render_offline_grpo_row", render),
          patch.object(group_rows, "tokenize_prompt_completions", tokenize),
          patch.object(offline, "run_trainer", run_trainer)):
        offline.with_distributed_teardown(offline.main)()

    checkpoint = output / "adapter" / f"checkpoint-{steps}"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    losses = [entry["loss"] for entry in state["log_history"] if "loss" in entry]
    weights = load_file(checkpoint / "adapter_model.safetensors")
    initial = load_file(Path(adapter) / "adapter_model.safetensors") if adapter else {}
    changed = any(
        not torch.equal(weight, initial.get(name, torch.zeros_like(weight)))
        for name, weight in weights.items() if ".lora_B." in name
    )
    if len(losses) != steps or not all(map(math.isfinite, losses)) or not changed:
        raise RuntimeError(f"Adapter audit failed: losses={losses}, LoRA B changed={changed}")
    print(f"Verified {steps} finite losses and changed LoRA B weights in {checkpoint}", flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], *sys.argv[5:])
