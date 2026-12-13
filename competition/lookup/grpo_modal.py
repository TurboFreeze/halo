"""Run the Inkling lookup offline GRPO experiment on Modal."""

import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import modal

ROOT = Path("/mnt/lookup")
REMOTE = Path("/opt/lookup")
volume = modal.Volume.from_name("inkling-lookup", version=2)

HERE = Path(__file__).resolve().parent
app = modal.App("inkling-lookup-grpo")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env({
    "HF_HOME": str(ROOT / "hf"),
    "PYTHONPATH": "/workspace",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
})
if modal.is_local():
    image = image.add_local_file(
        HERE.parents[1] / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml",
        str(REMOTE / "inkling2-mini-1gpu-lora.yaml"),
    )
    for filename in ("grpo_rollouts.py", "grpo_train.py", "grpo_eval.py", "evaluate.py", "dataset/train.jsonl"):
        image = image.add_local_file(HERE / filename, str(REMOTE / filename))


@app.function(image=image, gpu="H200", volumes={str(ROOT): volume}, timeout=7200)
def run(stage: str, run_id: str, instances: int, steps: int, adapter: str, label: str, rollout_run: str, mixed_only: bool):
    directory = ROOT / "grpo" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Run artifacts: {directory}", flush=True)
    try:
        if stage in {"evaluate", "references"}:
            checkpoints = [("base", ""), ("sft", adapter)] if stage == "references" else [(label, adapter)]
            for name, checkpoint in checkpoints:
                subprocess.run(
                    [sys.executable, str(REMOTE / "grpo_eval.py"), str(directory), name, checkpoint],
                    check=True, cwd="/workspace",
                )
            return str(directory)
        if stage in {"collect", "collect-hard", "smoke", "both", "warm-start"}:
            if (directory / "coverage.json").exists():
                raise FileExistsError(f"Rollouts already exist in {directory}")
            subprocess.run(
                [sys.executable, str(REMOTE / "grpo_rollouts.py"), str(directory), str(instances), adapter,
                 "hard" if stage == "collect-hard" else "original"],
                check=True, cwd="/workspace",
            )
        if rollout_run:
            source = ROOT / "grpo" / rollout_run / "rollouts.jsonl"
            with source.open("rb") as original, (directory / "rollouts.jsonl").open("xb") as copy:
                if mixed_only:
                    groups = [line for line in original if len(set(json.loads(line)["rewards"][stage])) > 1]
                    if len(groups) != steps:
                        raise ValueError(f"Expected one step per eight-completion group, got {len(groups)} groups")
                    copy.writelines(groups)
                    print(f"Retained {len(groups)} mixed-reward groups", flush=True)
                else:
                    copy.write(original.read())
        policies = {"collect": (), "collect-hard": (), "smoke": ("exact", "shaped"), "both": ("exact", "shaped"),
                    "warm-start": ("exact",)}
        for policy in policies.get(stage, (stage,)):
            volume.commit()
            subprocess.run(
                [sys.executable, str(REMOTE / "grpo_train.py"), str(directory), policy, str(steps), adapter],
                check=True, cwd="/workspace",
            )
        if mixed_only and label:
            evaluation = ROOT / "grpo" / "transfer-814207"
            checkpoint = directory / f"{stage}-{steps}" / "adapter" / f"checkpoint-{steps}"
            volume.commit()
            subprocess.run(
                [sys.executable, str(REMOTE / "grpo_eval.py"), str(evaluation), label, str(checkpoint)],
                check=True, cwd="/workspace",
            )
    finally:
        volume.commit()
    return str(directory)


@app.function(image=image, volumes={str(ROOT): volume}, timeout=7200)
def finalize(training_call: str, adapter: str):
    modal.FunctionCall.from_id(training_call).get()
    volume.reload()
    dev = ROOT / "grpo" / "transfer-814207"
    candidates = {
        "sft-grpo-mixed": "sft-mixed-101/exact-101",
        "sft-grpo-hard": "sft-hard-mixed-202/exact-202",
    }

    def shuffled_accuracy(label):
        slices = json.loads((dev / label / "summary.json").read_text())["slices"]
        rows = [row for row in slices if row["style"] == "shuffled"]
        return sum(row["accuracy"] * row["count"] for row in rows) / sum(row["count"] for row in rows)

    scores = {label: shuffled_accuracy(label) for label in candidates}
    selected = max(scores, key=scores.get)
    path = candidates[selected]
    checkpoint = ROOT / "grpo" / path / "adapter" / f"checkpoint-{path.rsplit('-', 1)[1]}"
    directory = ROOT / "grpo" / "final-814210"
    directory.mkdir()
    selection = {"candidate": selected, "dev_scores": scores, "adapter": str(checkpoint), "seed": 814210}
    (directory / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    volume.commit()
    score_final.remote(str(directory), adapter, str(checkpoint))
    return selection


@app.function(image=image, gpu="H200", volumes={str(ROOT): volume}, timeout=3600)
def score_final(destination: str, sft: str, candidate: str, seed: int = 814210):
    Path(destination).mkdir(parents=True, exist_ok=True)
    try:
        for label, adapter in (("base", ""), ("sft", sft), ("selected-grpo", candidate)):
            subprocess.run(
                [sys.executable, str(REMOTE / "grpo_eval.py"), destination, label, adapter, str(seed)],
                check=True, cwd="/workspace",
            )
            volume.commit()
        subprocess.run([sys.executable, str(REMOTE / "grpo_eval.py"), destination], check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(stage: str = "collect", run_id: str = "", instances: int = 10, steps: int = 3, adapter: str = "", label: str = "", rollout_run: str = "", mixed_only: bool = False, submit: bool = False, training_call: str = "", seed: int = 814210, candidate: str = ""):
    if stage == "score-final":
        if not adapter or not candidate or not submit or seed <= 814210:
            raise ValueError("Use --adapter, --candidate, --submit, and a fresh --seed above 814210")
        destination = ROOT / "grpo" / f"final-{seed}"
        call = score_final.spawn(str(destination), adapter, candidate, seed)
        print(json.dumps({"call_id": call.object_id, "seed": seed}), flush=True)
        return
    if training_call:
        if not adapter or not submit:
            raise ValueError("Final evaluation requires --adapter and --submit")
        call = finalize.spawn(training_call, adapter)
        print(json.dumps({"call_id": call.object_id, "run_id": "final-814210"}), flush=True)
        return
    if stage not in {"collect", "collect-hard", "smoke", "both", "exact", "shaped", "evaluate", "references", "warm-start"}:
        raise ValueError("Stage must be collect, collect-hard, smoke, both, exact, shaped, evaluate, references, or warm-start")
    if not 1 <= instances <= 100 or steps < 1:
        raise ValueError("Expected 1–100 instances and at least one step")
    if stage == "evaluate" and not label:
        raise ValueError("--label is required for evaluation")
    if stage in {"references", "warm-start", "collect-hard"} and not adapter:
        raise ValueError("--adapter is required for the SFT checkpoint")
    if rollout_run and stage not in {"exact", "shaped"}:
        raise ValueError("--rollout-run requires --stage exact or shaped")
    if mixed_only and not rollout_run:
        raise ValueError("--mixed-only requires --rollout-run")
    run_id = run_id or uuid4().hex
    print(json.dumps({"stage": stage, "run_id": run_id}), flush=True)
    args = (stage, run_id, instances, steps, adapter, label, rollout_run, mixed_only)
    if submit:
        call = run.spawn(*args)
        print(json.dumps({"call_id": call.object_id, "run_id": run_id}), flush=True)
    else:
        print(run.remote(*args))
