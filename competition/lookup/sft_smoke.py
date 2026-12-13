"""Run a three-step Halo SFT smoke test on a single Modal H200."""

import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ROOT = Path("/mnt/lookup")
volume = modal.Volume.from_name("inkling-lookup", create_if_missing=True, version=2)

HERE = Path(__file__).resolve().parent
REMOTE = Path("/opt/lookup")
RECIPE = "inkling2-mini-1gpu-lora.yaml"
app = modal.App("inkling-lookup-sft-smoke")
smoke_image = modal.Image.from_registry(IMAGE_TAG).entrypoint([]).env({
    "HF_HOME": str(ROOT / "hf"),
    "PYTHONPATH": "/workspace",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
})
if modal.is_local():
    for name in ("evaluate.py", "table_baseline.py", "compare_sft.py", "train_smoke.py", "dataset/train.jsonl", "dataset/validation.jsonl", "dataset/test.jsonl"):
        smoke_image = smoke_image.add_local_file(HERE / name, str(REMOTE / name))
    smoke_image = smoke_image.add_local_file(
        HERE.parents[1] / "examples/sft/inkling2" / RECIPE, str(REMOTE / RECIPE)
    )


@app.function(image=smoke_image, gpu="H200", volumes={str(ROOT): volume}, timeout=1800)
def run_smoke():
    import time

    started = time.monotonic()
    run_dir = ROOT / "sft-smoke" / uuid4().hex
    run_dir.mkdir(parents=True)
    print(f"Run artifacts: {run_dir}", flush=True)
    fixture = run_dir / "validation.jsonl"
    with (REMOTE / "dataset/validation.jsonl").open() as source:
        fixture.write_text("".join(line for _, line in zip(range(4), source)))
    try:
        subprocess.run(
            [sys.executable, str(REMOTE / "train_smoke.py"), str(run_dir)],
            check=True,
            cwd="/workspace",
        )
        subprocess.run(
            [sys.executable, str(REMOTE / "evaluate.py"), "score", "--fixture", str(fixture),
             "--output-dir", str(run_dir / "evaluation"), "--adapter",
             str(run_dir / "adapter/checkpoint-3")],
            check=True,
        )
    finally:
        volume.commit()
    return {"run_dir": str(run_dir), "elapsed_seconds": time.monotonic() - started, "image": IMAGE_TAG}


@app.function(image=smoke_image, gpu="H200", volumes={str(ROOT): volume}, timeout=1800)
def run_table_baseline():
    run_dir = ROOT / "table-baseline" / uuid4().hex
    run_dir.mkdir(parents=True)
    print(f"Run artifacts: {run_dir}", flush=True)
    subprocess.run([sys.executable, str(REMOTE / "table_baseline.py"), str(run_dir)], check=True)
    volume.commit()
    return str(run_dir)


@app.function(image=smoke_image, gpu="H200", volumes={str(ROOT): volume}, timeout=7200)
def run_full_sft(baseline_dir: str):
    import time

    started = time.monotonic()
    fixture = ROOT / baseline_dir / "fixture.jsonl"
    if not fixture.is_file():
        raise FileNotFoundError(fixture)
    run_dir = ROOT / "sft-full" / uuid4().hex
    run_dir.mkdir(parents=True)
    print(f"Run artifacts: {run_dir}", flush=True)
    try:
        subprocess.run(
            [sys.executable, str(REMOTE / "train_smoke.py"), str(run_dir), "--full"],
            check=True, cwd="/workspace", timeout=6500,
        )
        volume.commit()
        score_full_sft(run_dir, fixture, "evaluation")
    finally:
        volume.commit()
    return {"run_dir": str(run_dir), "elapsed_seconds": time.monotonic() - started}


def score_full_sft(run_dir, fixture, output_name):
    output_dir = run_dir / output_name
    subprocess.run(
        [sys.executable, str(REMOTE / "evaluate.py"), "score", "--fixture", str(fixture),
         "--output-dir", str(output_dir), "--adapter",
         str(run_dir / "adapter/checkpoint-125")],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(REMOTE / "compare_sft.py"), str(fixture.with_name("predictions.jsonl")),
         str(output_dir / "predictions.jsonl"), str(run_dir / "comparison.json")],
        check=True,
    )


@app.function(image=smoke_image, gpu="H200", volumes={str(ROOT): volume}, timeout=1800)
def rerun_sft_evaluation(baseline_dir: str, sft_dir: str):
    run_dir = ROOT / sft_dir
    fixture = ROOT / baseline_dir / "fixture.jsonl"
    score_full_sft(run_dir, fixture, f"evaluation-{uuid4().hex[:8]}")
    volume.commit()
    return str(run_dir)


@app.function(image=smoke_image, gpu="H200", volumes={str(ROOT): volume}, timeout=1800)
def run_long_hops(run_id: str, adapter_dir: str, tuned: bool):
    run_dir = ROOT / "long-hops" / run_id / ("sft" if tuned else "base")
    run_dir.mkdir(parents=True)
    fixture = run_dir / "fixture.jsonl"
    with (REMOTE / "dataset/test.jsonl").open() as source:
        lines = [line for line in source if 7 <= json.loads(line)["depth"] <= 10]
    if len(lines) != 1600:
        raise RuntimeError(f"Expected 1,600 held-out prompts, got {len(lines)}")
    fixture.write_text("".join(lines))
    adapter = ["--adapter", str(ROOT / adapter_dir / "adapter/checkpoint-125")] if tuned else []
    print(f"Run artifacts: {run_dir}", flush=True)
    subprocess.run(
        [sys.executable, str(REMOTE / "evaluate.py"), "score", "--fixture", str(fixture),
         "--output-dir", str(run_dir), *adapter],
        check=True,
    )
    volume.commit()
    return str(run_dir)


@app.local_entrypoint()
def main(table_baseline: bool = False, full_sft_baseline: str = "", evaluate_sft_dir: str = "", long_hops_adapter: str = ""):
    if long_hops_adapter:
        run_id = uuid4().hex
        print(f"Long-hop run: {run_id}", flush=True)
        result = list(run_long_hops.starmap(
            [(run_id, long_hops_adapter, False), (run_id, long_hops_adapter, True)]
        ))
    elif evaluate_sft_dir:
        if not full_sft_baseline:
            raise ValueError("Supply --full-sft-baseline with --evaluate-sft-dir")
        result = rerun_sft_evaluation.remote(full_sft_baseline, evaluate_sft_dir)
    elif full_sft_baseline:
        result = run_full_sft.remote(full_sft_baseline)
    elif table_baseline:
        result = run_table_baseline.remote()
    else:
        result = run_smoke.remote()
    print(json.dumps(result, indent=2))
