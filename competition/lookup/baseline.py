"""Launch the portable lookup evaluator on one Modal H200."""

import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ROOT = Path("/mnt/lookup")
EVALUATOR = "/opt/lookup/evaluate.py"

app = modal.App("inkling-lookup-baseline")
volume = modal.Volume.from_name("inkling-lookup", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"HF_HOME": str(ROOT / "hf")})
    .add_local_file(Path(__file__).with_name("evaluate.py"), EVALUATOR)
)


@app.function(image=image, gpu="H200", volumes={str(ROOT): volume}, timeout=3600)
def run_baseline(seed: int, tables: int, smoke: bool, max_new_tokens: int, mode: str, word_ids: bool):
    run_dir = ROOT / "runs" / uuid4().hex
    fixture = run_dir / "fixture.jsonl"
    command = [sys.executable, EVALUATOR]
    generate = [*command, "generate", "--fixture", str(fixture), "--seed", str(seed),
                "--tables", str(tables), "--mode", mode]
    if smoke:
        generate.append("--smoke")
    subprocess.run(generate, check=True)
    subprocess.run(
        [*command, "score", "--fixture", str(fixture), "--output-dir", str(run_dir),
         "--max-new-tokens", str(max_new_tokens), *(["--word-ids"] if word_ids else [])],
        check=True,
    )
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(image=IMAGE_TAG, seed=seed, tables=tables)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    return summary


@app.local_entrypoint()
def main(tables: int = 1, seed: int = 2718, smoke: bool = True, max_new_tokens: int = 128,
         mode: str = "next-token", word_ids: bool = False):
    if tables < 1 or max_new_tokens < 1:
        raise ValueError("tables and max_new_tokens must be positive")
    if mode not in {"next-token", "generate", "paired"}:
        raise ValueError("mode must be next-token, paired, or generate")
    print(json.dumps(run_baseline.remote(seed, tables, smoke, max_new_tokens, mode, word_ids), indent=2))
