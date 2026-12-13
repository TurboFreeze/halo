"""Reproduce the base-versus-GRPO held-out lookup comparison on one GPU."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SEEDS = (814210, 814211, 814212)
ADAPTER = "TurboFreeze/inkling-2-mini-lookup-grpo"
REVISION = "0eff6af9fca0f66830c8d3fb73a2dc126a4ab047"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("lookup-reproduction"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    evaluator = Path(__file__).with_name("submission_eval.py")
    started = time.monotonic()
    runs = {}
    environment = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}
    for seed in SEEDS:
        runs[seed] = {}
        for arm, adapter_args in (
            ("base", []),
            ("grpo", ["--adapter", ADAPTER, "--adapter-revision", REVISION]),
        ):
            output = args.output_dir / f"{seed}-{arm}"
            subprocess.run(
                [sys.executable, str(evaluator), "--seed", str(seed),
                 "--output-dir", str(output), *adapter_args],
                check=True, env=environment,
            )
            runs[seed][arm] = json.loads((output / "summary.json").read_text())
        if runs[seed]["base"]["fixture_sha256"] != runs[seed]["grpo"]["fixture_sha256"]:
            raise RuntimeError(f"Fixtures differ between arms for seed {seed}")

    def accuracy(summaries, style):
        slices = [row for summary in summaries for row in summary["slices"] if row["style"] == style]
        return sum(row["accuracy"] * row["count"] for row in slices) / sum(row["count"] for row in slices)

    results = {
        style: {
            arm: {
                "per_seed": {seed: accuracy([runs[seed][arm]], style) for seed in SEEDS},
                "pooled": accuracy([runs[seed][arm] for seed in SEEDS], style),
            }
            for arm in ("base", "grpo")
        }
        for style in ("shuffled", "ordered")
    }
    results["elapsed_seconds"] = time.monotonic() - started
    report = json.dumps(results, indent=2)
    (args.output_dir / "comparison.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
