"""Export aggregate explorer data from the recorded prediction files."""

import argparse
import json
from collections import Counter
from pathlib import Path

MODELS = ("base", "sft", "grpo")
OUTCOMES = ("correct_hop", "prior_hop", "later_hop", "off_chain", "outside_table")


def export(root):
    results = {layout: {} for layout in ("shuffled", "ordered")}
    for model in MODELS:
        transfer_dir = "selected-grpo" if model == "grpo" else model
        sources = [(root / f"five-row-sft/{model}_predictions.jsonl", range(1, 7))]
        sources.extend(
            (root / f"lookup-grpo/final-{seed}/{transfer_dir}/predictions.jsonl", range(7, 11))
            for seed in range(814210, 814213)
        )
        counts = Counter()
        for path, depths in sources:
            with path.open() as rows:
                for line in rows:
                    row = json.loads(line)
                    if row["depth"] in depths:
                        counts[row["style"], row["depth"], row["outcome"]] += 1
        for layout, hops in results.items():
            for hop in range(1, 11):
                values = [counts[layout, hop, outcome] for outcome in OUTCOMES]
                if sum(values) != (100 if hop <= 6 else 300):
                    raise ValueError(f"Unexpected case count for {layout}, hop {hop}, {model}")
                hops.setdefault(hop, {})[model] = values
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.results_dir), indent=2))
