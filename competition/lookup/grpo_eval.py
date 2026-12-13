"""Score lookup checkpoints on fresh paired graphs and compare exact accuracy."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from evaluate import evaluate, examples


def score(directory, label, adapter, seed=814207):
    fixture = directory / "fixture.jsonl"
    items = list(examples(seed, 100, range(7, 11), mode="paired"))
    payload = "".join(json.dumps(item) + "\n" for item in items)
    fixture.write_text(payload)
    evaluate(items, directory / label, 1, adapter or None, None,
             hashlib.sha256(payload.encode()).hexdigest())


def compare(directory):
    import numpy as np

    predictions = {}
    fixtures = set()
    for path in sorted(directory.glob("*/predictions.jsonl")):
        summary = json.loads(path.with_name("summary.json").read_text())
        fixtures.add(summary["fixture_sha256"])
        predictions[path.parent.name] = {
            (row["table"], row["style"], row["depth"]): row
            for line in path.read_text().splitlines()
            if (row := json.loads(line))
        }
    if len(fixtures) != 1 or not {"base", "sft"} <= predictions.keys():
        raise ValueError("Expected a shared fixture and both base and SFT references")
    reference = predictions["sft"]
    rng = np.random.default_rng(814208)
    def paired_interval(rows, anchor):
        by_graph = defaultdict(list)
        for key, row in rows.items():
            if row["style"] == "shuffled":
                by_graph[row["table"]].append(int(row["correct"]) - int(anchor[key]["correct"]))
        deltas = np.array([np.mean(values) for values in by_graph.values()])
        bootstrap = rng.choice(deltas, size=(10000, len(deltas)), replace=True).mean(axis=1)
        return float(deltas.mean()), np.quantile(bootstrap, [0.025, 0.975]).tolist()

    report = {}
    for label, rows in predictions.items():
        if rows.keys() != reference.keys():
            raise ValueError(f"Incompatible case IDs for {label}")
        outcomes = defaultdict(int)
        for key, row in rows.items():
            if row["style"] == "shuffled":
                outcomes[row["outcome"]] += 1
        difference, interval = paired_interval(rows, reference)
        difference_base, interval_base = paired_interval(rows, predictions["base"])
        report[label] = {
            "accuracy": outcomes["correct_hop"] / sum(outcomes.values()),
            "difference_vs_base": difference_base,
            "difference_vs_base_ci95": interval_base,
            "difference_vs_sft": difference,
            "difference_vs_sft_ci95": interval,
            "outcomes": dict(outcomes),
        }
    if {"exact", "shaped"} <= predictions.keys():
        difference, interval = paired_interval(predictions["shaped"], predictions["exact"])
        report["shaped_vs_exact"] = {"difference": difference, "ci95": interval}
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if len(sys.argv) == 2:
        compare(directory)
    else:
        score(directory, sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
