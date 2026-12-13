"""Compare base and SFT predictions with paired bootstrap intervals."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def compare(base_path, tuned_path):
    def read(path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        indexed = {row["example_id"]: row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"Duplicate example IDs in {path}")
        return indexed

    base, tuned = read(base_path), read(tuned_path)
    if base.keys() != tuned.keys():
        raise ValueError("Base and adapter predictions must cover identical examples")
    groups = defaultdict(list)
    for key, first in base.items():
        second = tuned[key]
        if any(first[field] != second[field] for field in ("prompt", "expected", "depth", "style")):
            raise ValueError(f"Mismatched fixture row {key}")
        pair = (first["correct"], second["correct"])
        groups[(first["style"], first["depth"])].append(pair)

    rng = np.random.default_rng(814205)
    results = []
    for (style, depth), pairs in sorted(groups.items()):
        values = np.asarray(pairs, dtype=float)
        deltas = values[:, 1] - values[:, 0]
        samples = rng.integers(len(pairs), size=(10_000, len(pairs)))
        low, high = np.quantile(deltas[samples].mean(axis=1), [0.025, 0.975])
        results.append({
            "style": style,
            "depth": depth,
            "count": len(pairs),
            "base_accuracy": float(values[:, 0].mean()),
            "sft_accuracy": float(values[:, 1].mean()),
            "accuracy_change": float(deltas.mean()),
            "paired_95ci": [float(low), float(high)],
        })
    return results


if __name__ == "__main__":
    import sys

    base, tuned, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(compare(base, tuned), indent=2) + "\n")
