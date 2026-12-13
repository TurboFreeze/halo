"""Score a model on one of the three frozen submission splits."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import evaluate, examples


def fixture(seed):
    items = list(examples(seed, 100, range(7, 11), mode="paired"))
    payload = "".join(json.dumps(item) + "\n" for item in items).encode()
    return items, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(814210, 814211, 814212), default=814210)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision")
    args = parser.parse_args()
    items, payload = fixture(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "fixture.jsonl").write_bytes(payload)
    summary = evaluate(items, args.output_dir, 1, args.adapter, args.adapter_revision,
                       hashlib.sha256(payload).hexdigest())
    for style in ("shuffled", "ordered"):
        rows = [row for row in summary["slices"] if row["style"] == style]
        accuracy = sum(row["accuracy"] * row["count"] for row in rows) / sum(row["count"] for row in rows)
        print(f"{style}: {accuracy:.2%}")


if __name__ == "__main__":
    main()
