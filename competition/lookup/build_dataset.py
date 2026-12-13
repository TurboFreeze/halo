"""Build deterministic, evaluator-ready lookup dataset splits."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from evaluate import DEPTHS, examples

SPLITS = {
    "train": (100, 814201, range(2, 7)),
    "validation": (100, 814202, range(1, 7)),
    "test": (200, 814203, range(1, 11)),
}


def parse_prompt(prompt):
    rows = re.findall(r"^([A-Z]{4}) -> ([A-Z]{4})$", prompt, re.MULTILINE)
    edges = dict(rows)
    if not edges or len(edges) != len(rows):
        raise ValueError("Missing or ambiguous lookup mappings")
    start, count = re.search(r"^Start at ([A-Z]{4}) and follow exactly (\d+) links\.$",
                            prompt, re.MULTILINE).groups()
    choices = dict(re.findall(r"^([A-E])\. ([A-Z]{4})$", prompt, re.MULTILINE))
    if set(choices) != set("ABCDE") or len(set(choices.values())) != 5:
        raise ValueError("Expected five distinct answer choices")
    depth = int(count)
    path = [start]
    for _ in range(depth):
        path.append(edges[path[-1]])
    return edges, depth, choices, path


def build_split(split, graphs, seed, depths, graph_owners, prompt_hashes):
    pairs = {}
    graph_indices = {}
    counts = Counter()
    lines = []
    # Generate all depths to keep the ten-link graph and option RNG schedule fixed.
    for item in examples(seed, graphs, DEPTHS, mode="paired"):
        if item["depth"] not in depths:
            continue
        edges, depth, choices, path = parse_prompt(item["prompt"])
        if (depth != item["depth"] or choices != item["choices"]
                or path[-1] != item["endpoint"] or choices[item["expected"]] != path[-1]):
            raise ValueError("Rendered prompt disagrees with the answer metadata")
        table, style = item["table"], item["style"]
        instance_id = f"{split}-{table:06d}"
        graph = (path[0], tuple(sorted(edges.items())))
        if graph_owners.setdefault(graph, instance_id) != instance_id:
            raise ValueError("Repeated graph across instances")
        if graph_indices.setdefault(table, graph) != graph:
            raise ValueError("Graph changed within an instance")
        pair = pairs.setdefault((table, depth), {})
        if style in pair:
            raise ValueError("Repeated layout within a pair")
        pair[style] = (path, choices)
        prompt_hash = hashlib.sha256(item["prompt"].encode()).hexdigest()
        if prompt_hash in prompt_hashes:
            raise ValueError("Repeated prompt")
        prompt_hashes.add(prompt_hash)
        counts[style, depth] += 1
        lines.append(json.dumps(dict(
            example_id=f"{instance_id}-h{depth:02d}-{style}",
            instance_id=instance_id,
            **item,
            start=path[0],
            path=path,
        )))

    expected_pairs = {(table, depth) for table in range(graphs) for depth in depths}
    if pairs.keys() != expected_pairs or any(
        set(pair) != {"ordered", "shuffled"} or pair["ordered"] != pair["shuffled"]
        for pair in pairs.values()
    ):
        raise ValueError("Missing or mismatched layout pairs")
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return payload, {
        "graphs": graphs,
        "seed": seed,
        "depths": list(depths),
        "rows": len(lines),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "rows_by_layout_and_depth": {
            style: {str(depth): counts[style, depth] for depth in depths}
            for style in ("ordered", "shuffled")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    for split, (graphs, seed, _) in SPLITS.items():
        parser.add_argument(f"--{split}-graphs", type=int, default=graphs)
        parser.add_argument(f"--{split}-seed", type=int, default=seed)
    args = parser.parse_args()
    manifest = {
        "schema_version": 1,
        "identifier_type": "four-letter IDs",
        "generator": "competition/lookup/build_dataset.py",
        "splits": {},
    }
    graph_owners, prompt_hashes, payloads = {}, set(), {}
    for split, (_, _, depths) in SPLITS.items():
        graphs = getattr(args, f"{split}_graphs")
        seed = getattr(args, f"{split}_seed")
        if graphs < 1:
            parser.error(f"--{split}-graphs must be positive")
        payloads[split], manifest["splits"][split] = build_split(
            split, graphs, seed, depths, graph_owners, prompt_hashes
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, payload in payloads.items():
        (args.output_dir / f"{split}.jsonl").write_bytes(payload)
        print(f"{split}: {manifest['splits'][split]['rows']} rows")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
