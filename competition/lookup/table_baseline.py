"""Generate paired five-row lookup puzzles and score them alongside validation."""

import hashlib
import json
import random
from pathlib import Path

from evaluate import MODEL, REVISION, WORDS, evaluate


def table_examples(seed, instances, words):
    rng = random.Random(seed)
    for index in range(instances):
        names = rng.sample(words, 30)
        paths = [names[offset::5] for offset in range(5)]
        tables = []
        for hop in range(5):
            rows = [f"{path[hop]} -> {path[hop + 1]}" for path in paths]
            rng.shuffle(rows)
            tables.append(f"Table {hop + 1}\n" + "\n".join(rows))
        for depth in range(1, 6):
            options = [path[depth] for path in paths]
            rng.shuffle(options)
            choices = dict(zip("ABCDE", options, strict=True))
            for style, count in (("blog-tables", depth), ("fixed-five-tables", 5)):
                lookup = "\n\n".join(tables[:count])
                choice_text = "\n".join(f"{label}. {word}" for label, word in choices.items())
                yield {
                    "example_id": f"tables-{index:04d}-h{depth:02d}-{style}",
                    "instance_id": f"tables-{index:04d}",
                    "table": index,
                    "depth": depth,
                    "style": style,
                    "identifier_type": "word",
                    "expected": next(label for label, word in choices.items() if word == paths[0][depth]),
                    "endpoint": paths[0][depth],
                    "choices": choices,
                    "prompt": (
                        "Use the numbered tables in order, one table per link.\n"
                        f"{lookup}\n\nStart at {paths[0][0]} and follow exactly {depth} links.\n"
                        f"Options:\n{choice_text}\nReply with only the letter of the endpoint."
                    ),
                }


def baseline(run_dir):
    from transformers import AutoProcessor

    tokenizer = AutoProcessor.from_pretrained(MODEL, revision=REVISION).tokenizer
    words = [
        word for word in WORDS
        if all(len(tokenizer.encode(prefix + word, add_special_tokens=False)) == 1
               for prefix in ("", " "))
    ]
    items = list(table_examples(814204, 100, words))
    validation = Path(__file__).with_name("dataset") / "validation.jsonl"
    items.extend(json.loads(line) for line in validation.read_text().splitlines())
    fixture = run_dir / "fixture.jsonl"
    payload = "".join(json.dumps(item) + "\n" for item in items).encode()
    fixture.write_bytes(payload)
    evaluate(items, run_dir, 128, None, None, hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    import sys

    baseline(Path(sys.argv[1]))
