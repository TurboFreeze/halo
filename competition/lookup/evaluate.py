"""Generate lookup fixtures and evaluate Mini with or without a LoRA adapter."""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from statistics import median

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEPTHS = tuple(range(1, 11))
FINAL_LINE = re.compile(r"FINAL: ([A-Z]{4})")


WORDS = """
apple banana orange lemon peach grape cherry mango melon berry plum kiwi
bread cheese butter honey sugar cream rice bean corn wheat flour salt
chair door window floor wall roof room garden house kitchen bedroom
river lake ocean beach island forest mountain valley desert hill field park
horse sheep goat tiger lion bear wolf fox rabbit mouse deer zebra
piano guitar drum flute violin trumpet radio clock phone camera watch mirror
paper pencil notebook book picture basket bottle glass plate bowl spoon
""".split()


def use_words(items, tokenizer):
    identifier = re.compile(r"\b[A-Z]{4}\b")
    words = [
        word for word in WORDS
        if all(len(tokenizer.encode(prefix + word, add_special_tokens=False)) == 1
               for prefix in ("", " "))
    ]
    mappings = {}
    for item in items:
        table = item["table"]
        if table not in mappings:
            names = sorted(set(identifier.findall(item["prompt"])))
            selected = random.Random(8421 + table).sample(words, len(names))
            mappings[table] = dict(zip(names, selected, strict=True))
        mapping = mappings[table]
        yield dict(
            item,
            identifier_type="word",
            prompt=identifier.sub(lambda match: mapping[match[0]], item["prompt"]),
            endpoint=mapping[item["endpoint"]],
            choices={label: mapping[name] for label, name in item["choices"].items()},
        )


def examples(seed, tables, depths, mode="generate", *, distractor_rows=12, adjacent_choices=False):
    rng = random.Random(seed)
    option_rng = random.Random(seed)
    chain_size = max(6, max(depths) + int(adjacent_choices)) + 1
    for table in range(tables):
        ids = rng.sample(range(26**4), chain_size + 2 * distractor_rows)
        names = [
            "".join(chr(65 + (number // 26**place) % 26) for place in (3, 2, 1, 0))
            for number in ids
        ]
        chain, distractors = names[:chain_size], names[chain_size:]
        edges = dict(zip(chain, chain[1:]))
        edges.update(zip(distractors[::2], distractors[1::2], strict=True))
        rows = list(edges.items())
        rng.shuffle(rows)
        rendered = "\n".join(f"{source} -> {target}" for source, target in rows)
        for depth in depths:
            endpoint = chain[0]
            for _ in range(depth):
                endpoint = edges[endpoint]
            if mode in {"next-token", "paired"}:
                alternatives = [name for name in names if name != endpoint]
                adjacent = [chain[depth - 1], chain[depth + 1]] if adjacent_choices else []
                alternatives = [name for name in alternatives if name not in adjacent]
                options = [endpoint, *adjacent, *option_rng.sample(alternatives, 4 - len(adjacent))]
                option_rng.shuffle(options)
                choices = dict(zip("ABCDE", options, strict=True))
                rendered_choices = "\n".join(f"{label}. {name}" for label, name in choices.items())
                layouts = [("next-token", rendered, "Each row maps one ID to the next ID.")]
                if mode == "paired":
                    groups = [[(source, edges[source])] for source in chain[:-1]]
                    for index, source in enumerate(distractors[::2]):
                        groups[index % len(groups)].append((source, edges[source]))
                    row_order = {source: index for index, (source, _) in enumerate(rows)}
                    ordered = "\n\n".join(
                        f"Table {index}\n" + "\n".join(
                            f"{source} -> {target}"
                            for source, target in sorted(group, key=lambda row: row_order[row[0]])
                        )
                        for index, group in enumerate(groups, 1)
                    )
                    layouts = [
                        ("shuffled", rendered, "Each row maps one ID to the next ID."),
                        ("ordered", ordered, "Use the numbered tables in order, one table per link."),
                    ]
                for style, lookup, instructions in layouts:
                    yield {
                        "table": table,
                        "depth": depth,
                        "style": style,
                        "expected": next(label for label, name in choices.items() if name == endpoint),
                        "endpoint": endpoint,
                        "choices": choices,
                        "prompt": (
                            f"{instructions}\n{lookup}\n\n"
                            f"Start at {chain[0]} and follow exactly {depth} links.\n"
                            f"Options:\n{rendered_choices}\n"
                            "Reply with only the letter of the endpoint."
                        ),
                    }
                continue
            for style, instruction in (
                ("direct", "Give only the final line."),
                ("path", "List the visited IDs before the final line."),
            ):
                yield {
                    "table": table,
                    "depth": depth,
                    "style": style,
                    "expected": endpoint,
                    "prompt": (
                        f"Each row maps one ID to the next ID.\n{rendered}\n\n"
                        f"Start at {chain[0]} and follow exactly {depth} links. "
                        f"{instruction} Use the format FINAL: XXXX on the final line, "
                        "where XXXX is the endpoint."
                    ),
                }


def parse_final(response):
    lines = response.strip().splitlines()
    match = FINAL_LINE.fullmatch(lines[-1].strip()) if lines else None
    return match[1] if match else None


OUTCOMES = ("outside_table", "off_chain", "prior_hop", "correct_hop", "later_hop")


def classify_outcome(record):
    """Locate the selected identifier relative to the requested chain endpoint."""
    prompt = record["prompt"]
    selected = record["predicted"]
    if "choices" in record:
        selected = record["choices"].get(selected)
    edges = dict(re.findall(r"^(\w+) -> (\w+)$", prompt, re.MULTILINE))
    current = re.search(r"^Start at (\w+)", prompt, re.MULTILINE)[1]
    for hop in range(len(edges) + 1):
        if current == selected:
            if hop == record["depth"]:
                return "correct_hop"
            return "prior_hop" if hop < record["depth"] else "later_hop"
        if current not in edges:
            break
        current = edges[current]
    if selected in edges or selected in edges.values():
        return "off_chain"
    return "outside_table"


def score_next_token(model, processor, item, messages):
    messages = [*messages, {"role": "assistant", "content": "Answer:"}]
    tokenizer = processor.tokenizer
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        continue_final_message=True,
        reasoning_effort=0.0,
    )
    if not prompt.endswith("Answer:"):
        raise ValueError("Chat template did not preserve the answer prefill")
    inputs = tokenizer(
        prompt, add_special_tokens=False, return_tensors="pt",
        return_offsets_mapping=item.get("identifier_type") == "word",
    )
    if item.get("identifier_type") == "word":
        offsets = inputs.pop("offset_mapping")[0].tolist()
        user_prompt = item["prompt"]
        start = prompt.index(user_prompt)
        words = set(WORDS)
        spans = {(left, right) for left, right in offsets}
        for match in re.finditer(r"\b[a-z]+\b", user_prompt):
            if match[0] in words:
                left, right = start + match.start(), start + match.end()
                if (left, right) not in spans and (left - 1, right) not in spans:
                    raise ValueError(f"Word {match[0]!r} is not one token in context")
    inputs = inputs.to(model.device)
    prefix_ids = inputs["input_ids"][0].tolist()
    labels = {}
    for label in item["choices"]:
        token_ids = tokenizer.encode(f"{prompt} {label}", add_special_tokens=False)
        if len(token_ids) != len(prefix_ids) + 1 or token_ids[:-1] != prefix_ids:
            raise ValueError(f"Choice {label} is not one token after the answer prefix")
        labels[token_ids[-1]] = label
    token_id = model(**inputs, use_cache=False).logits[0, -1].argmax().item()
    predicted = labels.get(token_id)
    return dict(
        item,
        answer_prefix="Answer:",
        response=tokenizer.decode([token_id]),
        token_id=token_id,
        predicted=predicted,
        correct=predicted == item["expected"],
        invalid=predicted is None,
        truncated=False,
        prompt_tokens=len(prefix_ids),
        completion_tokens=1,
    )


def evaluate(items, run_dir, max_new_tokens, adapter, adapter_revision, fixture_sha256, word_ids=False):
    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    run_dir.mkdir(parents=True, exist_ok=True)
    if word_ids:
        items = list(use_words(items, processor.tokenizer))
        with (run_dir / "word_fixture.jsonl").open("w") as output:
            for item in items:
                output.write(json.dumps(item) + "\n")
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0}, dtype=torch.bfloat16
    ).eval()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision).eval()
    loaded = time.monotonic()
    predictions = []
    with torch.inference_mode(), (run_dir / "predictions.jsonl").open("w") as output:
        for item in items:
            case_started = time.perf_counter()
            messages = [{"role": "user", "content": [{"type": "text", "text": item["prompt"]}]}]
            if "choices" in item:
                record = score_next_token(
                    model, processor, item, [{"role": "user", "content": item["prompt"]}],
                )
            else:
                inputs = processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)
                prompt_tokens = inputs["input_ids"].shape[-1]
                tokens = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
                generated = tokens[0, prompt_tokens:].tolist()
                response = processor.decode(generated, skip_special_tokens=True)
                predicted = parse_final(response)
                eos = model.generation_config.eos_token_id
                eos_ids = eos if isinstance(eos, list) else [eos]
                record = dict(
                    item,
                    response=response,
                    predicted=predicted,
                    correct=predicted == item["expected"],
                    invalid=predicted is None,
                    truncated=len(generated) == max_new_tokens and generated[-1] not in eos_ids,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=len(generated),
                )
            torch.cuda.synchronize(model.device)
            record["latency_seconds"] = time.perf_counter() - case_started
            record["outcome"] = classify_outcome(record)
            predictions.append(record)
            output.write(json.dumps(record) + "\n")

    slices = []
    for depth, style in sorted({(row["depth"], row["style"]) for row in predictions}):
        rows = [row for row in predictions if row["depth"] == depth and row["style"] == style]
        slices.append({
            "depth": depth,
            "style": style,
            "count": len(rows),
            "accuracy": sum(row["correct"] for row in rows) / len(rows),
            "invalid": sum(row["invalid"] for row in rows),
            "outcomes": {outcome: sum(row["outcome"] == outcome for row in rows)
                         for outcome in OUTCOMES},
            "truncated": sum(row["truncated"] for row in rows),
            "median_latency_seconds": median(row["latency_seconds"] for row in rows),
            "total_latency_seconds": sum(row["latency_seconds"] for row in rows),
        })
    summary = {
        "run_id": run_dir.name,
        "model": MODEL,
        "revision": REVISION,
        "adapter": adapter,
        "adapter_revision": adapter_revision,
        "fixture_sha256": fixture_sha256,
        "identifier_type": "word" if word_ids else "letters",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "max_new_tokens": max_new_tokens,
        "load_seconds": loaded - started,
        "eval_seconds": time.monotonic() - loaded,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "slices": slices,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--fixture", type=Path, required=True)
    generate.add_argument("--seed", type=int, default=2718)
    generate.add_argument("--tables", type=int, default=1)
    generate.add_argument("--smoke", action="store_true")
    generate.add_argument("--mode", choices=("generate", "next-token", "paired"), default="generate")
    score = commands.add_parser("score")
    score.add_argument("--fixture", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    score.add_argument("--word-ids", action="store_true")
    score.add_argument("--adapter")
    score.add_argument("--adapter-revision")
    score.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.command == "generate":
        if args.tables < 1:
            parser.error("--tables must be positive")
        depths = (1, 4) if args.smoke else DEPTHS
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        with args.fixture.open("x") as output:
            for item in examples(args.seed, args.tables, depths, args.mode):
                output.write(json.dumps(item) + "\n")
        return

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    fixture = args.fixture.read_bytes()
    items = [json.loads(line) for line in fixture.splitlines() if line.strip()]
    if not items:
        parser.error("--fixture must contain at least one example")
    if args.word_ids and any("choices" not in item for item in items):
        parser.error("--word-ids requires a next-token or paired fixture")
    summary = evaluate(
        items, args.output_dir, args.max_new_tokens, args.adapter,
        args.adapter_revision, hashlib.sha256(fixture).hexdigest(), args.word_ids,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
