# Agent handoff for the Inkling 2 Mini lookup dataset

Create a reproducible dataset of multiple-choice multi-hop lookup tasks for post-training and evaluation. Work in `competition/lookup/`. Read [evaluate.py](lookup/evaluate.py) and [PLAN.md](PLAN.md) first. Reuse the existing generator, prompt wording, layout rules, and label convention where possible. Build the examples with seeded Python code and derive answers by following the graph. Deliver the generator, JSONL splits and a manifest. Dataset creation requires neither a model call nor a GPU job.

## Splits and suggested sizes

An instance is one underlying lookup graph and starting ID. A row is one question at one depth in one layout. Each instance appears in both layouts at every depth listed for its split.

| Split | Graphs | Hops | Rows | Use |
| --- | ---: | --- | ---: | --- |
| `train.jsonl` | 100 | 2–6 | 1,000 | First rollout and training pilot |
| `validation.jsonl` | 100 | 1–6 | 1,200 | Prompt and checkpoint selection |
| `test.jsonl` | 200 | 1–10 | 4,000 | Final comparison on fresh graphs |

Make graph counts and split seeds configurable. Use fresh seeds distinct from the existing baseline runs and record them in the manifest. Keep all views of a graph in one split, including any future counterfactual edits or identifier substitutions. The primary test slice is hop four across both layouts. Hops 7–10 measure depth extrapolation and hop one measures short retrieval. Freeze test before generating rollouts. Use validation during iteration. If the pilot has adequate mixed-reward groups and a larger run is approved, the same generator should support scaling training to 500 graphs, or 5,000 prompts.

Use the existing random four-letter identifier format for the first dataset. Keep the 10-link graph and distractor budget fixed across depths and layouts so prompt contents are comparable to the current baseline. Keep the same mappings, question, answer labels and option order in each ordered/shuffled pair. The ordered layout groups one relevant link per numbered table, with distractors assigned using the existing generator. Independently randomize answer slots across instances using a seeded RNG. Keep the exact question and options unchanged between layouts.

## JSONL schema

Write UTF-8 JSONL with one object per line and the same field types in every split. Keep the evaluator's existing keys so the files can be passed directly to `evaluate.py score --fixture … --output-dir …`.

| Field | Type | Meaning |
| --- | --- | --- |
| `example_id` | string | Stable unique ID, for example `train-000012-h03-ordered` |
| `instance_id` | string | Shared ID for all questions and layouts from one graph |
| `table` | integer | Graph index within the split |
| `depth` | integer | Number of links to follow |
| `style` | string | `ordered` or `shuffled` |
| `prompt` | string | Exact user text, including the question, options and reply instruction |
| `choices` | object | Fixed string fields `A`, `B`, `C`, `D`, `E`, each containing a distinct ID |
| `expected` | string | Correct label, one of `A`–`E` |
| `endpoint` | string | Correct identifier, equal to `choices[expected]` |
| `start` | string | Starting ID referenced in `prompt` |
| `path` | array of strings | Starting ID followed by each visited ID through the requested hop |

The following compact row illustrates the schema. Generated rows should use the full graph and distractor budget.

```json
{"example_id":"train-000012-h02-shuffled","instance_id":"train-000012","table":12,"depth":2,"style":"shuffled","prompt":"Each row maps one ID to the next ID.\nPPPP -> VVVV\nBBBB -> CCCC\nAAAA -> BBBB\nCCCC -> DDDD\n\nStart at AAAA and follow exactly 2 links.\nOptions:\nA. PPPP\nB. DDDD\nC. CCCC\nD. BBBB\nE. VVVV\nReply with only the letter of the endpoint.","choices":{"A":"PPPP","B":"DDDD","C":"CCCC","D":"BBBB","E":"VVVV"},"expected":"C","endpoint":"CCCC","start":"AAAA","path":["AAAA","BBBB","CCCC"]}
```

Only `prompt` goes in the user message. The evaluator applies the chat template and appends the assistant prefill `Answer:`. Keep the answer label and solver metadata outside the prompt. Rollout sampling, reward assignment and conversion into Halo's offline GRPO format are downstream steps. That format groups multiple sampled completions and their rewards per prompt. One dataset row specifies one question and its answer key.

## Validation and export

- Reparse the rendered mappings, start, hop count and options. Independently solve each prompt. Check that each mapping source is unambiguous, the path contains exactly `depth + 1` IDs, and only one option matches the endpoint. Verify that parsing the prompt produces the same choices and solution as the metadata.
- Verify that each graph has exactly one ordered and one shuffled example per requested depth. Compare their parsed edge sets, paths, choices and answer keys. Verify unique example IDs and check cross-split overlap using graph fingerprints derived from the actual labeled edge set and start, excluding the split name and presentation order. Compare exact prompt hashes as well. The same abstract 10-link chain topology is intentional. Describe this split as fresh instances of the same task family.
- Write a manifest with schema version, generator command, parameters, seeds, file SHA-256 hashes, and row counts by split, layout and depth. Rerun generation and verify identical file hashes. Report the validation results and any deviations from these instructions.
- Check that the JSONL loads as a Hugging Face `DatasetDict` with explicit split names. Use the full common schema when inferring or declaring Arrow features. The fixed choice keys become a struct, and `path` becomes a list of strings. Avoid embedding serialized JSON inside string fields. Keep any derived Parquet files in a separate output directory if you export them.

```python
from datasets import load_dataset

dataset = load_dataset(
    "json",
    data_files={
        "train": "train.jsonl",
        "validation": "validation.jsonl",
        "test": "test.jsonl",
    },
)
assert {name: len(split) for name, split in dataset.items()} == {
    "train": 1000, "validation": 1200, "test": 4000,
}
```

Keep the files local for this task. Prepare them for later publication after the experiment owner decides when to release the held-out test.
