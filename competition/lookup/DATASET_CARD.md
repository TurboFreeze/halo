---
language:
- en
tags:
- synthetic
- reasoning
- white-circle-halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
  - split: test
    path: test.jsonl
---

# Inkling Multi-Hop Lookup

A synthetic dataset created for the White Circle Halo Competition. Each prompt presents a table of directed ID mappings, a starting ID, a hop count, and five answer choices. The target is the letter corresponding to the endpoint reached after exactly the requested number of hops.

| Split | Examples | Independent graphs | Hops |
|---|---:|---:|---|
| Train | 1,000 | 100 | 2–6 |
| Validation | 1,200 | 100 | 1–6 |
| Test | 4,000 | 200 | 1–10 |

Graphs are disjoint across splits. Within a split, each graph appears at several hop counts. Each graph and hop count has paired ordered and shuffled prompts with the same starting point and choices. Use the train split for fitting and the validation split for development. The test split includes longer chains for evaluating transfer.

## Schema

- `example_id` identifies a prompt. `instance_id` groups prompts generated from the same graph. `table` is the graph index within the split.
- `prompt` contains the rendered lookup task. `depth` is the requested hop count, and `style` is either `ordered` or `shuffled`.
- `choices` maps letters A through E to candidate IDs. `expected` is the correct letter. `endpoint` is the corresponding ID.
- `start` and `path` record the start and traversed IDs, including the endpoint. Use these fields for verification or supervision and keep them out of evaluation prompts.

The data was generated programmatically without external source data. `manifest.json` records the seeds, graph counts, per-slice counts, checksums, and generator path. This release contains the original lookup prompt and target splits. The model-sampled GRPO completions and the separate fresh transfer evaluation are outside this release.
