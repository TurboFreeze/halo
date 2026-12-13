# Inkling lookup baseline

The Modal launcher runs the same Python evaluator that can score the base model or a PEFT adapter inside Halo. Both paths write per-example predictions and per-slice scores. Each prediction includes wall-clock latency from prompt preparation through scoring, with CUDA work synchronized before stopping the timer. The summary reports median and total latency by depth and layout. Model loading is timed separately. The notebook reads those artifacts.

## Modal development run

From the repository root, install the pinned Modal client in a separate environment and authenticate locally.

```sh
python3 -m venv ~/.venvs/halo-modal
source ~/.venvs/halo-modal/bin/activate
python -m pip install modal==1.7.0
modal token new
modal run competition/lookup/baseline.py
```

The default smoke test scores one- and four-hop prompts using next-token prediction. Each prompt has five labeled options. The evaluator sets Mini's reasoning effort to zero, prefills `Answer:`, and checks the highest-scoring token across the full vocabulary. It verifies that each label is exactly one token after that prefix.

Run the 30-prompt calibration across three tables and ten depths, then download the run using its printed ID.

```sh
modal run --detach competition/lookup/baseline.py --no-smoke --tables 3 --seed 2719
modal volume get inkling-lookup /runs/RUN_ID /tmp/inkling-baseline-results
```

Pass `--mode generate --max-new-tokens 768` to reproduce the free-text measurement with both direct and path prompts. Next-token accuracy measures multiple-choice lookup and has a different interpretation from free-text accuracy.

Set `run_dir` in `inspect_baseline.ipynb` to the downloaded directory containing `summary.json` and `predictions.jsonl`.

## Paired layout evaluation

Run the same lookup instances as shuffled and ordered tables. Each pair shares the mappings, starting ID, depth, and answer choices.

```sh
modal run --detach competition/lookup/baseline.py --mode paired --no-smoke --tables 12 --seed 2720
```

This scores 240 prompts across 12 tables and depths 1 through 10. Use `evaluate.py generate --mode paired` to create the same fixture outside Modal with the same seed and table count.

## Single-token identifier comparison

Reproduce the word version of the 2,000-prompt paired baseline on the same
graphs, with identical row ordering and answer labels.

```sh
modal run --detach competition/lookup/baseline.py --mode paired --no-smoke \
    --tables 100 --seed 2721 --word-ids
```

The evaluator deterministically assigns common words within each graph and
validates that each occurrence is a single token in the rendered prompt.
The run saves both `fixture.jsonl` (the source letters) and
`word_fixture.jsonl` (the rewritten prompts). To run the word comparison
outside Modal, pass `--word-ids` to `evaluate.py score` with the source fixture.

## Evaluation inside Halo

Run these commands from the checkout root inside the public Halo image matching the recorded base commit. For the current base and H200, use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Generate the development fixture once and use the same file for both runs.

```sh
scratch=$(mktemp -d)
python competition/lookup/evaluate.py generate \
    --fixture "$scratch/dev.jsonl" --tables 20 --seed 2718 --mode next-token
python competition/lookup/evaluate.py score \
    --fixture "$scratch/dev.jsonl" --output-dir "$scratch/base"
python competition/lookup/evaluate.py score \
    --fixture "$scratch/dev.jsonl" --output-dir "$scratch/trained" \
    --adapter ORG/PUBLIC_ADAPTER --adapter-revision ADAPTER_COMMIT
```

Replace the adapter placeholders with a public PEFT adapter and its commit when available. A local adapter directory also works. The model revision is pinned in the evaluator. The summary records the fixture hash and decoding cap so both runs can be checked against each other. The scoring command uses the image's Python packages and needs no Modal account.

Before submitting, replace the development fixture with the frozen held-out fixture, pin the published artifacts, and verify the run on the public image from a clean checkout. Record the measured runtime and both scores. Keep development prompts and their scored completions out of the final evaluation fixture.

## Halo SFT smoke test

Run from the repository root with the authenticated Modal CLI.

```bash
modal run competition/lookup/sft_smoke.py
```

The launcher uses the pinned Halo Hopper image and one H200 with a 30-minute function
timeout. It checks the answer-only loss mask on 30 lookup examples, runs three Halo SFT
optimizer steps, and reloads the saved LoRA adapter to score four validation examples.
The evaluator's chat rendering is reused so training and inference share the exact
`Answer:` prefix. The resolved YAML, checkpoint and predictions are stored under
`sft-smoke/<run-id>` in the `inkling-lookup` Modal volume.

## Five-row table baseline and full SFT

```bash
modal run competition/lookup/sft_smoke.py --table-baseline
modal run competition/lookup/sft_smoke.py --full-sft-baseline table-baseline/<run-id>
```

The table baseline generates 100 five-path word graphs. At each depth from 1 to 5,
it scores both the first N tables and the full five-table prompt with the same start
word, answer choices and stopping hop. Each table has five rows. The scoring fixture
also includes all 1,200 original validation prompts.

Full SFT trains on the existing 1,000 lookup examples for one epoch (125 optimizer
steps at eight examples per step). It scores the final adapter on the exact baseline
fixture and writes per-layout and per-depth paired bootstrap intervals to
`comparison.json`. The original test split is reserved for final evaluation.

## Reserved long-hop evaluation

```bash
modal run competition/lookup/sft_smoke.py --long-hops-adapter sft-full/<run-id>
```

This reads the 7–10-hop portion of the reserved test split and scores an identical
fixture with base Mini and the frozen full SFT checkpoint. Each arm writes its
fixture, predictions and summary under `long-hops/<run-id>/<arm>` in the Modal
volume. Compare the two predictions files with `compare_sft.py`. The inspection
notebook reads the paired comparison and both summaries from
`baseline-results/long-hops` next to the repository.

### General capability check

Run the same public benchmark sample on base Inkling 2 Mini and the lookup SFT
checkpoint. The launcher saves the exact prompt fixture, both sets of
predictions, and paired accuracy intervals. It uses the existing Halo Modal
image and checkpoint volume. Install `pyarrow` alongside the Modal CLI for
local fixture creation.

```bash
modal run competition/lookup/capability_eval.py --output ../baseline-results/capability-sft
```

Open `inspect_capability.ipynb` to inspect accuracy, paired differences, and
GSM8K final-answer parse failures. The evaluator uses public ARC-Easy,
HellaSwag, and GSM8K data with local scoring, so the results are specific to
these prompts and decoding settings.

To reevaluate all 200 GSM8K items from the saved fixture with more output
tokens, run the math-only comparison. Both checkpoints use the same prompts,
greedy decoding, and answer parser. This run uses larger batches for throughput.

```bash
modal run competition/lookup/capability_eval.py \
  --output ../baseline-results/capability-math-768 \
  --math-fixture ../baseline-results/capability-sft/fixture.json \
  --max-new-tokens 768 --batch-size 24
```

### Generate the lookup dataset

From the repo root, regenerate the training, validation, and test JSONL files
before launching SFT or the long-hop evaluation. The generator's default seeds
and split sizes reproduce the checked-in dataset manifest.

```bash
python competition/lookup/build_dataset.py --output-dir competition/lookup/dataset
```

## Offline GRPO

The collector draws eight full-vocabulary next-token samples per prompt at
temperature 1. It saves the exact prefix and sample token IDs, and computes
both reward policies on each group. Halo optimizes the saved groups with
z-normalized advantages and a single supervised token per completion. Each
100-step run processes 800 sampled tokens from the 8,000-completion pool
with eight completion rows per optimizer update. The exact policy gives 1 for the correct token and 0 otherwise. The shaped policy
also gives 0.15 for an adjacent hop and 0.05 for a more distant hop on the
same chain. Early and late mistakes receive equal credit at equal distances.

```sh
modal run --detach competition/lookup/grpo_modal.py --stage smoke --run-id smoke-base
modal run --detach competition/lookup/grpo_modal.py --stage both --run-id base-100 \
    --instances 100 --steps 100
```

The run writes `rollouts.jsonl`, `coverage.json`, the resolved training YAML
and separate adapter checkpoints under `grpo/<run-id>` on the Modal volume.
Use `--stage exact` or `--stage shaped` with the original run ID to train
from its saved groups. For the SFT warm start, use `--stage warm-start` with
`--adapter /mnt/lookup/<sft-checkpoint>` and a new run ID. This collects
from the SFT policy and initializes the trainable LoRA weights from the
same checkpoint.

Use `--stage references --adapter /mnt/lookup/<sft-checkpoint>` with a new
evaluation run ID to score base and SFT, then `--stage evaluate --label LABEL
--adapter /mnt/lookup/<grpo-checkpoint>` with that evaluation run ID for each
GRPO checkpoint. All scores use 100 fresh graphs at hops 7–10. Download the
evaluation directory and run `python competition/lookup/grpo_eval.py DIR`
to report exact accuracy on the shuffled cases and a graph-paired bootstrap
interval for each difference from SFT.

Open `inspect_grpo.ipynb` with the lookup notebook kernel. It expects the
rollout and evaluation downloads in `../baseline-results/lookup-grpo`
relative to the repository root. Set `results` in the first code cell if
the artifacts are elsewhere.

### Focused SFT warm start

Use `--stage exact --rollout-run sft-100 --mixed-only --steps 101` with
the SFT adapter and a new run ID. This filters the saved SFT rollouts to
101 mixed exact-reward groups, then budgets 808 completion rows for one
pass through those groups. Pass `--label sft-grpo-mixed` to evaluate the
final checkpoint on the existing transfer development fixture automatically.
Use `--submit` with `modal run --detach` for durable submission.

The harder training variant uses `--stage collect-hard --instances 100`
with the SFT adapter and a new run ID. It writes 300 shuffled 4–6-hop
prompts from seed 814209 with 32 distractor rows and both adjacent-hop
options. It saves the prompt fixture and rollout rewards for inspection
before training.

## Submission reproduction

Run evaluation from the submission checkout on the Halo Hopper image. Each
seed reconstructs the original fixture byte for byte. Use a fresh output
directory for each arm and seed. The base arm omits the adapter arguments.

```bash
python competition/lookup/submission_eval.py --seed 814210 --output-dir lookup-base-814210
python competition/lookup/submission_eval.py --seed 814210 --output-dir lookup-grpo-814210 \
  --adapter "TurboFreeze/inkling-2-mini-lookup-grpo" --adapter-revision "0eff6af9fca0f66830c8d3fb73a2dc126a4ab047"
```

Repeat with seeds `814211` and `814212`. The output includes the fixture,
predictions, runtime, and per-depth scores.

To reproduce the selected GRPO stage, download the [pinned SFT warm start](https://huggingface.co/TurboFreeze/inkling-2-mini-lookup-sft/tree/194eb6b14cd946b3327c09f8dc9d5f841cce406e) and point `LOOKUP_SFT_ADAPTER` at a local
copy of the SFT warm start. Run from the repository root with the Halo runtime
available. The saved rollout groups preserve the exact sampled token IDs and
rewards used in the selected run.

```bash
workdir=$(mktemp -d)
curl -fsSL https://huggingface.co/datasets/TurboFreeze/inkling-multihop-lookup/resolve/154503120e6bc32c355ed97d579d1899f1bc1405/grpo/rollouts.jsonl -o "$workdir/rollouts.jsonl"
python competition/lookup/grpo_train.py "$workdir" exact 202 "$LOOKUP_SFT_ADAPTER" \
  competition/lookup/reproduction/grpo.yaml
```

The selected adapter is written to `exact-202/adapter/checkpoint-202` under
that temporary directory.
