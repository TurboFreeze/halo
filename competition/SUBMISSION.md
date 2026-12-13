# Submission

- Track `ft-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Team lead: @TurboFreeze
- Planned public fork branch `work`
- [Public write-up and interactive demo](https://huggingface.co/spaces/TurboFreeze/inkling-lookup-space)

## What changed and why

We trained a LoRA adapter with Halo SFT and then used Halo offline GRPO to improve multi-hop lookup. For GRPO, the SFT policy sampled eight next tokens per prompt. A deterministic solver assigned exact-match rewards, and training used groups containing both correct and incorrect samples. We evaluated transfer from training prompts at 4–6 hops to fresh graphs at 7–10 hops.

## Results

On shuffled 1–6-hop validation prompts, accuracy rose from **68.50% to 91.50% after SFT** (+23.00 percentage points). The SFT → GRPO checkpoint scored **84.33%** (+15.83 points over base).

Shuffled lookup accuracy rose from **51.33% to 77.67%**. Each of three fixture seeds contributed 400 shuffled cases. Each run used one H200, zero reasoning effort, and an `Answer:` prefill.

| Held-out fixture | Base | SFT → GRPO |
|---|---:|---:|
| Shuffled 814210 | 51.00% | 76.50% |
| Shuffled 814211 | 52.75% | 77.50% |
| Shuffled 814212 | 50.25% | 79.00% |
| Ordered pooled | 66.25% | 94.75% |

## How to reproduce

```bash
python competition/lookup/reproduce.py
```

The command scores the base model and pinned GRPO adapter on all three seeds using one H200. The clean run took 16.4 minutes. Use the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and a fresh output directory. See the [training and evaluation commands](lookup/README.md) for the full setup.

## What it builds on

The lookup design draws on the [looped transformers experiments](https://drhb.github.io/blog/posts/looped-transformers/#code).

## Third-party materials

[Inkling 2 Mini revision `fcd43a4`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) and [Halo base commit `d182836`](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd) anchor the experiments. The capability checks sampled the ARC-Easy test, HellaSwag validation, and GSM8K main test splits from Hugging Face's Parquet conversion refs. See the [write-up materials table](https://turbofreeze-inkling-lookup-space.static.hf.space/#third-party-materials) for dataset IDs and version details.

## Platforms used

White Circle Halo ran SFT and offline GRPO. Modal provided single-H200 jobs and storage for training, rollouts, and evaluation. The clean reproduction took 16.4 minutes. Hugging Face provided the base model and capability benchmark data and hosts the lookup data, rollouts, adapters, and Static Space. GitHub hosts the code. We developed in a VS Code Docker dev container with Codex assistance.

## Limits

The lookup evaluation uses synthetic graphs and five listed answer choices. Capability checks cover 200 items per benchmark.

## Acknowledgment

- Rules read and accepted by @TurboFreeze, 2026-12-10
