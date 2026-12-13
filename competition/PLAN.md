# Multi-hop lookup with Inkling 2 Mini

Test whether offline GRPO improves Inkling 2 Mini at following references inside a prompt and whether the improvement transfers to unfamiliar tasks. Four-hop lookup is the starting observation. Mini runs its looped layers three times per forward pass, but that architecture detail alone does not explain a four-hop accuracy drop. The experiment measures behavior with the architecture held fixed. [Halo model notes](../agent-docs/models/inkling2.md#inkling-2-mini)

## Baseline and splits

Use the paired 2,000-prompt baseline in [inspect_paired.ipynb](lookup/inspect_paired.ipynb) as development evidence. It compares numbered tables and a single shuffled table with identical mappings, starts and answer choices. The evaluator sets reasoning effort to zero and reads the top token after the `Answer:` prefill. Ordered accuracy is 30% at four hops and 100% at ten hops. The ten-hop result motivates a control that varies where the endpoint appears at fixed depth.

Freeze a split manifest before collecting rollouts. Keep both layouts and any counterfactual variants of an underlying instance in the same split. Reserve fresh graph instances for the final test, keep depths 7–10 out of training, and hold back prose references and catalog joins as transfer formats. Check for duplicates across splits and record fixture hashes. Use a separate development fixture for checkpoint selection.

## Post-training pilot

1. **Verify the training format.** Reuse the evaluator's prompt, chat template, reasoning effort and answer position. Sample eight next-token actions per prompt from the base model at a fixed, recorded temperature. Score the exact correct label as 1 and any other token as 0. Preserve sampled token IDs and record the rate of non-label samples. Verify that the Halo collator places the loss on the sampled token after the same prefix used in evaluation, including how it handles end-of-turn tokens and token IDs that fail a text round-trip. If the stock message format cannot preserve these semantics, resolve that in a small integration test before collecting the rollout dataset.
2. **Measure reward variation.** Start with 100 underlying training instances across hops 2–6 and both layouts, for 1,000 prompts and 8,000 sampled actions. Report mixed-reward group coverage by hop and layout. All-correct and all-wrong groups have zero relative advantage. Use development results to adjust the temperature or depth mix if too few groups contain both successes and failures. Save all actions and rewards so the comparisons can reuse the same data.
3. **Smoke-test LoRA offline GRPO.** Run a few optimizer steps on mixed-reward groups on one H200. Check finite loss, changed adapter weights, checkpoint reload and identical scoring on repeated evaluation of the saved adapter. Record peak GPU memory, elapsed time and Modal cost before sizing the larger run. [Halo offline GRPO](../human-docs/training-methods/offline-grpo.md)
4. **Compare with SFT.** Start both adapters from the same Mini revision and use the same LoRA targets. Train SFT on one verified correct sampled answer per eligible prompt, and train offline GRPO on the scored groups from the same rollout pool. Report prompt coverage, optimizer steps, supervised tokens and cost for both. Compare them at a similar training budget where practical. The comparison tests whether relative rewards improve over supervised learning on successful samples.

## Held-out evaluation

Score base Mini, SFT and offline GRPO with the same top-token evaluator. Use four-hop accuracy on fresh paired instances, weighting layouts equally, as the primary result. Report per-layout and per-hop results as well. Select checkpoints on development data before opening the final test. Bootstrap paired accuracy differences over underlying instances and retain per-hop median latency with 95% intervals.

| Test slice | What it measures |
| --- | --- |
| Fresh 2–6-hop tables | Generalization to new instances at trained depths |
| Fresh 7–10-hop tables | Extrapolation to unseen depths |
| Endpoint position at fixed depth | Sensitivity to the location of the final relevant row |
| Relevant-edge and distractor edits | Whether predictions change with the answer and stay stable under irrelevant edits |
| Prose references and catalog joins | Transfer to unseen formats, scored by a deterministic lookup or join |
| One-hop retrieval | Regression on the simplest lookup task |

## Modal runs

1. Start with one H200 and the pinned Halo Hopper image. Halo documents single-H200 Mini LoRA for SFT. Mini offline GRPO needs its own smoke test. Reuse the Mini attention LoRA targets and reentrant checkpointing from the SFT recipe, then run a few offline GRPO steps on short mixed-reward groups. Check peak memory, nonzero updates, checkpoint save and adapter reload before scaling. Mini's live adapter sync is refused in this checkout. [Mini LoRA recipe](../examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml)
2. Run rollout generation, training and evaluation as separate jobs. Use the existing Transformers inference path for rollout sampling and adapter evaluation so both share the baseline model revision and chat template. Put Hub cache, scored rollouts, checkpoints and logs on a Modal Volume v2. Pass project scripts and configs into the job explicitly. The standard Modal recipe runs Halo from its image. Keep generation separate from training so both models do not have to fit in GPU memory together. [Halo Modal guide](../human-docs/modal.md) · [Modal GPU options](https://modal.com/docs/guide/gpu)
3. Measure examples per minute, memory and job cost on the smoke run before choosing the full budget. Use Modal authentication for job launches and Modal Secrets for any needed Hub credentials. The public model and deterministic scorer require no external model API key. Pin the judge reproduction command to the public image matching the recorded base commit, currently Halo 1.3.0.

## Competition deliverables

Keep one evaluation command that accepts the base model or a trained adapter and writes per-slice scores and predictions. Save the generator seeds, split manifests, model revision, configs and logs. Rehearse the public-image reproduction command from a clean checkout and measure its runtime. The final submission needs public code, data and trained model artifacts, with the measured base and trained scores in the submission and writeup. The first spending decision comes after the baseline and the Mini GRPO smoke run.
