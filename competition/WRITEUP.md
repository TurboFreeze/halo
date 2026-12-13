# Can post-training improve multi-hop lookup in Inkling 2 Mini?

## Abstract

Following a chain of references means keeping track of both where you are and when to stop. We use a synthetic lookup task to test whether Inkling 2 Mini, a transformer that reuses its middle layers, can learn to follow longer chains after training on shorter ones. We first teach the model to select the correct endpoint with supervised fine-tuning (SFT), then use Halo offline GRPO to learn from groups of correct and incorrect answers sampled from the SFT model.

On shuffled 1–6-hop validation prompts, SFT raised accuracy from **68.50% to 91.50%**. The GRPO checkpoint scored **84.33%**, retaining much of the gain over the base model. On separate shuffled 7–10-hop transfer fixtures, accuracy rose from **51.33%** for the base model to **67.25%** after SFT and **77.67%** after GRPO. The 10.42-point gain over SFT on longer chains (paired 95% CI, 8.17 to 12.67) came alongside fewer predictions that landed before the requested hop. Across the two evaluations, SFT achieved the highest short-hop score, while GRPO achieved the highest long-hop score.

## A lookup task, step by step

Chained lookups arise whenever one record tells you where to look next. A developer tracing a transitive dependency follows package references. An analyst reconciling records across systems might go from an order ID to a customer ID and then to a billing account. A wrong link can lead to a plausible answer from the wrong record. Our synthetic tables isolate this basic operation and give every prompt an answer we can verify directly.

Imagine a table where every row gives directions from one identifier to another. To answer a query, find the row whose left side matches your starting identifier. Move to the identifier on the right, then use it to find the next row. Each move is one **hop**. Count the moves starting at zero and stop after the requested number, even if another row would take you farther.

Here is the complete user prompt for one seven-hop case from the held-out evaluation. The rows are shuffled, so the links you need are scattered among other rows.

```text
Each row maps one ID to the next ID.
SJWN -> BDCI
SNIX -> LABB
BOKA -> AQGO
OYYS -> OTWM
WJQY -> BOIB
GCVB -> WDDV
ZAVV -> LFMJ
LABB -> SJWN
WDDV -> EMCZ
URBO -> CXLJ
QOTR -> RCKY
KQEI -> UNOH
EAKL -> QSGX
RGWX -> RQTG
EMCZ -> KQEI
COHC -> GCVB
USMC -> WXAZ
OCXQ -> CFRM
PZTK -> LMTX
YJNF -> NAWV
VDDG -> SNIX
UNOH -> VDDG

Start at COHC and follow exactly 7 links.
Options:
A. UNOH
B. USMC
C. GCVB
D. COHC
E. SNIX
Reply with only the letter of the endpoint.
```

Starting at `COHC`, the first row you need is `COHC -> GCVB`. Next, look for `GCVB` on the left. The full path to the requested endpoint is:

```text
Hop      0     1     2     3     4     5     6     7
ID       COHC → GCVB → WDDV → EMCZ → KQEI → UNOH → VDDG → SNIX
```

The endpoint is **SNIX**, so the answer is **E**. For scoring, we supply the assistant prefix `Answer:` and take the highest-probability next token with reasoning effort set to zero. [Recorded predictions for this case](#where-the-models-answers-landed)

## Why test lookup in a looped transformer?

Inkling 2 Mini runs its middle transformer layers three times with shared weights. Each pass hands an updated internal representation to the next. Reusing those layers gives the model more computation per token with the same middle-layer parameters. [Thinking Machines Lab architecture overview](https://thinkingmachines.ai/news/inkling-2-mini/)

Lookup gives us a way to vary the number of operations the task calls for while the model’s three passes stay fixed. We can also shuffle the same mappings to test how much the model benefits from seeing the links in order. Together, these controls let us ask whether post-training improves one-token answers on longer chains, and whether the gains depend on how the links are presented. [Lookup experiment inspiration](https://drhb.github.io/blog/posts/looped-transformers/#code)

## Baseline experiment

![Base-model lookup accuracy at one through ten hops for numbered and shuffled layouts](figures/baseline-accuracy.png)

**Figure 1.** Base-model accuracy by requested hop count and prompt layout. Each point represents 100 cases. Shaded bands show pointwise 95% Wilson intervals. The layouts share the same graph instances at each depth.

Numbered tables fall to 30% at four hops and reach 100% at ten. Shuffled tables score 49% at both depths. Endpoint position may contribute to the ten-hop result. [Baseline notebook](lookup/inspect_paired.ipynb)

## Post-training method

| Stage | Prompts | Training signal |
|---|---|---|
| Halo SFT | 1,000 examples at 2–6 hops | Correct answer token, one epoch |
| Halo offline GRPO | Shuffled 4–6-hop prompts with 32 distractor rows | Exact-match rewards on eight samples per prompt, one pass over 202 mixed-reward groups |

GRPO started from the SFT adapter. We selected the GRPO checkpoint on development data and froze it before held-out evaluation. [Training settings and code](lookup/README.md)

## What did the reward experiments show?

In the baseline, some mistakes landed a step early or late, while others picked a distractor elsewhere in the table. Those failures suggested different problems. A model that stops one step early has at least selected a link on the right chain. We wanted to see whether deliberately scoring off-chain answers lower than on-chain misses would help the model learn to follow the links, especially when it sampled no correct answer at all. We compared that partial-credit rule with exact match, which gives every mistake the same score.

For a prompt with target hop $h$, let $y$ be the sampled next token, $y^*$ the correct choice token, and $j(y)$ the hop reached by the identifier attached to that choice. If the token does not name a listed choice, or the choice is off the chain, $j(y)$ is undefined.

The **exact-match reward** is $r_{\mathrm{exact}}(y)=\mathbf{1}[y=y^*]$. The **shaped reward** gives partial credit by hop distance:

$$
r_{\mathrm{shaped}}(y)=
\begin{cases}
1 & y=y^*,\\
0.15 & j(y)\text{ is defined and }|j(y)-h|=1,\\
0.05 & j(y)\text{ is defined and }|j(y)-h|>1,\\
0 & \text{otherwise.}
\end{cases}
$$

Early and late answers get the same partial credit at equal distances. Halo converts rewards to advantages within each eight-sample group, $A_i=(r_i-\bar r)/(s_r+10^{-4})$, where $s_r$ is the sample standard deviation. Identical rewards yield zero advantage for every sample, which motivated filtering for mixed exact rewards in the later runs. [Reward implementation](lookup/grpo_rollouts.py)

![Development accuracy by hop and layout for six base, SFT, and GRPO methods](figures/grpo-development.png)

**Figure 2.** Six checkpoints from the development comparison in the GRPO notebook. Each point summarizes 100 matched prompts at 7–10 hops. All six checkpoints were evaluated together at these depths. The 1–6-hop validation runs cover base, SFT, and the selected adapter. The table also includes the later harder-prompt run selected for final evaluation.

**Development comparison.** Exact accuracy on 400 shuffled prompts at 7–10 hops, using the same 100 graphs for each checkpoint.

| Initialization | GRPO recipe | Accuracy |
|---|---|---:|
| Base | — | 54.00% |
| Base | Exact, original rollouts, 100 steps | 58.00% |
| Base | Shaped, same rollouts, 100 steps | 56.50% |
| SFT | — | 67.00% |
| SFT | Exact, original rollouts, 100 steps | 66.50% |
| SFT | Exact, mixed groups, 101 steps | 68.50% |
| SFT | Exact, harder prompts and mixed groups, 202 steps | **78.50%** |

### Why we chose exact match

The cleanest reward comparison starts both GRPO-only runs from the base model, uses the same sampled answers, and changes only the reward. Exact match reached **58.00%**, compared with **56.50%** for partial credit. That 1.50-point lead favored exact match for this experiment, though the paired 95% interval for the lead (−0.75 to +3.75 points) leaves the ranking uncertain.

In the original rollout pool, 148 of 1,000 prompt groups contained only wrong answers. Shaping gave 73 of those groups unequal rewards. That extra signal can reward a useful distinction, such as reaching the chain instead of picking a distractor. It can also reinforce a wrong stopping point. For example, in one saved group, seven wrong on-chain answers earned 0.05 and one answer earned zero. With group normalization, the seven wrong answers receive positive advantages because they scored above the group mean. That is one plausible reason why shaping improved the signal available during training without improving exact accuracy on this evaluation.

### What changed after the SFT warm start?

Adding exact-match GRPO to SFT on the original rollouts moved accuracy from 67.00% to 66.50%. Keeping only mixed groups moved it to 68.50%. The harder-prompt recipe reached 78.50%. We designed those prompts to put nearby wrong endpoints among the choices and kept only groups with both correct and incorrect samples. In those groups, exact match gives positive advantage to the correct answer and negative advantage to every sampled mistake. The larger development gain came from a recipe that changed the prompts, group filtering, and update count together, so the comparison cannot identify how much each contributed. [Development notebook](lookup/inspect_grpo.ipynb)

## SFT across 1–10 hops

![Base and SFT accuracy through 10 hops, with a dashed test segment](figures/validation-sft.png)

**Figure 3.** Base and SFT accuracy on matched prompts. Hops 1–6 use the original validation split (100 cases per depth and layout). Hops 7–10 use the reserved test split (200 cases per depth and layout). Dashed lines mark the change in fixtures. The next section uses three separate held-out fixtures to compare all three checkpoints.

## Transfer to five-row tables

The five-row fixture presents the same chains, choices, and stopping hop in two formats. One shows as many numbered tables as the requested hop count. The other always shows five tables, so the target can appear before the final table.

![Base and SFT accuracy on matched five-row table prompts with variable or fixed table counts](figures/five-row-sft.png)

**Figure 4.** Base and SFT on five-row tables, with 100 paired prompts per depth and condition. At four hops, SFT raised accuracy from 20% to 91% with one table per hop and from 17% to 84% with a fixed five tables. At five hops, both formats reached 56% after SFT. [Five-row SFT notebook](lookup/inspect_table_sft.ipynb)

## Validation and held-out transfer

Each of three seeds generated 100 fresh graphs, evaluated at 7–10 hops in both shuffled and ordered layouts. All checkpoints saw the same cases. The seeds vary the evaluation graphs for the selected checkpoint.

![Accuracy by hop for base, SFT, and SFT followed by GRPO, split by layout and evaluation set](figures/heldout-accuracy.png)

**Figure 5.** All three checkpoints on the original 1–6-hop validation split (solid, 100 graphs per depth and layout) and the three 7–10-hop transfer fixtures (dashed, 300 graphs per depth and layout). Transfer bands are pointwise 95% bootstrap intervals, resampling whole graphs. The connecting segment marks a change of fixtures.

On short shuffled validation prompts, accuracy was 68.50% for base, 91.50% for SFT, and 84.33% after GRPO. On the longer shuffled transfer fixtures, GRPO improved on SFT. The two splits use different graphs, so the change in scores across the boundary reflects both depth and fixture differences.

**Table 1.** Shuffled-table accuracy by held-out fixture seed.

| Shuffled tables | Base | SFT | SFT → GRPO |
|---|---:|---:|---:|
| 814210 | 51.00% | 67.75% | 76.50% |
| 814211 | 52.75% | 67.25% | 77.50% |
| 814212 | 50.25% | 66.75% | 79.00% |
| Pooled | 51.33% | 67.25% | 77.67% |

On 1,200 shuffled cases, the gain over SFT was 10.42 percentage points (paired 95% CI +8.17 to +12.67, resampling graphs). On 1,200 ordered cases, accuracy was 66.25% for base, 92.58% for SFT, and 94.75% for GRPO.

![Paired gains over base accuracy by hop and layout, with 95% confidence intervals](figures/accuracy-gain.png)

**Figure 6.** Accuracy change from base at each depth. Points show paired differences in percentage points, and bars show pointwise 95% bootstrap intervals obtained by resampling graphs. The shaded region marks the separate transfer fixtures.

## Where the models’ answers landed

![Stacked proportions of prediction outcomes by depth and checkpoint on shuffled tables](figures/heldout-outcomes.png)

**Figure 7.** Prediction outcomes by checkpoint on shuffled prompts. Lighter bars show 1–6-hop validation (100 cases per bar), and darker bars show 7–10-hop transfer (300 cases per bar). Earlier and later outcomes are identifiers on the lookup chain. Off-chain outcomes are identifiers elsewhere in the table.

**SFT largely removed off-chain answers.** On short shuffled validation, 20 of 600 base-model predictions pointed elsewhere in the table. Neither trained checkpoint made that error. On the longer transfer set, off-chain selections fell from 93 of 1,200 for base to nine for SFT and zero after GRPO. This suggests limited room for a shaped reward to help a warm-started model by teaching it to stay on the chain. Partial credit could still distinguish near and distant on-chain answers. The development comparison tested the two rewards from base initialization, so it leaves that warm-start comparison open.

**GRPO shifted where errors landed.** On short shuffled prompts, later-hop answers rose from 30 after SFT to 88 after GRPO, while earlier-hop answers fell from 21 to six. On longer shuffled prompts, earlier-hop predictions fell from 316 after SFT to 174 after GRPO. The GRPO advantage against early answers narrowed as the task got longer. It selected an earlier identifier in 18 of 300 cases at hop 7 and 83 of 300 at hop 10, still below SFT’s 105 at hop 10. In this fixture, hop 10 is the end of the chain, so there is no later-hop answer at that depth. The increase in earlier answers suggests a limit to the observed transfer at greater depth.

The examples show how these categories arise. In the worked seven-hop prompt, base and SFT selected the hop-five identifier, while GRPO found the endpoint. The nine-hop example shows the same kind of correction after SFT. The eight-hop example shows the trade-off in the other direction, where GRPO selected an identifier one hop beyond the target.

**Table 2.** Recorded predictions on three held-out prompts.

| Graph | Requested hops | Correct choice | Base | SFT | SFT → GRPO | Outcome |
|---:|---:|---|---|---|---|---|
| 4 | 7 | `E` · `SNIX` | `A` · `UNOH` (hop 5) | `A` · `UNOH` (hop 5) | `E` · `SNIX` (hop 7) | GRPO corrects an earlier-hop answer |
| 0 | 9 | `E` · `NADU` | `C` · `TZXR` (hop 3) | `E` · `NADU` (hop 9) | `E` · `NADU` (hop 9) | SFT corrects an earlier-hop answer |
| 11 | 8 | `B` · `XTMY` | `B` · `XTMY` (hop 8) | `B` · `XTMY` (hop 8) | `E` · `YPSC` (hop 9) | GRPO selects a later identifier |

These are three illustrative shuffled cases from seed 814210. The hop numbers locate each selected identifier on the known path. They describe the model’s output, while its internal computation remains unobserved.

## General capability checks

The adapters train on a narrow task, so we checked whether the lookup gains came with a drop in broader language and reasoning performance. We used the same 200 items per benchmark and the same scoring settings for each checkpoint.

- **ARC-Easy** asks multiple-choice science questions.
- **HellaSwag** asks the model to choose the most plausible continuation of an everyday situation.
- **GSM8K** asks the model to solve grade-school math word problems and return a numeric answer.

Lookup uses a single next-token prediction. For ARC-Easy and HellaSwag, we rank the full candidate answers by length-normalized token likelihood. For GSM8K, we let each checkpoint generate up to 768 tokens and score its extracted final number.

**Table 3.** Accuracy on matched benchmark samples across the three checkpoints.

| Capability check (200 items each) | Base | SFT | SFT → GRPO |
|---|---:|---:|---:|
| ARC-Easy | 87.0% | 87.0% | 87.0% |
| HellaSwag | 82.5% | 82.5% | 82.0% |
| GSM8K, 768-token budget | 91.0% | 91.5% | 91.5% |

Scores stayed within 0.5 percentage points of the base model on each sample. These checks provide a limited view of how well the adapters preserve general capabilities.

## Limitations

The results measure one checkpoint on synthetic multiple-choice lookup. The intervals capture variation across graphs for that checkpoint. Architectural attribution would require a loop-count or non-looped control. Open-ended lookup and transfer to real-world reference chains remain untested.

## Takeaways and further work

Inkling 2 Mini often lost track of the chain even when the entire table was in the prompt and the answer took a single token. That makes this a useful test of a skill that comes up whenever one reference leads to another. Following a software dependency to the package that introduces it, or tracing a report field back to its source column, requires the same basic operation. Those tasks also bring ambiguity and missing information, so a useful next test would use real dependency or lineage records with independently verified endpoints.

The gains came from a small training recipe. We used 1,000 supervised examples and 202 groups of sampled answers for the selected GRPO run. On fresh shuffled chains at 7–10 hops, beyond the depths used in either training stage, accuracy rose from 51.33% for the base model to 67.25% after SFT and 77.67% after GRPO. SFT did most of the work on shorter chains and remained the strongest checkpoint on shuffled 1–6-hop validation. The extra RL stage earned its place on the longer chains.

The shared layers make it tempting to ask whether successive passes track successive links. The accuracy curves alone leave room for other explanations, including distractor interference, sensitivity to row order, or difficulty keeping count. A mechanistic follow-up could probe for the current identifier and hop count after each pass in the base and adapted checkpoints, then patch activations across matched prompts to test whether those signals drive the answer. A matched loop-count or non-looped control would help isolate what the architecture contributes. Finding where the chain state is lost, or where post-training makes it easier to recover, could guide the choice of training examples or the allocation of compute in future compact models.

## Reproduction

[Public dataset and exact GRPO rollouts](https://huggingface.co/datasets/TurboFreeze/inkling-multihop-lookup/tree/154503120e6bc32c355ed97d579d1899f1bc1405) · [Evaluation and training commands](lookup/README.md)

[Selected GRPO adapter](https://huggingface.co/TurboFreeze/inkling-2-mini-lookup-grpo/tree/0eff6af9fca0f66830c8d3fb73a2dc126a4ab047) · [SFT warm start](https://huggingface.co/TurboFreeze/inkling-2-mini-lookup-sft/tree/194eb6b14cd946b3327c09f8dc9d5f841cce406e)

From the submission checkout, run the following on one H200 using the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

```bash
python competition/lookup/reproduce.py
```

In a clean Halo Hopper container with an empty Hugging Face cache and anonymous downloads, the command reproduced every reported shuffled seed score and both pooled layout scores in 16.4 minutes. For SFT and offline GRPO training, see the [commands and configuration](lookup/README.md).

## Platforms used

| Platform | Use |
|---|---|
| White Circle Halo | SFT and offline GRPO using the Hopper 1.3.0 image |
| Modal | Single-H200 jobs for training, rollout sampling, and evaluation. The clean base-versus-GRPO reproduction took 16.4 minutes. Modal Volumes stored checkpoints and evaluation outputs. |
| Hugging Face | Hosts Inkling 2 Mini, the synthetic dataset and GRPO rollouts, both LoRA adapters, and this interactive Static Space. It also provided the capability benchmark data. |
| GitHub | Hosted the project code and submission manifest. |
| VS Code and Docker | Local development and notebook inspection in a dev container. |
| OpenAI Codex | Assisted with implementation, experiment analysis, and the write-up. |

## Third-party materials

The lookup task was inspired by the [looped transformers experiments](https://drhb.github.io/blog/posts/looped-transformers/#code). We generated the lookup prompts and answer keys programmatically.

| Material | Version or source used |
|---|---|
| Thinking Machines Lab Inkling 2 Mini | [Base model revision `fcd43a4`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) |
| White Circle Halo | [Base commit `d182836`](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd), Hopper image `hopper-1.3.0` |
| ARC-Easy | [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc), `ARC-Easy` configuration, test split |
| HellaSwag | [`Rowan/hellaswag`](https://huggingface.co/datasets/Rowan/hellaswag), `default` configuration, validation split |
| GSM8K | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k), `main` configuration, test split |

The capability fixtures sampled 200 rows per benchmark with seed `814205` from the Hugging Face Parquet conversion refs. The original runs recorded the source URLs and sampled row indices. Immutable dataset revisions were not recorded for these three checks. [Capability evaluation code](lookup/capability_eval.py)

Team lead: @TurboFreeze
