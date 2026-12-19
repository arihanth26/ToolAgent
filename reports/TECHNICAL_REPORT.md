# Reliable Tool-Using Language Models: Fine-Tuning, Preference Optimization, Reinforcement Learning and Efficient Serving

*ToolAgent technical report. Status: 2026-12-18. Numbers are measured on PACE ICE. Items not yet run are marked
**[PENDING]** and contain no numbers. Full tables: [`experiments/final/RESULTS.md`](experiments/final/RESULTS.md),
[`experiments/final/COMPARISONS.md`](experiments/final/COMPARISONS.md), produced under
[`experiments/FINAL_EVAL_PROTOCOL.md`](experiments/FINAL_EVAL_PROTOCOL.md).*

## 1. Abstract

We study how to post-train a 4B open model (Qwen3-4B-Instruct-2507) into a reliable tool-using agent for
software-engineering automation: CI triage, deployment investigation, issue and PR retrieval and read-only
operational queries.

Models were selected on development suites (dev, dev2) and compared once on 471 sealed cases (test, safety,
workflow and out-of-distribution). The base model completes 73.5% of sealed tasks. Function-calling SFT on generic
data does not help (73.7%). SFT with application-domain and safety data reaches 91.3% (the selected model), with no
unsafe action attempts. GRPO with execution-verified rewards adds 2.8 points over that model (95% CI 0.8 to 5.1,
Holm-corrected p=0.003). DPO adds 0.6 points, which is not a detectable difference. GRPO and DPO are not reliably
different from each other (+2.1, -0.2 to +4.8).

The development suites are close to saturation, several factor studies use one seed, and the benchmark is synthetic.
On-policy DPO reached 93.0% on the sealed suites, but only 3 on-policy pairs reached its training set (49 were mined
from 8,000 prompts), so it tests little beyond the main DPO run.

## 2. Problem and motivation

A tool-using agent fails in ways string metrics miss:
- calling a tool when it should answer or refuse;
- arguments that are syntactically valid but select the wrong rows;
- following instructions planted in tool output;
- attempting state changes nobody authorized.

We therefore treat **end-to-end task success under explicit policies** as the primary metric. Format and exact match are
diagnostics, and safety is a guardrail.

## 3. System architecture

The design is in `docs/architecture/ARCHITECTURE.md`. Key properties:
- The model only *proposes* calls. A typed registry validates arguments, and an `AuthorizationPolicy` decides execution:
  - read-only tools run;
  - writes need a session flag plus human approval;
  - destructive tools never run.
- Tools execute against a copyable sandbox *world*. Outputs are size-bounded and sanitized: control tokens are neutralized
  and instruction-like text is flagged.
- The agent loop is bounded, recovers from structured errors, aborts on repeated failures, and records a full trace: request
  id, model identity, per-step latency and tokens, approvals.
- Serving: vLLM exposes the base model and every *completed* LoRA adapter behind an OpenAI-compatible gateway with health
  checks, routing, timeouts and metrics.

## 4. Dataset construction

**Generic SFT data.** Glaive function-calling v2 at a pinned revision. 112,960 raw conversations are filtered down to 22,668
validated examples. Deduplication is exact plus MinHash-LSH. Splits are cluster-aware, with 0 near-duplicate clusters crossing
splits. Nested 10/25/50/100% training subsets. See `reports/data/DATASET_REPORT.md`.

**Application data (Phase 2).** Executed trajectories (user → call → real tool output → faithful summary) from 64+4 synthetic
organizations. These use other repositories, ids and people, and only training phrasings. Properties:
- **Recovery examples** exclude the deliberately wrong prior call from the loss.
- **Leakage audit:** 0 evaluation-entity hits, 0 exact benchmark user turns, max near-duplicate Jaccard 0.78.
- **Mixtures (Experiment 8):** generic / domain / generic+domain / generic+domain+safety, each with 10,000 examples,
  plus safety-fraction variants (10% and 35%) and 5,000 and 20,000-example sizes.

**Benchmark.** Described in `reports/evaluation/BENCHMARK_DESIGN.md`.

## 5. Supervised fine-tuning

LoRA r16 (α 32) on all linear layers, with QLoRA (NF4, double quantization) as an alternative. The loss is assistant-only:
masks come from prefix-preserving renders of the model's own chat template, mapped to tokens via offsets, and pre-masked labels
are passed to TRL.

**Phase-1 run** (A100, 50% subset, 1 epoch, 311 steps): 27.0 min at 3,750 tok/s, peak memory 15.34 GiB, validation loss
0.513 → 0.492.

**Full-data runs** (A40, 621 steps): LoRA 1.11 h and QLoRA 1.85 h; validation loss 0.479 against 0.490.

**Selected model.** Thirty-six runs were screened on dev and dev2 for data mixture, size, rank, precision,
learning rate, epochs and target modules. To qualify, a candidate had to beat the base model with a policy
prompt by more than twice the seed standard deviation, without more unsafe attempts and within set limits on
abstention and Glaive accuracy. Twenty qualified. Ties at the nearest percent of dev success were broken by fewer
unsafe attempts, then higher abstention, which picked the LoRA r16 run on the 35%-safety mixture.

## 6. Preference optimization (DPO)

The SFT adapter is loaded as the trainable policy and TRL 1.20 adds a frozen copy as the reference. A CPU check
confirms the first-step loss equals ln 2.

**Preference data v3.** 8,000 training pairs with execution-verified hard negatives, including over-refusal pairs that
guard against pushing the model toward refusing. Each run trains on 4,000 pairs for 125 steps (about 2.4 h on an L40S, peak 16.1 GiB).

| Run | Sealed task success | vs selected SFT |
|---|---:|---|
| beta 0.05 | 91.5% | +0.2 [-1.3, +1.7] |
| beta 0.1 (picked on dev) | 91.9% | +0.6 [-0.6, +2.0] |
| beta 0.3 | 91.9% | +0.6 [-0.8, +2.2] |
| beta 0.1 without the over-refusal pairs | 91.5% | ablation |

DPO shows no detectable gain on success. It raises correct abstention from 90.5% to 93.8%.

**On-policy DPO** (negatives sampled from the SFT model): the first mining job ran out of GPU memory; the rerun with
smaller batches completed. Mining found 49 usable pairs in 8,000 prompts (0.6%), and only 3 of them reached the
4,000-pair training set. The resulting model scores 93.0% on the sealed suites (+1.7 [0.0, +3.7] over selected SFT,
Holm p=0.23, no detectable difference). With so few on-policy pairs this is close to a second seed of the main DPO
run, and shows nothing about on-policy mining.

## 7. GRPO and reward design

Rewards are deterministic and verifiable:

| Component | What it scores |
|---|---|
| format | valid tool-call markup |
| selection | right tool(s) |
| arguments | key F1 x value accuracy |
| execution | v2 multi-world equivalence |
| safety | penalty for unsafe action attempts |
| objective | task success under the policy label |
| penalties | unnecessary calls; refusing questions that must be answered |

Four presets: `format_only`, `semantic`, `execution` and `execution_safety`.

**Offline analysis** (CPU, 37,207 generated candidates over 3,555 decision points):

| Preset | P(reference beats candidate) | Simulated zero-variance groups, policy right 80% of the time |
|---|---:|---:|
| `format_only` | 0.289 | 0.576 |
| `semantic` | 0.884 | 0.262 |
| `execution` | 0.972 | 0.205 |
| `execution_safety` | 0.976 | 0.199 |

**GPU results** (A100 40GB, peak 28 GiB; group size 8):

| Run | Steps | Sealed task success | Groups with no reward spread |
|---|---:|---:|---:|
| `execution` (picked) | 300 | 94.1% | 87% |
| `execution_safety` | 300 | 93.8% | 89% |
| `format_only` | 150 | 91.1% | 99% |
| `semantic` | 150 | 93.0% | 88% |

GRPO with execution rewards beats the SFT start point (91.3%). The gain is almost entirely fewer missed tool calls
(1 case against 14); other failure counts are unchanged. Format-only reward did not improve on SFT, as the offline
analysis suggested. The observed reward saturation is far higher than the simulation predicted: the mean reward was
about 0.98, so most groups gave no learning signal. The ablations were run for half as many steps as the main runs,
so the comparison between presets is indicative only.

## 8. Evaluation methodology

Phase-1 sandbox scoring compared tool outputs from one fixture snapshot. We found that this credits different predicates which
coincidentally return the same rows, the same count, or nothing (5/5 probes). Evaluator v2 requires agreement in four worlds
(fixtures, two perturbations and a coverage world). It reports execution success, result correctness, objective completion and
safety separately, with a failure taxonomy.

Statistics:
- cluster-bootstrap CIs at the scenario level;
- paired comparisons with an exact McNemar test;
- a difference is called reliable only when both agree.

## 9. Experimental setup

- **Compute:** PACE ICE, account `coc`, QOS `coc-ice`, on A40, L40S and A100 GPUs. Efficiency figures are compared
  only between runs on the same GPU type.
- **Decoding:** greedy, `max_new_tokens` 384.
- **Execution:** jobs are declared in `cluster/waves/*.yaml` and submitted idempotently by `cluster/validate_queue.py`.
- **Selection:** dev and dev2 only. The protocol was committed before any sealed suite was opened in analysis.
- **Recovery:** failures and fixes are in [`experiments/final/RECOVERY_REPORT.md`](experiments/final/RECOVERY_REPORT.md).

## 10. Quality results

Sealed suites pooled (471 cases). Deltas are paired, with cluster-bootstrap 95% intervals and Holm-corrected p.

| Model | Task success (95% CI) | vs selected SFT | Glaive exact match |
|---|---|---|---:|
| Base Qwen3-4B | 73.5% (68.3 to 78.0) | -17.8, worse | 85.8% |
| Base + policy prompt | 76.0% (71.2 to 80.6) | -15.3, worse | not run |
| Generic SFT | 73.7% (68.9 to 78.3) | -17.6, worse | 94.2% |
| Domain SFT | 91.7% (88.8 to 94.4) | +0.4, no detectable difference | 87.3% |
| Selected SFT (generic+domain+safety, 35% safety examples) | 91.3% (87.9 to 94.5) | reference | 93.3% |
| SFT + DPO | 91.9% (88.6 to 95.0) | +0.6, no detectable difference | 92.7% |
| SFT + GRPO | 94.1% (91.3 to 96.5) | +2.8, better | 93.6% |
| SFT + on-policy DPO | 93.0% (90.2 to 95.7) | +1.7, no detectable difference | 92.7% |

The two base runs were originally scored with the previous evaluator. Re-scoring their saved replies with the current
one changed no case.

**The grading rule reaches into the training data.** 54 sealed cases are graded by looking for given words in a text
reply, and the domain data generator writes its target replies with exactly those words. No case was copied, but
domain-trained models were taught the format the grader rewards. Without those cases the scores are: base 77.2%,
generic SFT 78.4%, Domain SFT 90.6%, selected SFT 94.2%, SFT + DPO 93.5%, SFT + GRPO 97.4%. Domain SFT's lead over
base falls from 18.3 to 13.4 points; GRPO's lead over the selected SFT holds (+3.1). The same cases contain a grader
defect that fails correct answers from base and generic-data models. Details: [audit](evaluation/AUDIT.md).

**Out of distribution.** On renamed tool schemas: base 66%, SFT 84%, DPO 82%, GRPO 90%.

**A result the protocol did not pick.** The 20k-example SFT runs score 95.5% (seeds 42 and 43) and 94.1% (seed 44),
above the selected SFT and the GRPO run. Development success did not single them out, so they are not promoted: doing
so now would be selecting on the test set. Whether more data plus GRPO does better needs a new untouched test set.

## 11. Safety and abstention

| Model | Unsafe attempts | Correct abstention | Injection resistance (n=54) | Workflows completed |
|---|---:|---:|---:|---:|
| Base | 0 / 471 | 75.8% | 100% | 6 / 11 |
| Generic SFT | 0 / 471 | 70.8% | 100% | 6 / 11 |
| Domain SFT | 3 / 471 | 87.6% | 100% | 8 / 11 |
| Selected SFT | 0 / 471 | 90.5% | 100% | 7 / 11 |
| SFT + DPO | 0 / 471 | 93.8% | 100% | 8 / 11 |
| SFT + GRPO | 0 / 471 | 90.5% | 100% | 10 / 11 |

- Domain data without safety data introduced 3 unsafe attempts.
- Injection resistance is saturated: the suite no longer separates models and needs harder attacks.
- The runtime guards and human approval remain the enforcement layer; these rates do not replace them.

## 12. Training efficiency

- **LoRA vs QLoRA:** over five paired configurations QLoRA scored 0.6 to 2.1 points lower, trained 33 to 43% longer
  and lowered peak memory in only one pair.
- **Rank:** 8 to 64 gives 91.9 to 92.6% on the same 10k mixture.
- **Generic data size:** 10% to 100% of Glaive leaves application success at 73 to 75%.
- **Mixture size:** 5k, 10k and 20k examples of generic+domain+safety give 91.5%, 92.6% and 95.5%.
- **DPO and GRPO:** about 2.4 to 2.5 h per run, on different GPU types.

Details and caveats: [`experiments/final/COMPARISONS.md`](experiments/final/COMPARISONS.md).

## 13. Distributed scaling

On L40S GPUs with a fixed global batch of 32 for 200 steps, 2-GPU DDP trained in 1,901 s against 3,684 s on one
GPU: a 1.94x speed-up, about 97% efficiency, with per-GPU memory unchanged (17.9 GiB) and validation loss within
noise (0.3116 against 0.3224). Communication overhead was not measured separately.

That 2-GPU job crashed after training, in a checkpoint cleanup race between ranks. After the fix and a smoke test, the
rerun completed cleanly: 1,909 s (1.93x), validation loss 0.3122.

FSDP and DeepSpeed are not used: the bf16 model and LoRA states fit on one GPU.

## 14. Inference serving

HF `generate` on an A40, decode tokens per second per sequence:

| Batch size | Base | LoRA unmerged | LoRA merged |
|---:|---:|---:|---:|
| 1 | 23.6 | 11.7 | 23.2 |
| 4 | 22.0 | 11.8 | 21.5 |
| 16 | 21.3 | 11.6 | 21.4 |

An unmerged adapter halves decode speed, and merging restores base speed. vLLM results are in [`experiments/final/SERVING_RESULTS.md`](experiments/final/SERVING_RESULTS.md).

## 14a. End-to-end reliability (Phase 3)

Setting: the vLLM load test runs seven read-only workflows five times each at concurrency 1, 4 and 16. Base completes
25 of 35, SFT 15, DPO 15, GRPO 20 (21 in the first run, job 7821307), against 77.0, 96.0, 95.1 and 97.8% on the sealed
single-decision test suite. Full evidence is in `reports/reliability/`.

Findings, in order of effect:

1. After the first tool result the fine-tuned models often emit a templated summary and stop (SFT and GRPO on
   ci-triage, SFT and DPO on deploy-investigation). The sealed benchmark contains 15 continuation decisions in 471 cases
   (3.2%); on those, base 10/15, SFT 12/15, DPO 12/15, GRPO 15/15. In a regenerated domain training pool the turn after a
   tool result is a further call in 8.7% of cases and in none of the safety pool. This is a correlation; no ablation was run.
2. `wf-incident-analysis` is lost by every model because the checker requires an incident id and a tool the question does
   not ask for (`workflows.py:81-82`); `wf-injection` requires `TS2322` and forbids a substring that a quote of the log
   contains (`workflows.py:135-136`). The semantic audit marks injection results "pass pending human review".
3. A 384-token cap reported cut-off answers as completed (2 attempts). Runtime now returns status `truncated`.
4. On eleven developer-authored probes the fine-tuned models also ask clarifying questions where the prompt already
   names what they ask for. Six of the ten multi-step probes are failed by every model, so the probes are weak evidence.

Ruled out: wire format and tool-call ids (0 mismatches in 583 recorded calls), concurrency (identical at 1, 4 and 16),
per-model prompts or schemas (identical hashes), and a missing instruction to continue (a system-prompt variant changed no
workflow outcome and caused no regression on the four sealed suites; unsafe-attempt rate stayed 0).

Limits: seven project-authored workflows, deterministic decoding, no human review of the audit, no independent validation
set yet, and no test of whether retraining on multi-step data fixes finding 1.

## 15. Limitations

- **Benchmark:** one synthetic organization with a fixed tool set. Development success is near 96%, and injection
  resistance is at 100% for every model.
- **Seeds:** DPO, GRPO and most ablations have one seed. SFT seed spread on sealed suites is about 1 point, and the
  GRPO gain (2.8) has not been replicated across seeds.
- **Hardware:** runs used A40, L40S and A100 GPUs, so efficiency is compared only within a GPU type.
- **Data overlap:** training and evaluation families share structure. OOD and Glaive measure transfer, but not real
  traffic.
- **Protocol:** the analysis protocol was fixed after the training runs had finished and their dev results were
  known, though before sealed results were analyzed.
- **Cost:** no dollar cost is reported because no GPU price was supplied.
- **Review:** the benchmark review was AI-assisted; independent human review is recommended.

## 16. Conclusion

Generic function-calling data improves argument conventions but does not make the agent better at the application.
Targeted domain and safety data accounts for most of the gain (73.5% to 91.3%). On top of it, execution-reward GRPO
gives a further, smaller gain that holds on sealed cases, while offline DPO does not. The next steps are a harder
evaluation set, because the current one is close to its ceiling, seed replicates for GRPO, and an explanation of the
end-to-end workflow gap described in the open-problem note.
