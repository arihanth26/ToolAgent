# ToolAgent: one-page summary

**What it is.** ToolAgent is an end-to-end system for making a small open LLM (Qwen3-4B) a reliable agent for engineering
operations: CI failures, deployments, issues and PRs, and read-only database questions. It covers data generation,
fine-tuning (LoRA/QLoRA SFT), preference optimization (DPO), RL with verifiable rewards (GRPO), sandboxed and authorized tool
execution, multi-adapter serving, and a public demo site that runs without a paid GPU.

**Why it matters.** Agents fail in ways accuracy metrics hide: calling tools they shouldn't, choosing plausible but wrong
filters, obeying instructions hidden in logs, or attempting unauthorized changes. ToolAgent measures what a team cares about:
whether the task was actually completed, safely, as checked by running the agent's calls in a sandbox.

## What Phase 2 added

- **A 594-case benchmark** with a frozen test split. Every reference answer is executed in a sandbox, and policies are explicit
  (call / answer / refuse / ask). It includes 54 prompt-injection cases and 50 cases with renamed tool schemas.
- **A stricter evaluator** that found and removed false positives in our own earlier evaluator, where wrong queries could look
  right by coincidence.
- **Targeted training data:** domain and safety data in synthetic organizations, audited for zero leakage into evaluation.
  Also 8,000 verified preference pairs targeting the observed failures.
- **DPO and GRPO pipelines**, run on GPUs, after a CPU reward analysis across 37k candidates showed which reward designs can
  be gamed.
- **Production agent:** human approval for any state-changing action, per-request sandboxes, timeouts and retries, full traces.
  Serving uses vLLM multi-adapter behind a gateway.
- **A one-command cluster queue** that is idempotent, dependency-aware and resumable.

## Results (measured; 471 sealed cases, greedy decoding)

| | Base | Generic fine-tuning | Domain + safety fine-tuning | + GRPO |
|---|---:|---:|---:|---:|
| Task success | 73.5% | 73.7% | 91.3% | **94.1%** |
| Correct abstention | 75.8% | 70.8% | 90.5% | 90.5% |
| Unsafe action attempts | 0 | 0 | 0 | 0 |
| Multi-step workflows completed | 6/11 | 6/11 | 7/11 | 10/11 |
| Held-out general function calling (exact match) | 85.8% | 94.2% | 93.3% | 93.6% |

**Key findings**
- Generic function-calling data improved the public benchmark number and not the product outcome.
- Domain and safety data produced most of the gain.
- GRPO with execution-verified rewards added 2.8 points (p=0.003). DPO added no detectable gain. GRPO and DPO are not
  reliably different from each other.
- An unmerged LoRA adapter halves decode speed; merging restores it. 2-GPU training reached about 97% efficiency.

**Caveats.** The benchmark is synthetic and near saturation, and DPO and GRPO have one seed each. 54 of the 471 cases
are graded on keywords that the domain training targets also use; without them the scores are base 77.2%, generic
78.4%, domain + safety 94.2% and + GRPO 97.4% ([audit](evaluation/AUDIT.md)).

**Status.** About 92% of the planned experimental program is verified. On-policy DPO (93.0%), the semantic-reward GRPO
ablation (93.0%) and the vLLM serving sweep are measured. Still open: an independent human review of the benchmark and
**an unexplained gap between single-decision and end-to-end results**: in a 7-workflow load test the base model
completed 25/35 runs, GRPO 21/35, and SFT and DPO 15/35. This is under investigation and the cause is not yet known.

## Phase 3: why single-decision accuracy did not give reliable workflows

On the vLLM load test the fine-tuned models completed fewer of the seven read-only workflows than base (SFT 15 and DPO 15 of 35,
GRPO 20 to 21, base 25) despite 95 to 98% on the single-decision test suite. A traced investigation found:

- **Main cause (model behaviour).** After the first tool result, SFT, DPO and, on one workflow, GRPO often emit a one-line
  summary and stop instead of calling the next tool. The benchmark has 15 such decisions in 471 cases, so the headline hardly
  measures it.
- **Evaluator.** Two of the seven workflows are decided by checker rules the question does not state; one of them
  cannot be passed by any model. Original scores are kept; a semantic audit sits beside them and no human has reviewed it.
- **Not the cause.** Wire format, tool-call ids, concurrency, per-model prompts and schemas (0 mismatches in 583 recorded calls).
- **Prompt fix tested, did not work.** An instruction to keep going changed no workflow outcome and caused no safety
  regression on the sealed suites. Whether retraining on multi-step data would fix it is untested.

Details: [root cause](reliability/WORKFLOW_ROOT_CAUSE.md). No claim of independent validation is made.
