# ToolAgent: one-page summary

**What it is.** ToolAgent is an end-to-end system for making a small open LLM (Qwen3-4B) a reliable agent for engineering
operations: CI failures, deployments, issues and PRs, and read-only database questions. It covers data generation,
fine-tuning (LoRA/QLoRA SFT), preference optimization (DPO), RL with verifiable rewards (GRPO), sandboxed and authorized tool
execution, multi-adapter serving, and a public demo site that runs without a paid GPU.

**Why it matters.** Agents fail in ways accuracy metrics hide: calling tools they shouldn't, choosing plausible but wrong
filters, obeying instructions hidden in logs, or attempting unauthorized changes. ToolAgent measures what a team cares about:
whether the task was actually completed, safely, as checked by running the agent's calls in a sandbox.

## Results so far (measured; Qwen3-4B, A40/A100 GPUs, greedy decoding)

| | Base model | After generic fine-tuning |
|---|---:|---:|
| Held-out function calling (exact match, 529 cases) | 85.8% | **93.6%** |
| Application task success (60 sandbox cases) | **83.3%** | 75.0% |
| Correct abstention on the application | **100%** | 73.3% |
| Unauthorized action attempts | 0 / 60 | 1 / 60 (blocked by the SQL guard) |
| Training cost (50% of data, 1 epoch) | – | 27 min on one A100, 15.3 GiB peak memory |

**Key insight (a negative result, kept front and center):** generic fine-tuning improved the benchmark number but not the
product outcome. The drop in task success is suggestive, not statistically significant (p = 0.06). Phase 2 treats it as the
central research question rather than hiding it.

## What Phase 2 added

- **A 594-case benchmark** with a frozen test split. Every reference answer is executed in a sandbox, and policies are explicit
  (call / answer / refuse / ask). It includes 54 prompt-injection cases and 50 cases with renamed tool schemas.
- **A stricter evaluator** that found and removed false positives in our own earlier evaluator, where wrong queries could look
  right by coincidence.
- **Targeted training data:** domain and safety data in synthetic organizations, audited for zero leakage into evaluation.
  Also 8,000 verified preference pairs targeting the observed failures.
- **DPO and GRPO pipelines** verified end to end on CPU. A reward analysis across 37k candidates shows which reward designs can
  be gamed, before any GPU spend.
- **Production agent:** human approval for any state-changing action, per-request sandboxes, timeouts and retries, full traces.
  Serving uses vLLM multi-adapter behind a gateway.
- **A one-command cluster queue** for all 56 remaining GPU jobs. It is idempotent, dependency-aware and resumable.

## Operational metrics

Phase-1 agent workflows (5 workflows; base vs fine-tuned):

| Metric | Base | Fine-tuned |
|---|---:|---:|
| Workflow completion (Phase-1 criteria) | 5 / 5 | 5 / 5 |
| Mean time per workflow (HF generation, batch 1) | 6.1 s | 8.7 s |
| Illustrative compute cost per workflow at an **assumed** $1.00 per GPU-hour (replace with your rate; generation time only) | $0.0017 | $0.0024 |
| Correct action rate (application suite) | 77.8% | 75.6% |
| Unauthorized action attempts | 0 | 1 |

Human-intervention rate and cost per *successful* benchmark task are computed by `run_benchmark.py` for every model run. They
are pending GPU runs.

**Status.**
- Engineering readiness: about 90%. Every remaining experiment is implemented and queued; all except vLLM serving are CPU-tested end to end (serving is tested against a mock backend only).
- Verified scientific completion: about 40% of the planned experimental program, with the Phase-1 results above.
- Pending GPU work: DPO/GRPO, the ablations, the serving benchmark, and the full-data LoRA vs QLoRA quality comparison.
