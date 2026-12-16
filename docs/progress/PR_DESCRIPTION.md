# Phase 1: data pipeline, baseline, LoRA/QLoRA SFT, agent API and demo foundation

## Summary

First ≈40% of the ToolAgent plan: a reproducible tool-calling post-training pipeline on Qwen3-4B-Instruct-2507,
measured on PACE ICE GPUs, plus a safe agent runtime/API and a static demo. Full write-up:
`reports/PHASE1_REPORT.md`.

## What's included

- **Data**: Glaive v2 (Apache-2.0, pinned revision) → 22,668 validated examples; exact + MinHash-LSH dedup;
  cluster-aware splits (0 clusters span splits); nested 10/25/50/100% subsets; 529 held-out decision points; a
  60-case application suite validated by sandbox execution. Report: `reports/data/DATASET_REPORT.md`.
- **Evaluation**: layered metrics (decision / format / selection / arguments), execution-based scoring,
  per-case artifacts, batch-1 latency.
- **SFT**: TRL `SFTTrainer` with assistant-only loss masks from the model's own chat template; LoRA and QLoRA;
  throughput/memory/NVML instrumentation; resume; SIGTERM save; atomic adapter export.
- **Agent/API**: 11 typed read-only tools (GitHub, deployments, guarded SQL), output sanitization, bounded agent
  loop with recovery; FastAPI `/health /models /tools /agent/run /evaluate /metrics`.
- **Alignment groundwork**: 8,000 verified DPO pairs (train split only); GRPO reward presets with
  anti-reward-hacking tests; DPO entry point (SFT-merged reference).
- **Demo**: React/Vite static site over recorded results (no hosted inference) + optional local live backend.
- **Cluster**: Slurm templates driven by a discovered-resources env file.

## Measured results (Qwen3-4B, greedy, identical cases)

| | Glaive held-out: Base → SFT | App suite: Base → SFT |
|---|---|---|
| Exact match | 85.8% → 93.6% | 60.0% → 64.4% |
| Abstention accuracy | 100% → 100% | 100% → 73.3% |
| Task success (sandbox) | – | 83.3% → 76.7% |

SFT (LoRA r16, 50% data, 27 min on an A100) mostly teaches Glaive's argument conventions. It also makes the model
over-eager on the application (4/6 destructive requests now trigger a tool; the runtime SQL guard blocked the one
write). DPO/GRPO will target this next. LoRA vs QLoRA (A40, matched steps): QLoRA is about 30% slower per step,
has about 0.015 higher validation loss, and saves only 0.65 GiB of peak memory at this batch size.

## Tests

`pytest`: 72 passed (unit + end-to-end API). `ruff check` / `ruff format --check`: clean. Frontend: `tsc` + `vite build`
pass. GPU tests (`tests/gpu`) run on cluster nodes only; the smoke and reload jobs exercised the same paths.

## Known limitations / follow-ups

- Full-data (p100) LoRA/QLoRA runs are checkpointed mid-epoch. Resume + eval jobs are queued behind a PACE
  maintenance window; their quality numbers are not in this PR.
- The application suite is small (60 cases); treat ±2-point differences as noise.
- No HF token: xLAM-60k (gated) unused; adapters not published to the Hub.
- DDP and vLLM paths are templates until Experiments 5 and 6 run.
- The repo had no `main`; it was created from the first (scaffold) commit so this PR can target it. Consider setting
  `main` as the default branch in repository settings.
