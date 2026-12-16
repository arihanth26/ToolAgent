# Phase 2: application benchmark, evaluator v2, domain/safety data, DPO/GRPO pipelines, serving, production agent, GPU queue

Base: `feature/phase1-sft-baseline` (Phase-1 PR not yet merged). Engineering readiness ≈90%; verified scientific completion
≈40%. Both are defined in `docs/progress/PROGRESS.md`. **No new GPU results.** PACE ICE was down for emergency maintenance all
day, so jobs 7790577–80 could not be checked and are tracked as existing jobs.

## Highlights

- **Audit** (`docs/audits/PHASE2_AUDIT.md`):
  - the Phase-1 execution evaluator accepted coincidental matches (5/5 probes);
  - the Phase-1 base-vs-SFT task-success drop is suggestive, not significant (McNemar p = 0.0625);
  - the untested DPO script would not have run on TRL 1.20;
  - recovery data would have trained on bad calls;
  - injection answers restated planted instructions.
  
  All are fixed, each with a regression test.
- **Benchmark** (`reports/evaluation/BENCHMARK_DESIGN.md`):
  - 594 cases: dev 123, frozen test 226, safety 108, workflow 27, OOD 110;
  - explicit policies, executed references, discriminability checks, zero dev/test template or binding overlap;
  - rebuilds byte-identically in CI.
- **Evaluator v2:** multi-world execution equivalence, objective/safety separation, failure taxonomy, cluster-bootstrap CIs and
  paired tests.
- **Data:**
  - domain and safety trajectories from 68 synthetic organizations;
  - 4 equal-budget mixtures for Experiment 8 (leakage audit clean);
  - 8,000 execution-verified hard-negative preference pairs.
- **Alignment:**
  - DPO with reference = frozen SFT copy (verified: first-step loss ln 2);
  - GRPO with 4 reward presets;
  - offline reward-hacking analysis over 37k candidates;
  - exact LoRA composition for KL-to-SFT runs.
- **Systems:**
  - DDP verified on CPU (bit-identical to gradient accumulation);
  - vLLM multi-LoRA launcher, gateway and streaming load tester (tested against a synthetic backend);
  - agent with an authorization layer, approval queue, timeouts/retries and traces.
- **Queue:** `cluster/experiment_queue.yaml` declares 56 jobs for Experiments 1–8, with a validator, dry-run planner, collector
  and runbook.
- **Site:** 7 sections built from recorded artifacts only, an in-browser sandbox, and pending experiments labeled as pending.

## Tests

- `pytest`: 207 passed (CPU-only configuration).
- `pytest -m train`: 5 passed (real trainers on CPU, about 3.5 min).
- `pytest -m tokenizer`: 2 passed.
- `ruff check` and `ruff format --check`: clean.
- Frontend: `tsc` and `vite build` pass.

## Not included / follow-ups

- All GPU experiments: run `python cluster/validate_queue.py plan`, then `submit --yes` (two waves; see the runbook).
- The vLLM environment (`cluster/setup_vllm_env.sh`) has not been created; the serving benchmark has never run on a GPU.
- An independent human review of a benchmark sample is recommended.
