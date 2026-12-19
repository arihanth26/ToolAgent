# Progress tracker

## Phase 2 (updated 2026-12-17): two independent measures

**A. Engineering readiness.** Implementation, tests, configs, offline validation, documentation, deployment readiness.
Status values: *verified* (completed and verified), *cpu-tested* (implemented and CPU-tested, awaiting GPU validation),
*partial*, *blocked*, *not started*.

| Component | Weight | Status | Credit | Evidence |
|---|---:|---|---:|---|
| Repo, packaging, CI (lint, 207 CPU tests, benchmark rebuild, queue validation) | 5 | verified | 5 | `.github/workflows/ci.yml` |
| Generic data pipeline (Glaive v2) | 8 | verified (Phase 1) | 8 | `reports/data/DATASET_REPORT.md` |
| Application benchmark, evaluator v2, statistics | 14 | verified | 14 | `reports/evaluation/BENCHMARK_DESIGN.md`, oracle = 100% on all suites |
| Domain/safety SFT data, 4 mixtures, leakage audits | 8 | verified | 8 | `data/processed/mixtures/*/manifest.json`, `tests/unit/test_domain_data.py` |
| Preference data v2 (hard negatives, execution-verified) | 5 | verified | 5 | `data/processed/preferences/pref_v2/manifest.json` |
| SFT pipeline (LoRA/QLoRA, mixtures, per-turn masking) | 8 | verified (GPU in Phase 1, CPU in Phase 2) | 8 | Phase-1 runs, `tests/integration/test_training_cpu.py` |
| DPO pipeline | 7 | verified (GPU) | 7 | five runs, `reports/experiments/final/registry.csv` |
| GRPO pipeline + reward presets | 8 | verified (GPU; vLLM rollouts untested) | 7 | four runs, peak 28 GiB, reward saturation logged |
| DDP (Experiment 5) | 4 | verified (2-GPU run and smoke test) | 4 | jobs 7797747, 7797748, 7812440 |
| Serving: vLLM launcher, gateway, load tester, HF bench, reports | 8 | partial (mock-backend tested; vLLM never launched; vLLM venv not created) | 5 | `tests/integration/test_serving.py` |
| Production agent and API (authorization, approvals, traces, 8 workflows) | 7 | verified | 7 | `tests/integration/test_workflows.py` |
| Portfolio site (7 sections, in-browser sandbox) | 7 | partial (builds and is visually checked; Pages deploys only from `main`) | 6 | `frontend/`, screenshots in the PR |
| Cluster queue, runbook, collection | 5 | verified (exercised on PACE, with recovery) | 5 | `cluster/waves/`, `reports/experiments/final/JOB_STATUS.md` |
| Reports and documentation | 6 | verified | 6 | `reports/TECHNICAL_REPORT.md`, `docs/audits/PHASE2_AUDIT.md` |
| **Total** | **100** | | **95** | **≈ 95% engineering readiness** |

**B. Verified scientific completion.** Only completed GPU runs, evaluated checkpoints and reproducible offline findings count.
Scripts, configs and queued jobs count for nothing.

| Experimental component | Weight | Verified so far | Credit |
|---|---:|---|---:|
| Benchmark construction and validation (offline, reproducible) | 10 | built, validated, frozen | 10 |
| Evaluator validity study (v1 false positives, Phase-1 re-score) | 5 | done | 5 |
| Exp 1: base / SFT / DPO / GRPO | 20 | all evaluated on 471 sealed cases; base replies re-scored with execution-v2.1, no case changed | 20 |
| Exp 2: LoRA vs QLoRA | 8 | full-epoch runs and five paired configurations evaluated | 8 |
| Exp 3: rank ablation | 6 | r8 / r16 / r32 (Glaive) and r8 to r64 (mixture) evaluated | 6 |
| Exp 4: data scaling | 6 | 10 / 25 / 50 / 100% evaluated | 6 |
| Exp 5: 1 vs 2 GPUs | 6 | both trained and measured; corrected 2-GPU rerun verified (7812441); communication overhead not measured | 6 |
| Exp 6: inference | 8 | HF base / unmerged / merged at batch 1, 4, 16; vLLM sweep not run | 4 |
| Exp 7: GRPO reward ablation | 10 | three of four presets evaluated, ablations at 150 steps instead of 300 | 7 |
| Exp 8: domain adaptation | 12 | mixtures trained, evaluated, three seeds on key configurations | 12 |
| Agent workflow evaluation | 4 | workflow suite evaluated for every candidate | 4 |
| Uncommitted reserve (RQ5 small-model study) | 5 | 0.5B base, SFT and DPO evaluated; no write-up of cost against quality | 4 |
| **Total** | **100** | | **92** |

**≈ 92% verified scientific completion.** This measures how much of the planned experimental program has been run and
evaluated. It does not measure the strength of the conclusions: most ablations have one seed, the benchmark is
synthetic and near saturation, 54 sealed cases share their grading keywords with the domain training targets
([audit](../../reports/evaluation/AUDIT.md)), and no independent human has reviewed it. On-policy DPO was added later and is not part
of the weighted program.

To reach 100: vLLM sweep (4), semantic GRPO preset and 300-step ablations (3), small-model write-up (1).


Weighted milestone accounting for the Phase-1 (≈40%) target. A deliverable counts only when its
acceptance check passes. *Measured* numbers live in `reports/`; nothing here is projected.

## Acceptance criteria

| Area (weight) | Criterion | Status | Evidence |
|---|---|---|---|
| **A. Repo & infra (8%)** | Installable package | ✔ | `pip install -e .[dev]`; CI workflow |
| | Clean architecture, typed modules | ✔ | `docs/architecture/ARCHITECTURE.md` |
| | CI (lint, format, tests) | ✔ | `.github/workflows/ci.yml` |
| | Setup docs | ✔ | README "Reproduce" |
| **B. Data (10%)** | Real function-calling dataset processed | ✔ | Glaive v2 @ pinned rev, 22,668 examples |
| | Valid normalized examples | ✔ | schema-validated calls; rejection reasons recorded |
| | Reproducible manifests | ✔ | byte-identical rebuild (eval-case SHA `fdb0f13b…`) |
| | Quality report | ✔ | `reports/data/DATASET_REPORT.md` |
| | Pipeline tests | ✔ | `tests/unit/test_glaive_parsing.py`, `test_dedup_split.py`, `test_formatting.py` |
| **C. Baseline (8%)** | Real base-model inference on held-out data | ✔ | A40 jobs, `reports/baseline/baseline-qwen3-4b-2507/` |
| | Correctness metrics, saved predictions | ✔ | predictions/scored JSONL, CSV, metrics, metadata |
| | Reproducible report | ✔ | identical metrics on re-run (deterministic greedy) |
| **D. SFT (14%)** | LoRA + QLoRA pipelines | ✔ | `src/toolagent/training/sft.py`, 4 configs |
| | GPU smoke tests | ✔ | `reports/sft/smoke-{lora,qlora}-qwen2.5-0.5b/` |
| | Meaningful completed training run | ✔ | 4B LoRA, 50% data, 1 epoch, A100: `reports/sft/sft-lora-r16-qwen3-4b-p050-a100/` |
| | Saved, reloadable adapter (fresh process) | ✔ | smoke reload jobs; 4B adapter reloaded by the eval and agent jobs |
| | Post-training eval vs baseline | ✔ | `reports/experiments/exp1_base_vs_sft/` (same SHA-pinned cases) |
| | Full-data LoRA vs QLoRA (4B) | partial | matched-step loss, throughput and memory measured; resume + eval queued (7790577–80) |
| | GPU memory + throughput | ✔ | `summary.json` per run |
| Agent/backend | Functional API + 3 workflows | ✔ | `tests/integration/test_agent_api.py` (10 tests) |
| Demo | Frontend foundation with real recorded results | ✔ | `frontend/`, `frontend/public/data/demo.json` |

## Log
- **2026-12-19:** Phase 3 reliability investigation. Traced load test (job 7827897) and continuation-prompt intervention
  (job 7828168) analysed; reports in `reports/reliability/`. Main cause: fine-tuned models stop after the first tool result;
  prompt variant did not change any workflow outcome. Retraining test not started (needs approval). Independent review
  and the external validation set are infrastructure only.
- **2026-12-17 (later):** 2-GPU rerun verified; base replies re-scored; mechanical benchmark audit.
- **2026-12-17:** Wave 1 and Wave 2 ran on PACE. Recovered: seed-44 evaluation, 2-GPU DDP (rerun running), on-policy
  mining (rerun running), on-policy DPO (resubmitted). Final analysis under a committed protocol. Details in
  `reports/experiments/final/`.
- **2026-12-16 (Phase 2, offline; PACE down for emergency maintenance all day):** audit; evaluator v2; 594-case benchmark;
  domain and safety data; mixtures; preferences v2; DPO and GRPO pipelines verified on CPU; DDP gloo equivalence; serving
  stack; production agent; experiment queue; portfolio site; reports. Jobs 7790577–80 remained queued and unverifiable
  (login refused); the queue tracks them as existing jobs.

- **2026-12-16**: Environment and cluster discovery (PACE ICE: account `coc`, QOS `coc-ice`, partition
  `coc-gpu`; A40/A100/L40S available; 16 h max walltime; scratch 85% full, ~45 GB free). Built the training
  venv (torch 2.15 + cu132; verified on an A40 with driver 615.71).
- Data pipeline built; Glaive v2 processed (35 s, deterministic).
- Baseline evaluation of Qwen3-4B-Instruct-2507 on A40 (job 7788756).
- Smoke SFT (0.5B LoRA/QLoRA, jobs 7788698/7788699) completed; fresh-process adapter reload verified
  (jobs 7788759/7788760).
- Main 4B LoRA/QLoRA SFT (p100, A40; 7788757/7788758) ran 1h45m segments ending at a hidden maintenance
  reservation (~06:53 EST); stopped at steps ~333/621 and ~260/621 with checkpoints at 300 and 200.
- 4B LoRA SFT on the 50% subset completed on an A100 (7789605, 27 min); evaluated on the baseline's exact cases
  (7789759); model-backed agent workflows run for base vs SFT (7789773).
- Resume + eval chain queued for after maintenance: 7790577 (LoRA) → 7790579, 7790578 (QLoRA) → 7790580.

## Milestone verdict

| Area | Weight | Verified |
|---|---:|---:|
| A. Repository & infrastructure | 8% | 8% |
| B. Data engineering | 10% | 10% |
| C. Baseline evaluation | 8% | 8% |
| D. SFT training | 14% | 13% (full-data LoRA/QLoRA quality pending; one completed 4B run + full evaluation done) |
| **Phase-1 total** | **40%** | **≈39%** of the project, plus the agent/API and demo foundation (required add-ons) and DPO/GRPO groundwork |

## Failures and fixes (kept for the record)

| Issue | Diagnosis | Fix |
|---|---|---|
| SFT jobs crashed at start | `warmup_ratio` removed in transformers 5 | pass a float `warmup_steps` (ratio semantics); added a kwarg audit against the installed `SFTConfig` |
| First cluster cap removed 75% of data | single-linkage MinHash chaining built 2.9k-member "template families" | cap per family = 25; force large families into train |
| App-suite SQL cases unfair | DB columns were not visible to the model | schema added to the `db_query` description; v1 results discarded |
| 342 MB profiler trace | full Chrome trace | keep `key_averages.txt` in git; raw trace stays on scratch |
| GPU idle ~20 min per 4B job | single-process chat-template tokenization (~22–60 ms/example) | multiprocess tokenization + integrity-checked cache (applies from the resumed runs onward) |
| Concurrent jobs could corrupt the shared token cache | identical temp file names | per-PID temp names + stats sidecar validation |
| Jobs pending "Reserved for maintenance" | walltime overlapped a reservation not visible to users | reduced to 1h45m; resume after maintenance |
| SIGTERM checkpoint did not happen at walltime | `set -e` (from env.sh) made the trapped `wait` exit the batch shell, so Slurm killed the trainer | `set +e` + wait-loop in the sbatch templates (verified locally); lost ~33/60 steps, recovered from periodic checkpoints |
| GitHub CI install step failed | `setup-uv` pre-creates a venv, so `uv venv` errored | switched to `setup-python` + pip; reproduced in a clean venv; CI green on `c2bcf8b` |
| SFT made the agent over-eager (abstention 100% → 73%) | finding, not a bug | targeted by DPO/GRPO next; runtime guards blocked the unsafe SQL |
