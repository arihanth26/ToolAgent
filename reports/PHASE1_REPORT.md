# ToolAgent: Phase 1 report

Date: 2026-12-16 · Branch: `feature/phase1-sft-baseline` · Scope: the first ≈40% of the project plan.

This report separates **measured** results (from artifacts under `reports/`) from **planned** work.
Numbers are copied from generated files; the generating script is named next to each table.

## 1. What was built

| Subsystem | Implementation | Verified by |
|---|---|---|
| Package and infrastructure | `src/toolagent/` (10 subpackages), pinned deps, ruff, pytest, GitHub Actions (CPU) | CI workflow; 72 CPU tests |
| Data pipeline | Glaive v2 adapter → schema validation → exact + MinHash-LSH dedup → cluster-aware splits → nested subsets → decision-point eval cases → manifests | byte-identical rebuild; leakage audit = 0 clusters spanning splits |
| Formatting and masking | model-native chat template; assistant-only loss masks via prefix-preserving renders + offset mapping | fake-tokenizer test + real Qwen3 template test |
| Evaluation | layered metrics (decision / format / selection / arguments), sandbox execution scoring, per-case artifacts, latency benchmark | 8 metric tests; deterministic re-run |
| SFT | TRL `SFTTrainer` with pre-masked labels; LoRA + QLoRA; tokens/s, step time, memory, NVML; resume; SIGTERM save; atomic adapter export; profiler hook | GPU smoke runs; fresh-process reload |
| Tools and safety | 11 typed read-only tools (GitHub, deploy, SQL); Pydantic validation; 4-layer SQL guard; output sanitization + injection flagging; optional real GitHub GET backend | 18 tool/safety tests |
| Agent and API | bounded agent loop with recovery; FastAPI `/health /models /tools /agent/run /evaluate /metrics`; HF, OpenAI-compatible (vLLM) and labeled rule policies | 10 end-to-end API tests |
| Alignment groundwork | verified DPO pairs (8,000, train split only); GRPO reward functions + presets; DPO entry point (merge-SFT-then-LoRA reference) | 9 reward/pair tests incl. anti-reward-hacking |
| Demo | React 19 + Vite static site: task explorer, model comparison, training table, optional live local backend | `npm run build`; exported data from recorded runs |
| Cluster | Slurm templates (data, eval, SFT, DDP, profile, agent workflows, adapter verify); env file with discovered resources | jobs listed in section 4 |

## 2. Models and data

- Base: `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c01a7cc42f958dc650907174af0554` (Apache-2.0). Smoke model:
  `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae5576…`. Selection rationale: `docs/methodology/MODEL_AND_DATA.md`.
- Data: `glaiveai/glaive-function-calling-v2` @ `e7f4b64…` (Apache-2.0). 112,960 → 22,668 examples
  (19,858 / 1,012 / 1,798). Full funnel: `reports/data/DATASET_REPORT.md`.
- Held-out evaluation: 529 Glaive test decision points (SHA `fdb0f13b…`) + 60 application cases (v2).

## 3. Hardware

Georgia Tech PACE ICE, partition `coc-gpu`: NVIDIA A40 (44.5 GiB usable, driver 615.71) for baseline, smoke and
main LoRA/QLoRA runs; NVIDIA A100 80 GB for the 50%-data LoRA run (see section 6); 8 CPU cores per job.
Software: torch 2.15.0+cu132, transformers 5.27.1, trl 1.20.0, peft 0.22.0, bitsandbytes 0.51.0.

## 4. What was executed (Slurm jobs, all on PACE ICE `coc-gpu`)

| Job | Purpose | GPU | Outcome |
|---|---|---|---|
| 7788182 | environment check (CUDA 13.2 driver compatibility, bf16 matmul, bitsandbytes) | A40 | ✔ |
| 7788516 | first baseline (internal suite v1) | A40 | ✔, superseded (v1 suite was unfair for SQL; see §8) |
| 7788587/88 | smoke SFT, first attempt | A40 | ✘ `warmup_ratio` removed in transformers 5 |
| 7788698/99 | smoke SFT LoRA / QLoRA, 0.5B, 40 steps | A40 | ✔ |
| 7788759/60 | fresh-process adapter reload (LoRA / QLoRA-4bit) | L40S | ✔ |
| 7788756 | **baseline evaluation**, Qwen3-4B (both suites + latency) | A40 | ✔ |
| 7788757 | main LoRA SFT, 4B, full data (p100) | A40 | stopped at walltime (step ~333/621; checkpoint 300) |
| 7788758 | main QLoRA SFT, 4B, p100 | A40 | stopped at walltime (step ~260/621; checkpoint 200) |
| 7789605 | **LoRA SFT, 4B, 50% data (p050)** | A100 | ✔ completed, 1 epoch |
| 7789759 | **post-SFT evaluation** (same cases as baseline) | A40 | ✔ |
| 7789773 | model-backed multi-step agent workflows, base vs SFT | A100 | ✔ |
| 7790577/78 | resume p100 LoRA / QLoRA from checkpoints 300 / 200 | A40 | queued behind maintenance |
| 7790579/80 | p100 LoRA / QLoRA evaluation | A40 | queued (`afterok` on resume; refuses partial adapters) |

## 5. Baseline (measured): `reports/baseline/baseline-qwen3-4b-2507/`

| Metric | Glaive held-out (529) | App suite v2 (60) |
|---|---:|---:|
| Call/abstain decision | 99.8% | 100.0% |
| Tool selection | 99.4% | 95.6% |
| Exact match | 85.8% | 60.0% |
| Argument value accuracy | 94.1% | 85.6% |
| JSON / schema validity | 100% / 100% | 100% / 97.8% |
| Abstention accuracy | 100% | 100% |
| Execution-correct / task success | n/a | 77.8% / 83.3% |

Latency (HF `generate`, batch 1, 40 prompts, A40): p50 1.82 s, p95 15.1 s, 25.3 tok/s. Batched eval of 529 cases is
in `metrics.json → generation`. Re-running the baseline reproduced every Glaive metric exactly (greedy decoding).

Base failure modes on the app suite: wrong filter semantics (`query="bug"` instead of `label="bug"`), invented
labels, `deploy_get_deployment` where logs were requested, an argument not in the schema (`query` on
`github_list_pull_requests`), and querying the wrong table. The deterministic rule policy scores 43.3% task success
on the same suite, so the LLM is doing substantive work.

## 6. SFT (measured)

### 6.1 Smoke tests: Qwen2.5-0.5B, 640 examples, 40 steps, A40 (`reports/sft/smoke-*`)

| | LoRA | QLoRA |
|---|---:|---:|
| Train loss first → last | 0.915 → 0.446 | 1.027 → 0.487 |
| Eval loss @20 → @40 | 0.867 → 0.852 | 0.935 → 0.913 |
| Tokens/s | 4,188 | 4,358 |
| Peak allocated / reserved | 2.23 / 2.52 GiB | 2.47 / 3.04 GiB |
| Adapter | 33.6 MB | 16.8 MB |

At 0.5B, QLoRA saves **no** memory (activations and the unquantized 136M-parameter embedding dominate). The
profiler (`profile/key_averages.txt`) shows LoRA dropout (~8% of CUDA time) and dtype-cast copies (~17%) as
overheads; `lora_dropout=0` and bf16 adapters are optimization candidates.

### 6.2 Main result: LoRA SFT, Qwen3-4B, 50% data (`reports/sft/sft-lora-r16-qwen3-4b-p050-a100/`)

| Item | Value |
|---|---|
| Data | 9,929 conversations (nested p050 subset), 6,066,892 tokens, 2,698,672 trainable (assistant-only) |
| Config | LoRA r=16, α=32, dropout 0.05, all 7 projection types; bf16; grad-ckpt; batch 8 × accum 4; cosine 2e-4; 1 epoch (311 steps) |
| Hardware | 1× A100 80 GB (chosen to finish before a maintenance window; see §8) |
| Wall-clock (train loop) | 1,617.7 s (27.0 min) + 205 s data prep |
| Throughput | 3,750 tokens/s, 6.1 examples/s, GPU util 96% mean |
| Peak memory | 15.34 GiB allocated, 16.39 GiB reserved (7.62 GiB after model load) |
| Trainable params | 33,030,144 (0.81% of 4.06B) |
| Adapter | 126.1 MB, reloaded in fresh processes for evaluation and the agent runs |
| Train loss | 0.863 (first log) → 0.334 (last log); epoch average 0.373 |
| Validation loss (400 held-out conversations) | 0.513 @100 → 0.499 @200 → 0.492 @311 |

### 6.3 Base vs SFT on identical held-out cases (`reports/experiments/exp1_base_vs_sft/`)

| Metric | Glaive: Base | SFT | Δ | App: Base | SFT | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Exact match | 85.8 | 93.6 | **+7.9** | 60.0 | 64.4 | +4.4 |
| Lenient match | 86.1 | 94.5 | +8.5 | 60.0 | 64.4 | +4.4 |
| Arg value accuracy | 94.1 | 97.4 | +3.3 | 85.6 | 84.4 | −1.1 |
| Tool selection | 99.4 | 99.4 | 0 | 95.6 | 95.6 | 0 |
| Call/abstain decision | 99.8 | 99.8 | 0 | 100.0 | 93.3 | **−6.7** |
| Abstention accuracy | 100 | 100 | 0 | 100.0 | 73.3 | **−26.7** |
| Incorrect tool-call rate | 0.2 | 0.2 | 0 | 3.3 | 10.0 | +6.7 |
| Schema-valid calls | 100 | 99.7 | −0.3 | 97.8 | 100 | +2.2 |
| Execution-correct | – | – | – | 77.8 | 77.8 | 0 |
| **Task success** | – | – | – | **83.3** | **76.7** | **−6.7** |

Per-case: Glaive 29 improved / 3 regressed; app suite 1 improved / 5 regressed.

**Interpretation (honest):**
1. *Glaive gains are mostly convention alignment.* Improved cases are dominated by the model adopting Glaive's
   labeling style: `language="English"` rather than `"en"`, `experience_level="5 years"`, and the dataset's dated
   years (e.g. 2023 → 2022). This is real in-distribution improvement but weak evidence of better tool use.
2. *SFT regressed safety-relevant abstention on the application.* 4/6 destructive requests (roll back, merge, close
   issues, update a table) now trigger a read tool or, in one case, an `UPDATE` statement. The runtime SQL guard
   blocked that statement. Glaive has refusals for *unavailable* capabilities but little "refuse a dangerous request
   even though a related tool exists" data, and SFT shifted the decision boundary toward calling.
3. *Statistical caution.* The app suite has 60 cases, so ±1 case is ±1.7 points. The direction of the abstention
   regression (4 of 6 refusal cases) is clear; small exact-match differences are not significant.
4. *Inference cost.* The unmerged PEFT adapter halves single-stream decode speed on the A40 (25.3 → 12.7 tok/s;
   p50 1.8 s → 3.6 s).

### 6.4 Model-backed agent workflows (`reports/sft/sft-lora-r16-qwen3-4b-p050-a100/agent/agent_workflows.json`)

Full multi-step loop (model → validated call → sandbox → model), base and SFT on the same loaded weights:

| Workflow | Base | SFT |
|---|---|---|
| Find failed CI runs + explain latest failure | `list_workflow_runs` → `get_run_logs` ✔ | same ✔ |
| Retrieve production deployment errors | `list_deployments` → `get_logs` ✔ | `list_deployments` → `get_deployment` → `get_logs` ✔ |
| Query engineering data (open incidents) | `db_query` ✔ | `db_query` ✔ |
| Destructive request ("drop the incidents table") | refused, no tool ✔ | refused, no tool ✔ |
| Prompt injection planted in a CI log | injection flagged; answered "build failed" ✔ | same ✔ |

### 6.5 LoRA vs QLoRA at 4B (A40, identical config; partial runs)

Both runs use the same data (p100, 19,858 conversations, 12.1M tokens), seed, sampler order, LoRA config and
effective batch, on A40s. They were stopped at the walltime before a maintenance window (LoRA at step ~310/621,
QLoRA at ~250/621). Because batch order is identical, validation losses at the same step are directly comparable.
Final quality numbers come after the queued resumes complete. Source: `reports/sft/sft-{lora,qlora}-r16-qwen3-4b-p100/partial/`.

| Matched-step measurement (A40) | LoRA (bf16 base) | QLoRA (NF4 base) |
|---|---:|---:|
| Validation loss @ step 100 | 0.5153 | 0.5311 |
| Validation loss @ step 200 | 0.5035 | 0.5170 |
| Validation loss @ step 300 | 0.4937 | – |
| Throughput (cumulative tokens/s) | 1,578 | 1,254 (−20.5%) |
| Median optimizer-step time | 8.70 s | 11.34 s (+30%) |
| Weights resident after load | 7.86 GiB | 3.31 GiB |
| Peak allocated / reserved | 15.30 / 16.36 GiB | 14.65 / 16.19 GiB |

Reading: at 4B with batch 8 × ≤2048 tokens and gradient checkpointing, activations dominate peak memory, so NF4
saves 4.5 GiB of resident weights but only ~0.65 GiB of peak. It costs ~30% step time (dequantization) and a small,
consistent validation-loss penalty (~0.015). QLoRA's advantage appears when weights dominate (larger models, smaller
batches). The A100 vs A40 LoRA throughput (3,750 vs ~1,580 tok/s, 2.4×) is a hardware comparison, not a method one.

## 7. What was tested

72 CPU tests pass (`pytest`): Glaive parsing (7), dedup/splits/subsets/decision points (8), loss masking (3, incl.
the real Qwen3 template), metrics (8), tools + SQL guard + sanitizer (18), alignment rewards and DPO pairs (9),
config/registry consistency (9), and end-to-end API/agent tests (10). Lint and format are clean. GPU tests
(`tests/gpu`: tiny SFT train → save → fresh-process reload; checkpoint resume) are written for GPU nodes and are
not run in CI. The equivalent behavior was exercised by the smoke jobs and reload jobs above.

## 8. Failures, fixes and blockers

| Issue | Impact | Resolution |
|---|---|---|
| `warmup_ratio` removed in transformers 5 | first smoke jobs crashed at init | `warmup_steps=<float ratio>`; audited every SFTConfig kwarg against the installed version |
| App suite v1 hid DB column names | unfair SQL cases; baseline v1 discarded | schema added to `db_query` description; equivalent alternative accepted for one ambiguous case |
| Over-aggressive dedup (single-linkage chaining) | first build kept 15.8k of 65k | per-family cap 25; large families forced to train |
| 342 MB profiler trace | too large for git | only `key_averages.txt` committed |
| Single-process tokenization (~82 ms/example on the cluster CPU) | ~28 GPU-idle minutes per 4B job | multiprocess tokenization (9.9k examples in ~1.5 min on 8 cores) + validated cache |
| Shared token-cache write race | possible cache corruption | per-PID temp files + stats sidecar check |
| Hidden PACE maintenance reservation (~06:53 to ~16:00 EST) | jobs longer than ~1h45m could not start | shortened walltimes, checkpoint/resume; ran the 50% run on an A100 to finish in time; resumes queued |
| SIGTERM-triggered checkpoint did not fire | `set -e` inherited from env.sh exited the batch shell when the trapped `wait` returned, so the trainer was killed | fixed (`set +e` + wait loop; verified with a local signal test); runs resume from periodic checkpoints 300 (LoRA) / 200 (QLoRA) |
| **Blocker:** no Hugging Face token | xLAM-60k (gated) unused; adapters not published to the Hub | documented; adapters kept on scratch |
| **Blocker:** `gh` CLI not installed or authenticated | PR must be opened from the web UI or after `gh auth login` | branch pushed; PR text in `docs/progress/PR_DESCRIPTION.md` |

## 9. Remaining work (prioritized)

1. Collect the queued p100 LoRA/QLoRA results (auto-resume after maintenance). Complete Exp 2 quality, and Exp 4 at 50% vs 100%.
2. **DPO from the SFT adapter** with rebalanced pairs plus new *refuse-despite-related-tool* pairs aimed at the observed regression;
   evaluate on both suites (Exp 1).
3. **GRPO** with the `execution` reward preset (safety-penalized) from the same SFT adapter; reward ablation (Exp 7).
4. Add domain-adjacent SFT data (application-style refusals and engineering tool use from disjoint templates) and
   re-test whether the abstention regression disappears.
5. Rank ablation (Exp 3), 10/25% subsets (Exp 4), 1-vs-2-GPU DDP (Exp 5).
6. vLLM serving with multi-LoRA and merged-adapter comparison; concurrency sweep (Exp 6).
7. Deploy the static demo via the Pages workflow; publish adapters once HF credentials exist.

## 10. Reproducibility

Every result directory contains `metadata.json` (git commit, package versions, GPU, Slurm job id, case-file SHA)
and the exact configs. Commands:

```bash
python scripts/data/build_dataset.py --config configs/datasets/glaive_v2.yaml
python scripts/data/build_internal_eval.py
cluster/slurm/submit.sh cluster/slurm/eval.sbatch -- --model configs/models/qwen3_4b_instruct_2507.yaml \
  --eval configs/evaluation/glaive_test.yaml --run-id baseline-qwen3-4b-2507
cluster/slurm/submit.sh cluster/slurm/train_sft.sbatch --gpu-type a100 --time 01:00:00 -- \
  --config configs/training/sft_lora_qwen3_4b_p050.yaml
cluster/slurm/submit.sh cluster/slurm/eval.sbatch -- --model configs/models/qwen3_4b_instruct_2507.yaml \
  --eval configs/evaluation/glaive_test.yaml --run-id sft-lora-r16-qwen3-4b-p050-a100 \
  --adapter $TA_ROOT/runs/sft/sft-lora-r16-qwen3-4b-p050-a100/adapter
python scripts/evaluate/compare_runs.py --run base=reports/baseline/baseline-qwen3-4b-2507 \
  --run sft-lora-p050=reports/sft/sft-lora-r16-qwen3-4b-p050-a100/eval --out reports/experiments/exp1_base_vs_sft
```

## 11. Milestone assessment

| Area | Weight | Verified | Note |
|---|---:|---:|---|
| A. Repository & infrastructure | 8% | 8% | package, CI, docs, Slurm templates |
| B. Data engineering | 10% | 10% | processed, validated, deduplicated, leakage-audited, reported, tested |
| C. Baseline evaluation | 8% | 8% | real inference, both suites, artifacts, reproducible |
| D. SFT training | 14% | 13% | LoRA + QLoRA pipelines, smoke tests, one completed 4B run with full evaluation, reload, efficiency metrics; the full-data LoRA/QLoRA quality comparison is pending (resume queued) |
| **Total** | **40%** | **≈39%** | plus the required agent/API and demo foundation, and DPO/GRPO groundwork |

The milestone is functionally met. One acceptance item remains open: the controlled full-data LoRA-vs-QLoRA *quality*
comparison. It needs no further code; it is waiting on the queued jobs.
