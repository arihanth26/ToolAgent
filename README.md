# ToolAgent

**Fine-tuned LLMs for reliable AI agents and software automation.**

ToolAgent is an end-to-end post-training and agent system for *tool calling*: selecting the right API,
producing schema-valid arguments, abstaining when no tool fits, and recovering from errors. It is applied
to software-engineering automation: triaging failing CI runs, debugging deployments and answering
questions over engineering data. Everything runs in a sandbox, so the agent executes real (read-only) tool
calls rather than imitating them.

> **Status: Phase 2.** Engineering readiness is **≈90%** and verified scientific completion is **≈40%** (two separate measures;
> see [`docs/progress/PROGRESS.md`](docs/progress/PROGRESS.md)).
> - Every remaining experiment is implemented, verified on CPU where possible, and declared in an idempotent GPU queue.
> - GPU results exist only for the baseline, generic SFT and the LoRA/QLoRA efficiency comparison. Everything else is marked
>   *pending*, and **nothing is projected**.
>
> **Live experiment dashboard:** [`reports/experiments/DASHBOARD.md`](reports/experiments/DASHBOARD.md) (rendered by GitHub; committed
> snapshots, no cluster access needed) · interactive site: https://arihanth26.github.io/ToolAgent/#experiments
>
> Further reading:
> - one-page summary: [`reports/EXECUTIVE_SUMMARY.md`](reports/EXECUTIVE_SUMMARY.md)
> - technical report: [`reports/TECHNICAL_REPORT.md`](reports/TECHNICAL_REPORT.md)
> - audit of Phase 1: [`docs/audits/PHASE2_AUDIT.md`](docs/audits/PHASE2_AUDIT.md)
> - benchmark design: [`reports/evaluation/BENCHMARK_DESIGN.md`](reports/evaluation/BENCHMARK_DESIGN.md)
> - Phase-1 report: [`reports/PHASE1_REPORT.md`](reports/PHASE1_REPORT.md)

## Central research question

Generic function-calling SFT raised held-out exact match (85.8% → 93.6%) but **not** application task success (83.3% → 75.0%
on a 60-case sandbox suite under the stricter Phase-2 evaluator). That drop is suggestive, not significant: exact McNemar
p = 0.0625. The SFT model was more willing to call tools when it should have answered or refused.

Phase 2 builds what is needed to explain and fix this:

| Component | What it is |
|---|---|
| Benchmark | [594 cases](reports/evaluation/BENCHMARK_DESIGN.md) with explicit call / answer / refuse / clarify policies, executed gold references, a frozen test split, injection and renamed-schema suites, and bootstrap CIs with paired tests |
| Evaluator v2 | Requires a call to produce the right result in four sandbox worlds. This removes coincidental matches found in the Phase-1 evaluator. |
| Training data | Domain and safety trajectories from synthetic organizations disjoint from evaluation; 4 equal-budget mixtures (Experiment 8) |
| DPO | 8,000 execution-verified hard-negative pairs |
| GRPO | 4 reward presets, analyzed for hackability on 37k candidates before any GPU time |
| Serving | vLLM multi-LoRA serving behind a gateway, with streaming load tests |
| Agent | Authorization layer with human approval for state changes |
| Cluster queue | [56 GPU jobs](cluster/README_RUNBOOK.md) |
| Demo | A static portfolio site with an in-browser sandbox |

## Why this project

Agents fail in boring, expensive ways: they call the wrong endpoint, invent a parameter, pass `"1"` where an
integer is required, run a write query when asked a question, or obey instructions hidden in a log file.
ToolAgent treats each of these as a measurable failure mode, trains against them, and enforces safety in the
runtime instead of trusting the model.

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline (PACE ICE A40 GPUs, Slurm)"]
    D[(Glaive v2<br/>pinned rev)] --> N[normalize + validate] --> X[exact + MinHash dedup] --> S[cluster-aware splits]
    S --> T[chat-template tokenization<br/>assistant-only loss] --> SFT[LoRA / QLoRA SFT<br/>TRL]
    S --> P[verified DPO pairs]
    SFT --> A[(adapter)]
    A -.planned.-> DPO[DPO] & GRPO[GRPO w/ sandbox rewards]
    S --> E[held-out cases] --> H[eval harness:<br/>layered metrics + execution]
    APP[app eval suite] --> H
    A --> H --> R[(reports/)]
  end
  subgraph Online["Online agent"]
    C[client] --> API[FastAPI] --> L[agent loop] --> PO{policy:<br/>HF / vLLM / rule fixture}
    L --> REG[tool registry<br/>Pydantic validation] --> G[read-only guards:<br/>SQL, sanitizer] --> F[(sandbox fixtures /<br/>GitHub GET API)]
    UI[static demo] --> R
  end
  A --> PO
```

Details: [`docs/architecture/ARCHITECTURE.md`](docs/architecture/ARCHITECTURE.md).

## Supported workflows (11 read-only tools)

| Domain | Tools | Example request |
|---|---|---|
| CI / GitHub | `github_list_workflow_runs`, `github_get_run_logs`, `github_search_issues`, `github_list_pull_requests`, `github_get_repo` | "Which CI runs are failing in acme/payments-api?" → logs for run 9103 |
| Deployments | `deploy_list_deployments`, `deploy_get_deployment`, `deploy_get_logs` | "What went wrong with dep-1041?" → migration lock timeout |
| Engineering data | `db_list_tables`, `db_describe_table`, `db_query` (guarded SQLite) | "How many open incidents are there?" |

Safety, enforced by the runtime rather than the model: only read-only tools are registered; arguments are
validated before execution; SQL is guarded by lexical checks, `query_only`, an authorizer allow-list and a
VM-step budget; tool output is sanitized so it cannot forge chat-template turns, and instruction-like text is
flagged; the loop is bounded and aborts on repeated failures. The GitHub tools can switch from fixtures to
the real GitHub REST API (`TOOLAGENT_GITHUB_BACKEND=api`, GET only).

## Stack

PyTorch 2.15 (CUDA 13.2) · Transformers 5.27 · TRL 1.20 · PEFT 0.22 · bitsandbytes 0.51 · Accelerate 1.16 ·
Pydantic 2 · FastAPI · jsonschema · Slurm on Georgia Tech PACE ICE (NVIDIA A40 48 GB) · React 19 + Vite + TypeScript ·
ruff + pytest + GitHub Actions. Exact pins: [`pyproject.toml`](pyproject.toml).

## Data

| Source | License | Use |
|---|---|---|
| [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) @ `e7f4b64` | Apache-2.0 | Training + held-out test |
| ToolAgent application suite (60 hand-built, sandbox-validated cases) | this repo | Application evaluation |
| Salesforce/xlam-function-calling-60k | CC-BY-4.0, gated | Not used yet (no HF token in this environment) |
| Salesforce/APIGen-MT-5k | CC-BY-NC-4.0 | Not used (non-commercial) |

112,960 raw → **22,668** examples after parsing, schema validation, exact dedup (−18,181) and near-duplicate
clustering. Whole clusters go to a single split, so **0 clusters span train/val/test**. Splits:
19,858 / 1,012 / 1,798, with nested 10/25/50/100% training subsets. Report:
[`reports/data/DATASET_REPORT.md`](reports/data/DATASET_REPORT.md).

## Fine-tuning methodology

- Base: **Qwen/Qwen3-4B-Instruct-2507** @ `cdbee75` (Apache-2.0, native `<tool_call>` format). Smoke tests use Qwen2.5-0.5B-Instruct.
- Formatting uses the model's own chat template. **Assistant-only loss**: masks come from prefix-preserving
  renders and are mapped to tokens via offsets; prompt, tool schemas and tool responses are never trained on.
  The `<|im_end|>` stop token *is* trained on.
- LoRA r=16, α=32, dropout 0.05 on all attention + MLP projections; QLoRA adds NF4 double-quantized base weights
  and a paged 8-bit AdamW optimizer. bf16, gradient checkpointing, length-grouped batching, effective batch 32,
  cosine LR 2e-4, 3% warmup, one epoch.
- Fault tolerance: resume from the last checkpoint, save-and-stop on SIGTERM (Slurm `--signal`), atomic
  adapter export, and a run manifest with status.

## Results (measured)

<!-- RESULTS:START -->
Qwen3-4B-Instruct-2507, greedy decoding, identical case files (SHA-pinned), evaluated on an NVIDIA A40.
SFT = LoRA r=16, one epoch on the 50% nested Glaive subset (9,929 conversations, 6.07M tokens).
Generated table: [`reports/experiments/exp1_base_vs_sft/COMPARISON.md`](reports/experiments/exp1_base_vs_sft/COMPARISON.md).

| Metric | Glaive held-out (529): Base | SFT | App suite (60): Base | SFT |
|---|---:|---:|---:|---:|
| Exact call match | 85.8% | **93.6%** | 60.0% | 64.4% |
| Argument value accuracy | 94.1% | **97.4%** | 85.6% | 84.4% |
| Tool selection | 99.4% | 99.4% | 95.6% | 95.6% |
| Call/abstain decision | 99.8% | 99.8% | 100.0% | **93.3%** |
| Abstention accuracy | 100.0% | 100.0% | 100.0% | **73.3%** |
| Execution-correct calls (sandbox) | n/a | n/a | 77.8% | 77.8% |
| Task success (sandbox) | n/a | n/a | 83.3% | **76.7%** |
| JSON / schema-valid calls | 100 / 100% | 100 / 99.7% | 100 / 97.8% | 100 / 100% |

**What this shows.** SFT on Glaive raises held-out exact match by 7.9 points (29 cases improved, 3 regressed),
but most gains are the model adopting the dataset's argument conventions (`"English"` instead of `"en"`, Glaive's
date style). On ToolAgent's own application suite, the same SFT **regresses**: it now calls tools on 4 of 6
destructive requests it previously refused (including an `UPDATE ...` that the runtime SQL guard blocked). Task
success drops from 83.3% to 76.7%. Generic tool-use SFT data makes the model over-eager, and that is the failure
the DPO (`unnecessary_call` pairs) and GRPO (safety-penalized execution rewards) stages target next.

Model-backed multi-step agent runs (base and SFT) complete all three application workflows with the expected
tools, refuse the destructive request, and ignore a prompt injection planted in a CI log
([`agent_workflows.json`](reports/sft/sft-lora-r16-qwen3-4b-p050-a100/agent/agent_workflows.json)).

| Training / inference efficiency (measured) | Value |
|---|---|
| LoRA SFT, 4B, A100 80GB: wall-clock / throughput / GPU util | 27.0 min / 3,750 tok/s / 96% |
| LoRA vs QLoRA, 4B, A40, same config: throughput / median step time | 1,578 vs 1,254 tok/s / 8.7 vs 11.3 s (QLoRA +30%) |
| LoRA vs QLoRA: validation loss at matched steps 100 / 200 | 0.515 / 0.504 vs 0.531 / 0.517 |
| LoRA vs QLoRA: peak GPU memory (resident weights) | 15.3 vs 14.65 GiB allocated (7.9 vs 3.3 GiB) |
| Trainable params / adapter size | 33.0M (0.81%) / 126 MB |
| HF generate, A40, batch 1: base vs unmerged LoRA | 25.3 vs 12.7 tok/s; p50 latency 1.8 s vs 3.6 s |

The full-data (p100) LoRA and QLoRA runs on A40 are checkpointed and queued to resume after a PACE maintenance
window. Their quality numbers are **not** reported yet.
<!-- RESULTS:END -->

**Baseline finding:** the modern base model already saturates the *format* layer on Glaive (100% valid JSON, 99.8%
correct call/abstain decisions). The remaining errors are argument values and application-specific conventions
(filters, labels, SQL).

## Reproduce

```bash
# CPU: environment, data, tests (macOS/Linux, Python 3.11+)
uv venv --python 3.12 && uv pip install -e ".[dev,tokenize]"
python scripts/data/build_dataset.py --config configs/datasets/glaive_v2.yaml    # ~35 s, byte-identical manifests
python scripts/data/build_internal_eval.py && python scripts/data/build_preferences.py
python scripts/data/build_benchmark.py --check                                    # frozen 594-case benchmark
python scripts/data/build_mixture.py --config configs/data/mixtures/generic_domain_safety.yaml
python scripts/data/build_preferences_v2.py
pytest                                                                            # 207 CPU tests
pip install -e ".[train]" && pytest -m train                                      # real SFT/DPO/GRPO/DDP on CPU (tiny model)
python scripts/evaluate/run_benchmark.py --policy rule --run-id rule-policy --out reports/benchmark   # CPU, NOT a model
python scripts/train/analyze_rewards.py && python scripts/experiments/analyze.py # reward analysis, tables, figures

# GPU (PACE ICE): every remaining job lives in cluster/experiment_queue.yaml
python cluster/validate_queue.py plan          # dry run against squeue/sacct and run-dir markers
python cluster/validate_queue.py submit --yes  # idempotent; see cluster/README_RUNBOOK.md

# Phase-1 manual submissions (still valid)

# GPU (PACE ICE): one-time venv in $TA_ROOT, then submit jobs; resources come from cluster/pace-ice.env
cluster/slurm/submit.sh cluster/slurm/eval.sbatch -- --model configs/models/qwen3_4b_instruct_2507.yaml \
    --eval configs/evaluation/glaive_test.yaml --run-id baseline-qwen3-4b-2507
cluster/slurm/submit.sh cluster/slurm/train_sft.sbatch -- --config configs/training/sft_lora_qwen3_4b.yaml
cluster/slurm/submit.sh cluster/slurm/eval.sbatch -- --model configs/models/qwen3_4b_instruct_2507.yaml \
    --eval configs/evaluation/glaive_test.yaml --run-id sft-lora-eval --adapter $TA_ROOT/runs/sft/sft-lora-r16-qwen3-4b-p100/adapter
```

## Demo

```bash
# Agent API, GPU-free dev mode (deterministic rule policy, labeled as NOT a model)
uvicorn toolagent.serving.api:app --port 8000
curl -s localhost:8000/agent/run -H 'content-type: application/json' \
     -d '{"query":"Which CI runs are failing in acme/payments-api?"}' | python -m json.tool
# Model-backed mode on a GPU machine
TOOLAGENT_POLICY=hf TOOLAGENT_ADAPTER=/path/to/adapter uvicorn toolagent.serving.api:app --port 8000

# Static demo (recorded model outputs + sandbox execution; no hosted inference)
python scripts/demo/export_demo_data.py && cd frontend && npm ci && npm run dev
```

## Checkpoints

Adapters are stored on cluster scratch (`$TA_ROOT/runs/sft/<run>/adapter`) and are not committed to git.
They have not been published to the Hugging Face Hub, because no HF credentials are configured here.
Every run's `summary.json` (in `reports/sft/`) records the base revision, data subset and hyperparameters
needed to regenerate it.

## Research roadmap

| # | Experiment | Measured | Engineering |
|---|---|---|---|
| 1 | Base vs SFT vs SFT+DPO vs SFT+GRPO | base ✔ · generic SFT ✔ · DPO/GRPO pending | DPO and GRPO verified on CPU (reference == SFT, rewards through TRL) |
| 2 | LoRA vs QLoRA | throughput/memory ✔ (matched steps) · full-epoch quality pending | resume + eval queued (7790577–80) |
| 3 | LoRA rank 8/16/32 | r16 ✔ | configs + queue |
| 4 | Data scaling 10/25/50/100% | 50% ✔ | configs + queue |
| 5 | 1 vs 2 GPUs (DDP) | pending | gloo check: identical weights to gradient accumulation |
| 6 | HF vs vLLM, fp8, multi-LoRA | batch-1 HF latency ✔ | launcher, gateway, load tester (mock-tested) |
| 7 | GRPO reward ablation | offline reward analysis ✔ (CPU) | 4 presets, 24 hacking tests |
| 8 | Generic vs domain vs domain+safety SFT | pending | 4 audited mixtures |

Plan and controls: [`docs/methodology/EXPERIMENT_PLAN.md`](docs/methodology/EXPERIMENT_PLAN.md) ·
registry: [`configs/experiments/registry.yaml`](configs/experiments/registry.yaml).

## Known limitations

- Glaive v2 is synthetic, and the base model is already near ceiling on it. Gains there mostly reflect conventions.
- The application suite is small (60 cases), so differences of a few cases are not statistically meaningful.
- Tools run against deterministic fixtures. The live GitHub backend is read-only and optional.
- No official BFCL numbers are reported; the custom evaluator is not BFCL.
- DDP and vLLM have not run on GPUs yet. DDP is verified on CPU only; vLLM is tested only against a mock backend.
- The application benchmark is synthetic (one fictional organization). Its review was AI-assisted; an independent human
  review is recommended before publishing results.

## Repository layout

`src/toolagent/{common,data,models,training,alignment,evaluation,benchmark,tools,agents,serving,cluster,reporting,profiling}` ·
`configs/{models,datasets,data,training,evaluation,experiments,serving}` · `scripts/{data,train,evaluate,benchmark,experiments,demo}` ·
`cluster/{slurm,experiment_queue.yaml,validate_queue.py}` · `data/benchmark` · `tests/{unit,integration,gpu}` · `frontend/` ·
`reports/` · `docs/`

License: Apache-2.0 (code). Dataset and model licenses as listed above.
