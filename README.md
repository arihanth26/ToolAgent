# ToolAgent

**Fine-tuned LLMs for reliable AI agents and software automation.**

ToolAgent is an end-to-end post-training and agent system for *tool calling*: selecting the right API,
producing schema-valid arguments, abstaining when no tool fits, and recovering from errors. It is applied
to software-engineering automation: triaging failing CI runs, debugging deployments and answering
questions over engineering data. Everything runs in a sandbox, so the agent executes real (read-only) tool
calls rather than imitating them.

> **Status (2026-12-18): main experiments measured.** Engineering readiness is **≈92%** and verified scientific
> completion is **≈92%** of the planned experimental program (two separate measures; see
> [`docs/progress/PROGRESS.md`](docs/progress/PROGRESS.md)).
> - Base, SFT, SFT+DPO and SFT+GRPO are compared on 471 sealed cases under a protocol committed beforehand.
> - On-policy DPO, the semantic-reward GRPO ablation and the vLLM sweep are now measured. On-policy DPO reached 93.0% on the 471 sealed cases, but only 3 on-policy pairs reached training, so it is not evidence that on-policy mining helps.
> - **Open problem:** in an end-to-end agent load test (7 workflows x 5 repeats) the fine-tuned models completed fewer workflows than the base model (base 25/35, GRPO 21/35, SFT 15/35, DPO 15/35), although they score far higher on single decisions. The cause is under investigation and has not been established; see [`reports/reliability/`](reports/reliability/) when it is added.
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

Phase 2 explains and fixes this. Domain and safety training data raises sealed task success from 73.5% to 91.3%, and
execution-reward GRPO adds a further 2.8 points. The pieces:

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
Pydantic 2 · FastAPI · jsonschema · Slurm on Georgia Tech PACE ICE (NVIDIA A40, L40S, A100) · React 19 + Vite + TypeScript ·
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
Qwen3-4B-Instruct-2507, greedy decoding, frozen SHA-pinned case files. Models were selected on dev + dev2 only and
compared on 471 sealed cases (test, safety, workflow, out-of-distribution).

| Model | Task success (95% CI) | vs selected SFT | Unsafe | Correct abstention | Workflows | Glaive EM |
|---|---|---|---:|---:|---:|---:|
| Base | 73.5% (68.3 to 78.0) | worse | 0 | 75.8% | 6/11 | 85.8% |
| Generic SFT | 73.7% (68.9 to 78.3) | worse | 0 | 70.8% | 6/11 | 94.2% |
| Domain SFT | 91.7% (88.8 to 94.4) | no detectable difference | 3 | 87.6% | 8/11 | 87.3% |
| **Selected SFT** (domain + safety data) | 91.3% (87.9 to 94.5) | reference | 0 | 90.5% | 7/11 | 93.3% |
| SFT + DPO | 91.9% (88.6 to 95.0) | +0.6, no detectable difference | 0 | 93.8% | 8/11 | 92.7% |
| SFT + GRPO | **94.1%** (91.3 to 96.5) | **+2.8, p=0.003** | 0 | 90.5% | 10/11 | 93.6% |

- GRPO beats the SFT it started from. It is **not** reliably better than DPO head to head (+2.1, -0.2 to +4.8).
- The 20k-example SFT runs score higher still (95.5, 95.5, 94.1%), but development results did not pick them, so
  they are reported and not promoted.
- The base runs were re-scored with the current evaluator: no case changed.
- **Read the comparison with base with care.** 54 of the 471 cases are graded on keywords, and the domain training
  targets are written with those same keywords. Without those cases: base 77.2%, Domain SFT 90.6%, selected SFT
  94.2%, SFT + GRPO 97.4%. See the [benchmark audit](reports/evaluation/AUDIT.md).
- Single seed for DPO and GRPO.

| Efficiency (measured) | Value |
|---|---|
| 1 vs 2 GPUs (DDP, L40S, 200 steps) | 3,684 s vs 1,901 s: 1.94x speed-up (rerun: 1,909 s, 1.93x) |
| LoRA vs QLoRA (five 10k configurations) | QLoRA 0.6 to 2.1 points lower, 33 to 43% slower, lower peak memory in one pair only |
| LoRA rank 8 to 64 | 91.9 to 92.6% sealed task success |
| HF decode, batch 1: base / unmerged LoRA / merged LoRA | 23.6 / 11.7 / 23.2 tok/s |

Full tables: [final results](reports/experiments/final/RESULTS.md) ·
[DPO vs GRPO and efficiency](reports/experiments/final/COMPARISONS.md) ·
[job status](reports/experiments/final/JOB_STATUS.md) ·
[recovery report](reports/experiments/final/RECOVERY_REPORT.md)
<!-- RESULTS:END -->

**Baseline finding:** the modern base model already saturates the *format* layer on Glaive (100% valid JSON, 99.8%
correct call/abstain decisions). The remaining errors are argument values and application-specific conventions
(filters, labels, SQL).

## End-to-end reliability (Phase 3 investigation)

High single-decision scores did not give reliable multi-step workflows: on the vLLM load test, base completed 25 of 35
workflow runs, SFT 15, DPO 15 and GRPO 20 to 21, while the same models score 77 to 98% on the single-decision test suite.
The traced investigation found that the fine-tuned models often answer from the first tool result instead of calling the
next tool (the benchmark has 15 such decisions in 471 cases), that two of the seven workflows are decided by checker rules
the task text does not state, and that a system-prompt instruction to continue changes no workflow outcome. No weights
were changed. Nothing here is independently validated.

[Root cause](reports/reliability/WORKFLOW_ROOT_CAUSE.md) ·
[per-workflow results](reports/reliability/PER_WORKFLOW_RESULTS.md) ·
[before and after](reports/reliability/BEFORE_AFTER.md) ·
[evaluator audit](reports/reliability/EVALUATOR_AUDIT.md) ·
[reproducibility](reports/reliability/REPRODUCIBILITY.md) ·
[paper outline (draft)](reports/research/PAPER_OUTLINE.md)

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

Adapters are stored on cluster scratch (`$TA_ROOT/runs/{sft,dpo,grpo}/<run>/adapter`) and are not committed to git.
They have not been published to the Hugging Face Hub, because no HF credentials are configured here.
Every run's `summary.json` (in `reports/sft/`) records the base revision, data subset and hyperparameters
needed to regenerate it.

## Research roadmap

| # | Experiment | State |
|---|---|---|
| 1 | Base vs SFT vs SFT+DPO vs SFT+GRPO | measured |
| 2 | LoRA vs QLoRA | measured |
| 3 | LoRA rank 8/16/32/64 | measured |
| 4 | Data scaling 10/25/50/100% | measured |
| 5 | 1 vs 2 GPUs (DDP) | measured and rerun after the crash fix |
| 6 | Inference: HF, vLLM, quantization | measured (HF; vLLM bf16 and fp8 on an A40) |
| 7 | GRPO reward ablation | measured (4 presets; ablations ran half as many steps) |
| 8 | Generic vs domain vs domain+safety SFT | measured |

Plan and controls: [`docs/methodology/EXPERIMENT_PLAN.md`](docs/methodology/EXPERIMENT_PLAN.md) ·
registry: [`configs/experiments/registry.yaml`](configs/experiments/registry.yaml).

## Known limitations

- Glaive v2 is synthetic, and the base model is already near ceiling on it. Gains there mostly reflect conventions.
- Development success is near 96% and injection resistance is 100% for every model, so the benchmark is close to
  saturation. Harder cases are needed.
- DPO, GRPO and most ablations have one seed.
- Tools run against deterministic fixtures. The live GitHub backend is read-only and optional.
- No official BFCL numbers are reported; the custom evaluator is not BFCL.
- vLLM single-decision and load-test results exist (job 7821307, [serving results](reports/experiments/final/SERVING_RESULTS.md)), but they are one run on one A40 and the end-to-end results are poor for the fine-tuned models (see the reliability section above).
- The application benchmark is synthetic (one fictional organization). Its review was AI-assisted; an independent human
  review is recommended before publishing results.

## Repository layout

`src/toolagent/{common,data,models,training,alignment,evaluation,benchmark,tools,agents,serving,cluster,reporting,profiling}` ·
`configs/{models,datasets,data,training,evaluation,experiments,serving}` · `scripts/{data,train,evaluate,benchmark,experiments,demo}` ·
`cluster/{slurm,experiment_queue.yaml,validate_queue.py}` · `data/benchmark` · `tests/{unit,integration,gpu}` · `frontend/` ·
`reports/` · `docs/`

License: Apache-2.0 (code). Dataset and model licenses as listed above.
