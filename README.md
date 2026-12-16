# ToolAgent

**Fine-tuned LLMs for reliable AI agents and software automation.**

ToolAgent is an end-to-end post-training and agent system for *tool calling*: selecting the right API,
producing schema-valid arguments, abstaining when no tool fits, and recovering from errors. It is applied
to software-engineering automation: triaging failing CI runs, debugging deployments and answering
questions over engineering data. Everything runs in a sandbox, so the agent executes real (read-only) tool
calls rather than imitating them.

> **Status: Phase 1 (≈40% milestone).** Data pipeline, baseline evaluation, LoRA/QLoRA SFT on GPUs,
> agent API and demo foundation are built and measured. DPO/GRPO, ablations, multi-GPU and vLLM serving
> are planned, with their infrastructure in place. Measured results are below; everything marked
> *planned* has **not** been run. Full write-up: [`reports/PHASE1_REPORT.md`](reports/PHASE1_REPORT.md).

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
Base model: Qwen3-4B-Instruct-2507, greedy decoding, NVIDIA A40.

| Metric | Glaive held-out (529) | ToolAgent app suite (60) |
|---|---:|---:|
| Task success (sandbox) | n/a | 83.3% |
| Execution-correct calls | n/a | 77.8% |
| Exact call match | 85.8% | 60.0% |
| Tool selection | 99.4% | 95.6% |
| Call/abstain decision | 99.8% | 100.0% |
| Abstention accuracy | 100.0% | 100.0% |
| Argument value accuracy | 94.1% | 85.6% |
| JSON / schema-valid calls | 100.0% / 100.0% | 100.0% / 97.8% |

SFT results are filled in from `reports/experiments/` once the runs complete.
<!-- RESULTS:END -->

**Finding:** the modern base model already saturates the *format* layer on Glaive (100% valid JSON, 99.8%
correct call/abstain decisions). The remaining errors are argument values and application-specific conventions
(filters, labels, SQL), which is where fine-tuning and preference optimization have room to help.

## Reproduce

```bash
# CPU: environment, data, tests (macOS/Linux, Python 3.11+)
uv venv --python 3.12 && uv pip install -e ".[dev,tokenize]"
python scripts/data/build_dataset.py --config configs/datasets/glaive_v2.yaml    # ~35 s, byte-identical manifests
python scripts/data/build_internal_eval.py && python scripts/data/build_preferences.py
pytest                                                                            # CPU unit + integration tests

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

| # | Experiment | Status |
|---|---|---|
| 1 | Base vs SFT vs SFT+DPO vs SFT+GRPO | Base ✔ · SFT see report · DPO/GRPO planned (pairs + rewards built) |
| 2 | LoRA vs QLoRA | 0.5B smoke ✔ · 4B see report |
| 3 | LoRA rank 8/16/32 | planned |
| 4 | Data scaling 10/25/50/100% | planned (subsets materialized) |
| 5 | 1 vs multi-GPU (DDP) | planned (template in place) |
| 6 | vLLM, quantization, multi-LoRA serving | planned (HF baseline latency measured) |
| 7 | GRPO reward ablation | planned (reward presets + anti-hacking tests in place) |

Plan and controls: [`docs/methodology/EXPERIMENT_PLAN.md`](docs/methodology/EXPERIMENT_PLAN.md) ·
registry: [`configs/experiments/registry.yaml`](configs/experiments/registry.yaml).

## Known limitations

- Glaive v2 is synthetic, and the base model is already near ceiling on it. Gains there mostly reflect conventions.
- The application suite is small (60 cases), so differences of a few cases are not statistically meaningful.
- Tools run against deterministic fixtures. The live GitHub backend is read-only and optional.
- No official BFCL numbers are reported; the custom evaluator is not BFCL.
- DDP and vLLM paths are templates until Experiments 5 and 6 run.

## Repository layout

`src/toolagent/{common,data,models,training,alignment,evaluation,tools,agents,serving,profiling}` ·
`configs/{models,datasets,training,evaluation,experiments}` · `scripts/{data,train,evaluate,demo}` ·
`cluster/slurm` · `tests/{unit,integration,gpu}` · `frontend/` · `reports/` · `docs/`

License: Apache-2.0 (code). Dataset and model licenses as listed above.
