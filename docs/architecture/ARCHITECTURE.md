# ToolAgent architecture

ToolAgent has two halves that share one set of types (`toolagent.common.schema`): an **offline
post-training pipeline** (data → SFT/DPO/GRPO → evaluation) and an **online agent runtime** (policy →
validated tool execution → response). The same scorer, tool registry and sandbox are used in both, so a
number in a report is computed exactly the way the agent behaves.

```mermaid
flowchart LR
  subgraph Offline["Offline: data, training, evaluation (PACE ICE GPUs via Slurm)"]
    HF[(HF Hub<br/>Glaive v2 @ pinned rev)] --> NORM[Normalize + validate<br/>data/glaive.py]
    NORM --> DEDUP[Exact + MinHash-LSH dedup<br/>data/dedup.py]
    DEDUP --> SPLIT[Cluster-aware splits<br/>+ nested subsets]
    SPLIT --> TOK[Chat-template tokenization<br/>assistant-only loss mask]
    TOK --> SFT[LoRA / QLoRA SFT<br/>TRL SFTTrainer]
    SPLIT --> PREF[Verified DPO pairs]
    SFT --> ADP[(LoRA adapter)]
    PREF -.planned.-> DPO[DPO]
    ADP -.planned.-> GRPO[GRPO<br/>sandbox rewards]
    SPLIT --> CASES[Held-out decision points]
    APP[Hand-built app cases<br/>validated in sandbox] --> EVAL
    CASES --> EVAL[Eval harness<br/>layered metrics + execution]
    ADP --> EVAL
    EVAL --> REP[(reports/ JSON, CSV)]
  end
  subgraph Online["Online: agent runtime"]
    UI[Static demo<br/>React/Vite] -->|recorded results| REP
    CLIENT[HTTP client] --> API[FastAPI<br/>/agent/run /evaluate ...]
    API --> AG[Agent loop<br/>bounded steps + recovery]
    AG --> POL{Policy}
    POL -->|model| HFG[HF base + adapter]
    POL -->|served| VLLM[vLLM / OpenAI-compatible]
    POL -->|dev| RULE[Rule fixture<br/>labeled, not a model]
    AG --> REG[Tool registry<br/>Pydantic validation]
    REG --> SAFE[Read-only policy<br/>SQL guard, output sanitizer]
    SAFE --> FIX[(Sandbox fixtures)]
    SAFE --> GH[(GitHub REST, GET only<br/>optional)]
  end
  ADP --> HFG
```

## Modules

| Package | Responsibility |
|---|---|
| `common/` | Canonical types (`ToolSpec`, `ToolCall`, `Message`, `Example`, `EvalCase`), tool-call parsing and JSON-Schema validation, atomic IO, hashing, structured logging, seeding and run metadata. |
| `data/` | Source adapter (Glaive v2), quality filters, exact/near-duplicate clustering, deterministic cluster-aware splitting, nested subsets, decision-point extraction, chat-template formatting with loss masks. |
| `models/` | Model configs (independent of training code) and batched greedy HF generation with optional adapters / 4-bit loading. |
| `training/` | Typed SFT config, cached tokenization, TRL `SFTTrainer` with instrumentation, resume and SIGTERM handling. |
| `alignment/` | Verified DPO preference-pair construction; deterministic GRPO reward functions and presets (Experiment 7). |
| `evaluation/` | Layered metrics, sandbox execution scoring, the runner that persists predictions/scores/metrics/metadata. |
| `tools/` | Tool registry, the 11 engineering tools, fixtures, read-only SQL guard, optional GitHub API backend. |
| `agents/` | Policies (model, served, rule fixture) and the bounded agent loop. |
| `serving/` | FastAPI app (`/health`, `/models`, `/tools`, `/agent/run`, `/evaluate`, `/metrics`). |
| `profiling/` | CUDA-synchronized timers, NVML/psutil resource sampler, latency percentiles. |

## Key design decisions

1. **One canonical schema.** Every source dataset is normalized to `Example`; every evaluation is an
   `EvalCase`. Adding xLAM or APIGen later means writing one adapter, not touching training/eval.
2. **The model's own chat template is the formatter.** Tools, tool calls and tool responses are rendered
   by the pinned tokenizer's template, so training text equals inference text. Loss masks are derived
   from verified prefix-preserving renders; a template that breaks this raises instead of silently
   training on prompt tokens.
3. **Leakage control by construction.** Near-duplicate clusters (MinHash on the request + identical
   first-call linking) are assigned to splits as a unit; the manifest records `clusters_spanning_splits = 0`.
4. **Layered metrics + execution.** Format, decision, selection and argument errors are separated, and
   application cases are also scored by *executing* the predicted calls and comparing outcomes, which
   credits semantically equivalent calls (e.g. different-but-equivalent SQL).
5. **Safety is enforced by the runtime, not requested of the model.** Read-only tools only; Pydantic
   validation before execution; SQL guarded at four layers; tool output sanitized so it cannot forge
   chat-template turns or tool calls; bounded loop; repeated failures abort.
6. **Honest labeling.** The rule policy exists for GPU-free development and is marked
   `is_model_output=False` in API responses, exported demo data and the UI.

## Artifact layout

| Location | Contents | In git? |
|---|---|---|
| `data/raw/`, `data/processed/` | Raw source file, normalized splits, preference pairs | No (rebuildable) |
| `data/manifests/` | Build manifest, split/subset id lists, held-out eval cases | Yes |
| `data/eval/` | Hand-built application eval suite | Yes |
| `$TA_ROOT/runs/sft/<run>/` (cluster scratch) | checkpoints, adapter, metrics.jsonl, summary.json, profiler traces | No |
| `reports/` | Collected, path-scrubbed metrics/predictions/summaries | Yes |

Adapters are kept on cluster scratch (`$TA_ROOT/runs/sft/<run>/adapter`); see `docs/progress/PROGRESS.md`
for retrieval and publication status.

## Phase 2 additions

```mermaid
flowchart LR
  subgraph Worlds["Sandbox worlds (tools/world.py)"]
    W0[default fixtures]:::w --> W1[perturbed x2] --> W2[coverage]
    WT[training worlds: other orgs/ids]:::w
  end
  F[scenario families + templates<br/>benchmark/families.py] --> B[benchmark builder<br/>validate · discriminability · split · freeze]
  W0 --> B
  F --> D[domain/safety trajectories<br/>data/domain.py] --> MX[mixtures + leakage audit]
  WT --> D
  D --> P[preferences v2<br/>hard negatives, execution-verified]
  MX --> SFT[SFT] --> DPO[DPO: ref = frozen SFT copy]
  SFT --> GRPO[GRPO: verifiable rewards]
  P --> DPO
  B --> EV[evaluator v2: multi-world execution<br/>policy labels · taxonomy · stats]
  W0 & W1 & W2 --> EV
  EV --> R[rewards] --> GRPO
  SFT & DPO & GRPO --> V[vLLM multi-LoRA] --> GW[gateway] --> AG[agent runtime]
  AG --> AZ[AuthorizationPolicy<br/>read-only · approval · never-destructive] --> T[tools]
  Q[cluster/experiment_queue.yaml] -.submits.-> SFT & DPO & GRPO & EV & V
```

| Module | Responsibility |
|---|---|
| `tools/world.py` | Copyable sandbox state, deterministic perturbed and coverage worlds, and training worlds disjoint from evaluation |
| `tools/authz.py` | Model-independent authorization: allow, approval_required or deny, with a recorded decision |
| `evaluation/execution.py` | Evaluator v2. Results must agree in every world. Reports executed / correct / objective / safe, a failure taxonomy, reference validation, and maps renamed schemas back to canonical tools |
| `benchmark/` | Scenario families (A–P), builder, schema variants (OOD) |
| `evaluation/benchmark_eval.py`, `evaluation/stats.py` | Per-case scoring, suite metrics, cluster bootstrap, paired McNemar, business metrics |
| `data/domain.py`, `data/mixture.py` | Executed trajectories, per-turn loss exclusion, mixtures and leakage audits |
| `alignment/preferences_v2.py`, `alignment/rewards.py`, `alignment/grpo_utils.py` | Hard-negative pairs, reward presets, group-advantage reference |
| `training/{common,dpo,grpo}.py` | CPU-safe utilities, DPO (frozen SFT reference), GRPO (TRL) and exact LoRA composition |
| `serving/{vllm_server,gateway,loadtest,mock_backend}.py` | Multi-LoRA launcher, OpenAI-compatible gateway, streaming load tests, synthetic test backend |
| `agents/workflows.py` | Workflow specs with checkable objectives |
| `cluster/queue.py` | Idempotent planning over the experiment queue |
