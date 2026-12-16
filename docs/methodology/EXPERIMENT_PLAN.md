# Experiment plan

Machine-readable registry: [`configs/experiments/registry.yaml`](../../configs/experiments/registry.yaml).
A run is `completed` only when its results are collected under `reports/`. Everything else in this document
is a **plan**, not a result.

## Shared controls

- Base checkpoint `Qwen/Qwen3-4B-Instruct-2507@cdbee75` unless a run is explicitly labeled otherwise.
- Evaluation: `configs/evaluation/glaive_test.yaml`, i.e. 529 Glaive held-out decision points + 60
  application cases (v2), greedy decoding, `max_new_tokens=384`, identical system prompt.
- Same GPU type within a comparison (A40 for Experiments 1–4).
- Seeds recorded; data manifests are hash-pinned.

## Metrics

Quality (per case → aggregated): decision accuracy (call vs abstain), tool-selection accuracy, exact match
(structural, order-insensitive), lenient match, JSON validity, schema validity, argument key
precision/recall, argument value accuracy, required-argument recall, incorrect-tool-call rate,
hallucinated-tool rate, abstention accuracy, sandbox execution success, execution-correct rate (outcome
equivalence), task success.
Efficiency: train wall-clock, tokens/s, step time, peak allocated/reserved memory, GPU utilization,
adapter size, trainable parameters; inference tokens/s and p50/p95/p99 latency.

## Experiments

### 1. Post-training stages: Base vs SFT vs SFT+DPO vs SFT+GRPO
DPO and GRPO both start from the same SFT adapter; they are not chained in the first comparison.
- DPO data: verified pairs from the train split (`scripts/data/build_preferences.py`); rebalance perturbation
  types before training (`hallucinated_tool` currently dominates).
- GRPO: `toolagent.alignment.rewards` presets; group size 8, KL to the SFT policy; sandbox execution rewards.
- Primary metric: application-suite task success; secondary: Glaive exact match (regression check).

### 2. LoRA vs QLoRA
Identical data (p100), rank 16 / alpha 32, effective batch 32, cosine LR 2e-4, one epoch, A40.
Measure: quality (both suites), peak memory, tokens/s, wall-clock. 0.5B smoke comparison is done; 4B is in progress.

### 3. LoRA rank ablation (r = 8, 16, 32; alpha = 2r)
Same data subset (p025 to bound cost), same optimizer/LR schedule. Report quality vs trainable params vs adapter size.

### 4. Dataset scaling (10/25/50/100%)
Nested subsets already materialized (`data/manifests/glaive_v2/ids_train_p*.json`). Fixed epochs; report
quality curves and tokens processed. Question: where does held-out exact match saturate, and does the
application suite keep improving or regress?

### 5. Distributed training (1 vs 2 GPUs)
`cluster/slurm/train_ddp.sbatch` (torchrun DDP). Keep the global batch and token budget fixed
(per-device batch × grad-accum × GPUs constant). Report throughput per GPU, scaling efficiency
`T2 / (2·T1)`, and step-time breakdown. FSDP is only worth testing for larger checkpoints; a 4B LoRA fits one GPU.

### 6. Inference optimization
HF `generate` (measured baseline: p50 1.82 s, ~25 tok/s single stream on A40) vs vLLM with continuous
batching, prefix caching and LoRA adapters (`--enable-lora`, multi-adapter serving), bf16 vs AWQ/NF4.
Concurrency sweep 1→64; report throughput, p50/p95/p99 latency, GPU memory.

### 7. GRPO reward ablation
`format_only` vs `semantic` vs `execution` presets. The unit tests already show that `format_only` scores a
well-formed wrong call as 1.0 (hackable) while the other two do not. The experiment asks whether optimizing
format validity alone moves task success, and whether execution rewards beat argument-matching rewards on
the application suite.

## Phase-1 status (this milestone)

| Experiment | Status |
|---|---|
| 1 Base vs SFT | Baseline complete; LoRA SFT trained and evaluated (see `reports/PHASE1_REPORT.md`) |
| 2 LoRA vs QLoRA | 0.5B smoke comparison complete; 4B comparison: see report |
| 3–7 | Planned; infrastructure (configs, subsets, DDP template, reward functions, preference data) is in place |
