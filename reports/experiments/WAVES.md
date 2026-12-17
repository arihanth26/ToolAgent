# PACE ICE execution plan: waves, limits and costs

*Updated 2026-12-16 20:50 EST. Wave 1 is submitted (approved). Waves 2–4 are proposals: their exact manifests are generated from
Wave-1 dev-split results by the promotion rule below and need approval before submission.*

## 1. Measured allocation and scheduler limits (not assumed)

| Limit | Value | Source |
|---|---|---|
| Account / QOS / partition | `coc` / `coc-ice` / `coc-gpu` (16 h max walltime) | `sacctmgr`, `scontrol show partition` |
| Max submitted jobs per user | **50** | QOS `coc-ice` MaxSubmitPU |
| **GPU run-minutes per user** | **1,920 GPU-min** (sum over running jobs of GPUs × remaining walltime limit) | QOS `coc-ice` MaxTRESRunMinsPU `gres/gpu=1920` |
| Group GPU cap (all coc users) | 56 GPUs | QOS `coc-gpu` GrpTRES |
| bf16-capable GPUs in `coc-gpu` | L40S 32 (48 GB), A100 8, A40 4 | `sinfo`, `scontrol show node` |
| Scratch quota | 300 GB, **273 GB used (91%)** before Wave 1 | `pace-quota` |
| Fair-share | 0.010 (low after Phase-1 usage) | `sshare` |

**Implication.** 45 *concurrent* jobs aren't reachable within policy. The run-minutes cap alone limits concurrency to about
1920 / (mean remaining walltime): about 8–12 jobs with 3–4 h limits. On 2026-12-16 the L40S/A100/A40 nodes were also about 98%
allocated by other users. We therefore:
- submit up to the 50-job limit, so the queue never runs dry;
- calibrate walltimes from measured throughput (×1.25 margin) to maximize concurrency within the cap;
- combine train → evaluate → clean up in one job, avoiding dependency gaps and halving the job count;
- use L40S as the workhorse (A40 has only 4 GPUs), A100 for the hardware-matched Glaive ablations and the longest runs, and A40
  for the Phase-1-comparable evaluations and the latency benchmark.

**Disk.** Each run keeps one checkpoint while training (about 0.5 GB). Checkpoints are deleted after evaluation, keeping the
adapter (about 0.13 GB) and all metrics.

## 2. Measured throughput used for walltimes and costs

| Workload (Qwen3-4B, seq ≤ 3072) | GPU | tokens/s | 10k-example mixture |
|---|---|---:|---:|
| LoRA r16, all linear | L40S | 2,300 | 1.7 h (gds) – 2.4 h (domain-only) |
| LoRA r16, attention only | L40S | 3,360 | 1.2 h |
| LoRA r16, Glaive | A100 | 3,500 | p050 ≈ 0.5 h |
| QLoRA r16 | L40S | ≈1,800 (Phase-1 ratio 0.79) | ≈2.2 h |
| Qwen2.5-0.5B LoRA | L40S | 14,500 | 0.3 h |
| Evaluation (594 benchmark + 589 Phase-1 cases + batch-1 latency) | L40S | – | ≈0.6 h (LoRA), ≈0.9 h (QLoRA, 4-bit) |

## 3. Wave 1 (submitted): broad SFT screen + baselines

39 jobs, 40 GPUs, **108 GPU-h requested** (about 86 GPU-h expected). Each training job is a full pipeline: train, then
benchmark on all five suites, then Glaive and the Phase-1 suite. All factors are varied one at a time from the anchor
(LoRA r16 α32, lr 2e-4, 1 epoch, generic+domain+safety 10k, seq 3072, seed 42).

| Factor | Runs |
|---|---|
| Mixture (LoRA) | generic, domain, generic+domain, **generic+domain+safety**, domain+safety, safety 10%, safety 35% |
| Mixture × method (QLoRA) | generic, generic+domain, generic+domain+safety |
| Rank | LoRA 8 / 32 / 64; QLoRA 32 / 64 |
| Learning rate | LoRA 1e-4 / 4e-4; QLoRA 4e-4 |
| Data size / epochs | 5k, 20k (A100), 2 epochs (A100) |
| Adapter placement | attention-only |
| Model size (RQ5) | Qwen2.5-0.5B: base + SFT |
| Seeds (noise floor) | anchor LoRA seeds 43, 44; anchor QLoRA seed 43 |
| Exp 3/4 on Glaive (A100) | r8 / r32 at p050; p010, p025 |
| Exp 5 | 1 vs 2 GPUs, 200 steps, global batch 32 |
| Baselines (eval only) | base; base + policy system prompt (prompting baseline); Phase-1 p050 / p100 LoRA / p100 QLoRA adapters |
| Exp 6 | HF prefill/decode: base vs unmerged vs merged adapter (A40, matches Phase-1 latency) |

## 4. Promotion rule (successive halving; pre-registered)

**Selection** uses the **dev split only**: strict task success, ties within 1 point broken by fewer unsafe attempts and then
higher correct abstention. The frozen test split is reported and never used to select.

A configuration is promoted only if its dev task success exceeds the best Wave-1 baseline's (base or policy prompt) by more
than **2 × the seed standard deviation** measured from the anchor replicates.

## 5. Proposed Wave 2: promotion + alignment (needs approval)

| Block | Jobs | GPU | Est. GPU-h |
|---|---:|---|---:|
| Top-4 SFT configs × 2 new seeds | 8 | L40S | 22 |
| Top-2 SFT configs at 20k examples | 2 | L40S | 9 |
| Top-1 config × best rank × best LR (combination) | 2 | L40S | 6 |
| DPO β ∈ {0.05, 0.1, 0.3} from the top-2 SFT runs (preferences v2: execution-verified labels) | 6 | L40S | 28 |
| GRPO `execution` and `execution_safety` from top-1 SFT (rewards validated offline: rank accuracy 0.97–0.98) | 2 | A100 | 18 |
| GRPO `format_only` and `semantic` (Exp-7 ablation arms; known-hackable by design, half budget, 150 steps) | 2 | A100 | 9 |
| vLLM serving benchmark, bf16 + fp8 (needs `cluster/setup_vllm_env.sh` once) | 1 | A40 | 3 |
| **Total** | **23** | | **≈95** |

## 6. Proposed Wave 3: finalists (needs approval)

| Block | Jobs | Est. GPU-h |
|---|---:|---:|
| Best DPO and best GRPO × 3 seeds | 6 | 40 |
| QLoRA variants of the best DPO recipe | 2 | 10 |
| 0.5B with the best SFT + DPO recipe (cost/quality, RQ5) | 2 | 3 |
| Model-backed agent workflows (8 workflows) for base / best SFT / best DPO / best GRPO | 4 | 2 |
| Serving benchmark with the finalist adapters (multi-LoRA switching, fp8 quality) | 1 | 3 |
| **Total** | **15** | **≈58** |

## 7. Proposed Wave 4: confirmation (needs approval)

| Block | Jobs | Est. GPU-h |
|---|---:|---:|
| Best GRPO preset with 2× steps (does it keep improving or start hacking?) | 1 | 16 |
| Best overall recipe retrained on 20k data with 3 seeds | 3 | 12 |
| Independent re-evaluation of finalists with a different decoding budget (512 tokens) and on the Glaive set | 4 | 4 |
| **Total** | **8** | **≈32** |

## 8. Totals

| | Jobs | Train/eval runs* | GPU-h (est.) |
|---|---:|---:|---:|
| Wave 1 | 39 | ≈108 | ≈86 |
| Wave 2 | 23 | ≈60 | ≈95 |
| Wave 3 | 15 | ≈35 | ≈58 |
| Wave 4 | 8 | ≈15 | ≈32 |
| **Total** | **85** | **≈218** | **≈270** |

\*A pipeline job produces one training run and two evaluation runs (benchmark and Glaive/Phase-1).

We deliberately did not pad the matrix to 135–180 *jobs*: the remaining candidates differ only trivially (e.g. extra learning
rates without evidence they matter) or are covered by promotion.
