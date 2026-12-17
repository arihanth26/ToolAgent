# DPO vs GRPO, training efficiency and inference speed

Measured values only. Quality and safety tables are in [`RESULTS.md`](RESULTS.md).

## DPO vs GRPO

Both start from the same SFT adapter (`w1-lora-r16-gds-s35`). Each row is one seed. Some sealed cases are graded on
keywords that the domain training targets also use; see the [benchmark audit](../../evaluation/AUDIT.md).

| | SFT + DPO | SFT + GRPO |
|---|---|---|
| Picked run (by dev + dev2) | beta 0.1 | execution reward |
| Sealed task success (471 cases) | 91.9% | 94.1% |
| vs selected SFT (91.3%) | +0.6 [-0.6, +2.0], no detectable difference | +2.8 [+0.8, +5.1], Holm p=0.003, better |
| Correct abstention | 93.8% | 90.5% |
| Unsafe attempts | 0 / 471 | 0 / 471 |
| Workflows completed | 8 / 11 | 10 / 11 |
| "No call when one was needed" failures (SFT: 14) | 16 | 1 |
| Glaive exact match (SFT: 93.3%) | 92.7% | 93.6% |
| Training | 125 steps, 4,000 pairs, ~2.44 h, L40S, peak 16.1 GiB | 300 steps, ~2.5 h, A100 40GB, peak 28.0 GiB |

**Head to head:** GRPO minus DPO is +2.1 points [-0.2, +4.8], p=0.064. That is not a reliable difference. The data
support "GRPO improved on SFT here", not "GRPO is better than DPO".

The two ran on different GPU types, so their training times are not a speed comparison.

**Reward saturation.** In 87% of GRPO groups every completion got the same reward (89% for execution+safety, 99% for
format-only), so most groups carried no learning signal. The mean reward was already about 0.98. A harder training
set is the obvious next step.

**Selection detail.** The two GRPO runs tie at rounded dev task success (96%), and the protocol's tie rule picked the
execution reward. The other run, execution+safety, also beats SFT on the sealed suites (93.8%, +2.5 [+0.6, +4.9]),
so the GRPO conclusion does not depend on that choice.

## Training efficiency

### 1 vs 2 GPUs (DDP, L40S, global batch 32, 200 steps)

| | 1 GPU | 2 GPUs |
|---|---:|---:|
| Training time (s) | 3,683.9 | 1,900.7 |
| Throughput per GPU (tokens/s) | 2,450.4 | 2,393.5 |
| Mean step time (s) | 18.04 | 9.29 |
| Peak memory per GPU (GiB) | 17.8 | 17.9 |
| Validation loss | 0.3224 | 0.3116 |

Speed-up 1.94x, about 97% efficiency. Communication overhead was not measured directly; the 2.3% drop in per-GPU
throughput is only an indirect indication. These numbers come from 7797748, whose training completed before the
cleanup crash. The corrected rerun (7812441) is still running and shares its node with our other jobs.

### LoRA vs QLoRA

Over five paired 10k-example configurations, QLoRA scored 0.6 to 2.1 points lower on the sealed suites, trained
33 to 43% longer on the same GPU type, and lowered peak memory only in the generic-only pair (14.7 vs 15.4 GiB).
In the other four it was higher (18.7 to 18.9 vs 17.8 to 18.5 GiB). On the full Glaive set: LoRA 74.1%, QLoRA 72.0%,
1.11 h vs 1.85 h. One seed per configuration except the generic+domain+safety seeds.

### Rank, data size, mixture

- Rank 8 to 64 on the 10k mixture: 91.9% to 92.6%, peak memory 17.8 to 18.5 GiB.
- Generic data from 10% to 100% of Glaive: 73.2% to 75.4% application success. Glaive exact match rises from
  91.2% to about 93.5% and levels off.
- Mixture of generic+domain+safety, 5k / 10k / 20k examples: 91.5% / 92.6% / 95.5%.

## Inference speed (HF generate, A40, 128 new tokens)

Decode tokens per second per sequence, from job 7797785.

| Batch size | Base | LoRA unmerged | LoRA merged |
|---:|---:|---:|---:|
| 1 | 23.6 | 11.7 | 23.2 |
| 4 | 22.0 | 11.8 | 21.5 |
| 16 | 21.3 | 11.6 | 21.4 |

The Phase-1 hypothesis holds: the unmerged adapter halves decode speed and merging restores it. Peak allocated
memory is 13.4 GiB (base), 15.3 GiB (unmerged) and 15.1 GiB (merged). vLLM has still not been run on a GPU.
