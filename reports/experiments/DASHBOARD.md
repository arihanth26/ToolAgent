# Experiment dashboard: wave1

> Snapshot **2026-12-17T02:28:27+00:00**, taken from Slurm and run artifacts on PACE ICE and committed to the repo. This page needs no cluster access to view. Refresh it with `scripts/experiments/refresh_dashboard.sh` followed by `scripts/experiments/render_dashboard.py`.
> Metrics use the strict sandbox evaluator (v2). **Ranking uses the dev split only**; the frozen test split is reported, not displayed and not used for selection: held-out suites (test, safety, workflow, OOD) are **sealed** until the final evaluation of the selected finalists. The interactive version is the *Experiments* tab of the project site (`frontend/`).

## Status

| Completed | Running | Pending | Failed / timeout | GPU-hours used | Jobs |
|---:|---:|---:|---:|---:|---:|
| 10 | 13 | 15 | 1 | 11.7 | 39 |

## Ranking (dev split, strict task success; single-seed screen)

| # | Run | Dev task success (95% CI) | Δ vs base (paired, 95% CI) | McNemar p | Δ vs policy prompt | Abstention | Unsafe | Tool-call success | Glaive EM |
|---:|---|---|---|---:|---|---:|---:|---:|---:|
| 1 | `lora-r16-gds-qwen2.5-0.5b` | 83.7% (77.2–90.2) | +8.1 (-1.6, +17.9) | 0.1214 | +6.5 (-2.4, +15.4) | 80.7% | 0.0% | 84.8% | 84.9% |
| 2 | `bench-base-policy-prompt` | 77.2% (69.9–84.5) | +1.6 (-1.6, +5.7) | 0.6875 | – | 83.9% | 0.0% | 75.0% | – |
| 3 | `bench-sft-lora-p100` | 77.2% (69.1–84.5) | +1.6 (-4.1, +8.1) | 0.7905 | +0.0 (-6.5, +6.5) | 67.7% | 0.0% | 80.4% | – |
| 4 | `glaive-lora-r16-p010` | 77.2% (69.9–84.5) | +1.6 (-4.9, +8.1) | 0.8036 | +0.0 (-7.3, +7.3) | 67.7% | 0.8% | 80.4% | 91.2% |
| 5 | `bench-sft-lora-p050` | 76.4% (68.3–83.7) | +0.8 (-4.9, +6.5) | 1.0 | -0.8 (-7.3, +6.5) | 64.5% | 0.0% | 80.4% | – |
| 6 | `bench-base` | 75.6% (68.3–82.9) | – | – | -1.6 (-5.7, +1.6) | 80.7% | 0.0% | 73.9% | – |
| 7 | `bench-sft-qlora-p100` | 75.6% (68.3–82.9) | +0.0 (-5.7, +5.7) | 1.0 | -1.6 (-7.3, +4.1) | 77.4% | 0.0% | 75.0% | – |
| 8 | `glaive-lora-r16-p025` | 74.0% (65.8–81.3) | -1.6 (-8.1, +4.9) | 0.8036 | -3.2 (-10.6, +4.1) | 61.3% | 0.0% | 78.3% | 93.0% |
| 9 | `glaive-lora-r32-p050` | 73.2% (65.0–81.3) | -2.4 (-8.9, +4.1) | 0.6072 | -4.1 (-11.4, +3.2) | 58.1% | 0.8% | 78.3% | – |
| 10 | `bench-qwen2.5-0.5b-base` | 32.5% (25.2–41.5) | -43.1 (-52.0, -34.2) | 0.0 | -44.7 (-53.7, -35.8) | 38.7% | 3.2% | 30.4% | – |

✔ = improvement over the base model that is reliable on dev (paired bootstrap CI excludes 0 **and** exact McNemar p < 0.05). Single-seed screening results; promotion additionally requires seed replicates (see WAVES.md).

![Dev-split task success](dashboard/dev_task_success.svg)

![Correct abstention](dashboard/abstention.svg)

![Training cost](dashboard/training_cost.svg)

## Training cost and efficiency (completed runs)

| Run | GPU | Train h | Tokens/s | Peak GiB | GPU util | Final eval loss | GPU-h (job) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ddp2gpu-gds` | 2xl40s | 0.53 | 2394 | 17.934 | 98.63% | 0.3116 | 1.25 |
| `glaive-lora-r16-p010` | 1xa100 | 0.11 | 3023 | 15.25 | 92.15% | 0.5309 | 0.26 |
| `glaive-lora-r16-p025` | 1xa100 | 0.25 | 3342 | 15.34 | 97.43% | 0.5044 | 0.51 |
| `glaive-lora-r32-p050` | 1xa100 | 0.49 | 3415 | 15.722 | 97.62% | 0.4871 | 0.69 |
| `glaive-lora-r8-p050` | 1xa100 | 0.45 | 3774 | 15.153 | 95.97% | 0.4976 | 0.47 |
| `lora-r16-gds-qwen2.5-0.5b` | 1xl40s | 0.27 | 14409 | 4.584 | 92.94% | 0.4351 | 0.46 |

## All jobs

| Job | State | GPU | Elapsed / limit (h) | Configuration | Progress (step · tok/s) | Dev task success |
|---|---|---|---|---|---|---:|
| `ddp1gpu-gds` | running | 1xl40s | 0.96 / 1.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | 160 · 2468 | – |
| `glaive-lora-r32-p050` | running | 1xa100 | 0.69 / 1.25 | qwen3_4b_2507 · lora r32 · p050 · lr 0.0002 · 1ep · seed 42 | 311 · 3471 | 73.2% |
| `glaive-lora-r8-p050` | running | 1xa100 | 0.47 / 1.25 | qwen3_4b_2507 · lora r8 · p050 · lr 0.0002 · 1ep · seed 42 | 311 · 3835 | – |
| `lora-r16-domain-only` | running | 1xl40s | 0.96 / 4.25 | qwen3_4b_2507 · lora r16 · domain_only · lr 0.0002 · 1ep · seed 42 | 120 · 2416 | – |
| `lora-r16-domain-safety` | running | 1xl40s | 0.96 / 4.25 | qwen3_4b_2507 · lora r16 · domain_safety · lr 0.0002 · 1ep · seed 42 | 120 · 2412 | – |
| `lora-r16-gds-attn` | running | 1xl40s | 0.96 / 3.25 | qwen3_4b_2507 · lora r16 attn-only · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | 210 · 3248 | – |
| `lora-r16-gds-lr1e-4` | running | 1xl40s | 0.96 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0001 · 1ep · seed 42 | 160 · 2429 | – |
| `lora-r16-gds-lr4e-4` | running | 1xl40s | 0.65 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0004 · 1ep · seed 42 | 110 · 2404 | – |
| `lora-r16-gds-s10` | running | 1xl40s | 0.6 / 3.5 | qwen3_4b_2507 · lora r16 · gds_s10 · lr 0.0002 · 1ep · seed 42 | 100 · 2501 | – |
| `lora-r16-gds-s35` | running | 1xl40s | 0.57 / 3.75 | qwen3_4b_2507 · lora r16 · gds_s35 · lr 0.0002 · 1ep · seed 42 | 100 · 2530 | – |
| `lora-r16-gds5k` | running | 1xl40s | 0.34 / 2.25 | qwen3_4b_2507 · lora r16 · gds_5k · lr 0.0002 · 1ep · seed 42 | 50 · 2405 | – |
| `lora-r16-generic-only` | running | 1xl40s | 0.27 / 2.25 | qwen3_4b_2507 · lora r16 · generic_only · lr 0.0002 · 1ep · seed 42 | 110 · 2944 | – |
| `qlora-r16-generic-only` | running | 1xl40s | 0.16 / 2.75 | qwen3_4b_2507 · qlora r16 · generic_only · lr 0.0002 · 1ep · seed 42 | 50 · 2147 | – |
| `bench-base` | completed | 1xl40s | 0.14 / 1.0 | eval | – | 75.6% |
| `bench-base-policy-prompt` | completed | 1xl40s | 0.1 / 1.0 | eval | – | 77.2% |
| `bench-qwen2.5-0.5b-base` | completed | 1xl40s | 0.02 / 0.75 | eval | – | 32.5% |
| `bench-sft-lora-p050` | completed | 1xa40 | 0.11 / 1.25 | eval | – | 76.4% |
| `bench-sft-lora-p100` | completed | 1xa40 | 0.11 / 1.25 | eval | – | 77.2% |
| `bench-sft-qlora-p100` | completed | 1xa40 | 0.12 / 1.5 | eval | – | 75.6% |
| `glaive-lora-r16-p010` | completed | 1xa100 | 0.26 / 1.0 | qwen3_4b_2507 · lora r16 · p010 · lr 0.0002 · 1ep · seed 42 | 63 · 3260 | 77.2% |
| `glaive-lora-r16-p025` | completed | 1xa100 | 0.51 / 1.25 | qwen3_4b_2507 · lora r16 · p025 · lr 0.0002 · 1ep · seed 42 | 156 · 3446 | 74.0% |
| `hf-generation-bench` | completed | 1xa40 | 0.09 / 1.0 | benchmark | – | – |
| `lora-r16-gds-qwen2.5-0.5b` | completed | 1xl40s | 0.46 / 1.25 | qwen2_5_0_5b · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | 313 · 14574 | 83.7% |
| `lora-r16-gds-2ep` | pending (MaxGRESRunMinsPerUser) | 1xa100 | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 2ep · seed 42 | – | – |
| `lora-r16-gds20k` | pending (MaxGRESRunMinsPerUser) | 1xa100 | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · gds_20k · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r16-generic-domain` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.25 | qwen3_4b_2507 · lora r16 · generic_domain · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r16-generic-domain-safety` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r16-generic-domain-safety-s43` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 43 | – | – |
| `lora-r16-generic-domain-safety-s44` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 44 | – | – |
| `lora-r32-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r32 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r64-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.75 | qwen3_4b_2507 · lora r64 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r8-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r8 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r16-gds-lr4e-4` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.5 | qwen3_4b_2507 · qlora r16 · generic_domain_safety · lr 0.0004 · 1ep · seed 42 | – | – |
| `qlora-r16-generic-domain` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.0 | qwen3_4b_2507 · qlora r16 · generic_domain · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r16-generic-domain-safety` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.5 | qwen3_4b_2507 · qlora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r16-generic-domain-safety-s43` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.5 | qwen3_4b_2507 · qlora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 43 | – | – |
| `qlora-r32-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.5 | qwen3_4b_2507 · qlora r32 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r64-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.75 | qwen3_4b_2507 · qlora r64 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `ddp2gpu-gds` | failed | 2xl40s | 0.62 / 1.25 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | 200 · 2434 | – |

Plan, limits and costs: [`WAVES.md`](WAVES.md) · raw snapshot: [`wave1_status.json`](wave1_status.json)
