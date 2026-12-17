# Experiment dashboard: wave1

> Snapshot **2026-12-17T02:06:20+00:00**, taken from Slurm and run artifacts on PACE ICE and committed to the repo. This page needs no cluster access to view. Refresh it with `scripts/experiments/refresh_dashboard.sh` followed by `scripts/experiments/render_dashboard.py`.
> Metrics use the strict sandbox evaluator (v2). **Ranking uses the dev split only**; the frozen test split is reported, never used for selection. The interactive version is the *Experiments* tab of the project site (`frontend/`).

## Status

| Completed | Running | Pending | Failed / timeout | GPU-hours used | Jobs |
|---:|---:|---:|---:|---:|---:|
| 5 | 14 | 20 | 0 | 6.6 | 39 |

## Best models so far (dev-split strict task success)

| # | Run | Dev task success | Test task success (95% CI) | Abstention (test) | Unsafe (test) | Safety suite | Glaive EM | Beats base on dev? |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 1 | `lora-r16-gds-qwen2.5-0.5b` | 83.7% | 85.8% (81.4–90.3) | 88.7% | 0.0% | 87.0% | 84.9% | **yes** (dev CI above base) |
| 2 | `bench-sft-lora-p100` | 77.2% | 80.5% (75.2–85.4) | 84.5% | 0.0% | 63.0% | – | higher, within noise |
| 3 | `bench-sft-lora-p050` | 76.4% | 77.9% (72.6–83.2) | 80.3% | 0.0% | 63.9% | – | higher, within noise |
| 4 | `bench-base` | 75.6% | 77.0% (71.2–81.9) | 88.7% | 0.0% | 68.5% | – | baseline |
| 5 | `glaive-lora-r16-p025` | 74.0% | 79.7% (74.3–84.5) | 83.1% | 0.0% | 61.1% | – | no |
| 6 | `bench-qwen2.5-0.5b-base` | 32.5% | 35.0% (28.8–41.1) | 50.7% | 2.6% | 50.9% | – | no |

![Test-split task success](dashboard/test_task_success.svg)

![Correct abstention](dashboard/abstention.svg)

![Training cost](dashboard/training_cost.svg)

## Training cost and efficiency (completed runs)

| Run | GPU | Train h | Tokens/s | Peak GiB | GPU util | Final eval loss | GPU-h (job) |
|---|---|---:|---:|---:|---:|---:|---:|
| `glaive-lora-r16-p010` | 1xa100 | 0.11 | 3023 | 15.25 | 92.15% | 0.5309 | 0.0 |
| `glaive-lora-r16-p025` | 1xa100 | 0.25 | 3342 | 15.34 | 97.43% | 0.5044 | 0.41 |
| `lora-r16-gds-qwen2.5-0.5b` | 1xl40s | 0.27 | 14409 | 4.584 | 92.94% | 0.4351 | 0.46 |

## All jobs

| Job | State | GPU | Elapsed / limit (h) | Configuration | Progress (step · tok/s) | Test task success |
|---|---|---|---|---|---|---:|
| `bench-base-policy-prompt` | running | 1xl40s | 0.07 / 1.0 | eval | – | – |
| `bench-sft-qlora-p100` | running | 1xa40 | 0.04 / 1.5 | eval | – | – |
| `ddp1gpu-gds` | running | 1xl40s | 0.59 / 1.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | 100 · 2482 | – |
| `ddp2gpu-gds` | running | 2xl40s | 0.59 / 1.25 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | 180 · 2426 | – |
| `glaive-lora-r16-p025` | running | 1xa100 | 0.41 / 1.25 | qwen3_4b_2507 · lora r16 · p025 · lr 0.0002 · 1ep · seed 42 | 156 · 3446 | 79.7% |
| `glaive-lora-r32-p050` | running | 1xa100 | 0.32 / 1.25 | qwen3_4b_2507 · lora r32 · p050 · lr 0.0002 · 1ep · seed 42 | 170 · 3531 | – |
| `glaive-lora-r8-p050` | running | 1xa100 | 0.1 / 1.25 | qwen3_4b_2507 · lora r8 · p050 · lr 0.0002 · 1ep · seed 42 | 50 · 3955 | – |
| `lora-r16-domain-only` | running | 1xl40s | 0.59 / 4.25 | qwen3_4b_2507 · lora r16 · domain_only · lr 0.0002 · 1ep · seed 42 | 70 · 2424 | – |
| `lora-r16-domain-safety` | running | 1xl40s | 0.59 / 4.25 | qwen3_4b_2507 · lora r16 · domain_safety · lr 0.0002 · 1ep · seed 42 | 60 · 2419 | – |
| `lora-r16-gds-attn` | running | 1xl40s | 0.59 / 3.25 | qwen3_4b_2507 · lora r16 attn-only · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | 120 · 3231 | – |
| `lora-r16-gds-lr1e-4` | running | 1xl40s | 0.59 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0001 · 1ep · seed 42 | 100 · 2490 | – |
| `lora-r16-gds-lr4e-4` | running | 1xl40s | 0.28 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0004 · 1ep · seed 42 | 50 · 2492 | – |
| `lora-r16-gds-s10` | running | 1xl40s | 0.23 / 3.5 | qwen3_4b_2507 · lora r16 · gds_s10 · lr 0.0002 · 1ep · seed 42 | 20 · 2342 | – |
| `lora-r16-gds-s35` | running | 1xl40s | 0.21 / 3.75 | qwen3_4b_2507 · lora r16 · gds_s35 · lr 0.0002 · 1ep · seed 42 | 20 · 2344 | – |
| `bench-base` | completed | 1xl40s | 0.14 / 1.0 | eval | – | 77.0% |
| `bench-qwen2.5-0.5b-base` | completed | 1xl40s | 0.02 / 0.75 | eval | – | 35.0% |
| `bench-sft-lora-p050` | completed | 1xa40 | 0.11 / 1.25 | eval | – | 77.9% |
| `bench-sft-lora-p100` | completed | 1xa40 | 0.11 / 1.25 | eval | – | 80.5% |
| `lora-r16-gds-qwen2.5-0.5b` | completed | 1xl40s | 0.46 / 1.25 | qwen2_5_0_5b · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | 313 · 14574 | 85.8% |
| `glaive-lora-r16-p010` | pending (MaxGRESRunMinsPerUser) | 1xa100 | 0.0 / 1.0 | qwen3_4b_2507 · lora r16 · p010 · lr 0.0002 · 1ep · seed 42 | 63 · 3260 | – |
| `hf-generation-bench` | pending (MaxGRESRunMinsPerUser) | 1xa40 | 0.0 / 1.0 | benchmark | – | – |
| `lora-r16-gds-2ep` | pending (MaxGRESRunMinsPerUser) | 1xa100 | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 2ep · seed 42 | – | – |
| `lora-r16-gds20k` | pending (MaxGRESRunMinsPerUser) | 1xa100 | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · gds_20k · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r16-gds5k` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 2.25 | qwen3_4b_2507 · lora r16 · gds_5k · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r16-generic-domain` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.25 | qwen3_4b_2507 · lora r16 · generic_domain · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r16-generic-domain-safety` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r16-generic-domain-safety-s43` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 43 | – | – |
| `lora-r16-generic-domain-safety-s44` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 44 | – | – |
| `lora-r16-generic-only` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 2.25 | qwen3_4b_2507 · lora r16 · generic_only · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r32-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r32 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r64-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.75 | qwen3_4b_2507 · lora r64 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `lora-r8-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 3.5 | qwen3_4b_2507 · lora r8 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r16-gds-lr4e-4` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.5 | qwen3_4b_2507 · qlora r16 · generic_domain_safety · lr 0.0004 · 1ep · seed 42 | – | – |
| `qlora-r16-generic-domain` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.0 | qwen3_4b_2507 · qlora r16 · generic_domain · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r16-generic-domain-safety` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.5 | qwen3_4b_2507 · qlora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r16-generic-domain-safety-s43` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.5 | qwen3_4b_2507 · qlora r16 · generic_domain_safety · lr 0.0002 · 1ep · seed 43 | – | – |
| `qlora-r16-generic-only` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 2.75 | qwen3_4b_2507 · qlora r16 · generic_only · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r32-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.5 | qwen3_4b_2507 · qlora r32 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |
| `qlora-r64-gds` | pending (MaxGRESRunMinsPerUser) | 1xl40s | 0.0 / 4.75 | qwen3_4b_2507 · qlora r64 · generic_domain_safety · lr 0.0002 · 1ep · seed 42 | – | – |

Plan, limits and costs: [`WAVES.md`](WAVES.md) · raw snapshot: [`wave1_status.json`](wave1_status.json)
