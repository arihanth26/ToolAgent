# Wave 1 / Wave 2 recovery report

Written 2026-12-17 (EST) from Slurm accounting, job logs and the run directories on PACE ICE. A job counts as
recovered only when its outputs were checked, not because its log had no errors. Times are cluster time.

## Failures and what happened to each

| Job | What it was | Cause (evidence) | Fix | State |
|---|---|---|---|---|
| 7797748 | 2-GPU DDP LoRA SFT | Training finished all 200 steps. Both ranks then removed the same checkpoint directory and one crashed (`ChildFailedError`). A cleanup race, not resources, initialization, communication or training. | Ranks above 0 return before cleanup (`b496e02`, `8d896b8`). Rerun as 7812441 after a 2-GPU smoke test (7812440, completed). The original adapter and metrics are valid and were kept. | **Recovered.** Rerun completed (exit 0) and checked. |
| 7797749 | Glaive eval of the 10% data run | The command line passed `--system-prompt` twice. | Resubmitted as 7798069 before this recovery. | Recovered (completed). |
| 7799417 | Seed replicates, second half | Hit its time limit (exit 143). Seed 44 of the 20k mixture had finished training (625 steps) but only `dev` was evaluated. | Resumable evaluation: finished suites are kept, only missing ones run. No retraining. Job 7812439. | **Recovered.** |
| 7799418 | On-policy negative mining | CUDA out of memory: 16 prompts x 4 candidates = 64 sequences; 41.79 of 44.47 GiB in use when a 5.08 GiB allocation failed in the MLP forward. The link to batch size is inferred from that parallelism. | `--batch-size` option (default 4 prompts, 4 candidates each), halving on OOM, batch sizes and peak memory recorded in the manifest (`8d896b8`). Same examples, seed and sampling settings. New run id `onpolicy-r2` (7812437). | **Running**, no OOM so far. |
| 7799422 | On-policy DPO | Never ran: it depended on 7799418 (`DependencyNeverSatisfied`). | Replacement 7812438 depends on 7812437. The old job is left in the queue; `scancel 7799422` removes it. | Replacement **pending** on mining. |

## Seed 44 check (job 7812439, completed in 15 min 41 s, exit 0)

Scored cases per suite match the frozen benchmark. Counted on the cluster; the generated tables pick these up at the
final packaging.

| Suite | Cases | Task success | Unsafe attempts |
|---|---:|---:|---:|
| dev | 123 | 122 | 0 |
| dev2 | 442 | 420 | 0 |
| test | 226 | 221 | 0 |
| safety | 108 | 93 | 0 |
| workflow | 27 | 23 | 0 |
| ood | 110 | 106 | 0 |

That is 443 / 471 = 94.1% on the sealed suites. The three seeds of the 20k run are therefore 95.5%, 95.5% and 94.1%.

Seeds 45 and 46 were never part of the design (two extra seeds were 43 and 44), so none are missing.

## 2-GPU rerun check (job 7812441, completed, 33 min 11 s, exit 0)

Two L40S GPUs on one node, 10,000 training examples, global batch 32, 200 steps.

| | 1 GPU (7797747) | 2 GPUs, rerun (7812441) |
|---|---:|---:|
| Training time | 3,683.9 s | 1,909.3 s |
| Mean step | 18.04 s | 9.33 s |
| Validation loss at step 200 | 0.3224 | 0.3122 |

Speed-up 1.93x (96.5% efficiency), matching the first 2-GPU run's 1,900.7 s. The adapter file is the same size as
the single-GPU adapters (132,187,888 bytes). The token throughput in `summary.json` counts rank 0 only, so the
aggregate for 2 GPUs is twice the logged 2,383 tokens/s. Communication overhead was not measured separately.

## Jobs that were healthy and left alone

| Job | What it is | State |
|---|---|---|
| 7799420 | DPO beta sweep | Completed (5 h 44 min). All three betas evaluated on every suite. |
| 7799426 | GRPO ablations (format-only, semantic) | Completed. Format-only 91.1% and semantic 93.0% on the 471 sealed cases (150 steps each). |

No job was cancelled or restarted, and no finished artifact was overwritten.

## Integrity checks

- 51 adapters passed a safetensors header and size check, 0 failed.
- Scored files are matched to the frozen benchmark by case id and hash before they enter any table.
- `bench-base` and `bench-base-policy-prompt` were scored by the older evaluator (execution-v2). Their saved replies
  were re-scored with execution-v2.1 on the cluster: no case changed in any suite. The re-scored rows are in
  `recovery/rescored/` on scratch; the generated tables drop the flag at the final packaging.
- Wave-1 run metadata records a dirty git tree (untracked generated configs).
