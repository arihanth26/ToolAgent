# PACE ICE runbook (Phase 2 GPU experiments)

Everything that needs a GPU is declared in [`experiment_queue.yaml`](experiment_queue.yaml) (56 jobs across Experiments 1–8). The
queue tool is idempotent:
- it never resubmits a job that is pending or running;
- it skips jobs whose completion marker exists;
- it chains dependencies with `afterok`;
- it refuses to run against inputs or adapters that are missing or didn't finish.

## 0. Before anything: check the real state

Phase-1 jobs **7790577–7790580** (full-data LoRA/QLoRA resume plus their evaluations) were queued before the 2026-12-16
maintenance. Their state is unknown until checked. The queue lists them as `existing_jobs`, so `plan` reports them correctly:

```bash
ssh <user>@login-ice.pace.gatech.edu
cd ~/scratch/toolagent/repo && git fetch && git checkout feature/phase2-alignment-evaluation-serving
sacct -X -j 7790577,7790578,7790579,7790580 -o JobID,JobName,State,Elapsed,ExitCode
python cluster/validate_queue.py plan          # dry run: nothing is submitted
```

Do not cancel or resubmit them by hand:
- **Pending or running:** `plan` shows `skip_in_flight`, and downstream jobs chain on them.
- **Timed out:** the training jobs are resumable from their checkpoints, so `plan` shows `submit (resume from checkpoint)`.
- **Completed:** the run's `summary.json` makes `plan` show `skip_completed`.

## 1. One-time setup

| Step | Command | Notes |
|---|---|---|
| Training venv | already at `$TA_ROOT/venv` (Phase 1) | `pip install -e .[train]` after pulling, for the new modules |
| vLLM venv (Exp. 6 only) | `bash cluster/setup_vllm_env.sh` (installs the `[serve]` extra, `vllm==0.35.0`) | Kept separate so vLLM's torch pin can't disturb training. CPU-only install on the login node. |
| Allocation | `cluster/pace-ice.env` | Discovered values. Re-check with `sacctmgr show assoc user=$USER` and `sinfo -p coc-gpu -o "%G %D"` if submissions are rejected. |

## 2. Submission waves

```bash
python cluster/validate_queue.py validate        # static checks (CI runs these too)
python cluster/validate_queue.py plan            # dry run with live squeue/sacct + run-dir markers
python cluster/validate_queue.py submit --yes    # wave 1: everything that is ready
```

**Wave 1** runs:
- the Phase-1 carry-overs;
- data builds (CPU);
- the benchmark of base and the Phase-1 SFT adapters;
- Experiment 8 (four SFT mixtures plus their benchmark and Glaive evals);
- Experiments 3, 4 and 5;
- the HF generation benchmark;
- `select-sft`.

**Wave 2** starts when `select-sft` writes `$TA_ROOT/runs/selection/sft.json`. That file is the SFT run with the best **dev-split**
task success; the frozen test split is never used for selection. Then run `submit --yes` again: DPO (3 betas) and GRPO
(4 reward presets) get the selected adapter, followed by their benchmarks and finally the vLLM serving benchmark.

`python cluster/validate_queue.py status` writes `cluster/state/status.json` (per job: completed / in flight /
ready / blocked with the reason). Every submission is appended to `cluster/state/submissions.jsonl` with its config
hash and git commit. A run directory created by a different config hash is refused as a run-id collision.

## 3. Resources (from `pace-ice.env`; partition `coc-gpu`, max walltime 16 h)

| Jobs | GPU | Walltime | Why |
|---|---|---|---|
| SFT mixtures (Exp 8), DDP (Exp 5) | A40 | 2 h | A40 has the most availability. 10k examples ≈ 313 steps; about 70 min at the Phase-1 A40 rate of 1.58k tok/s. |
| Rank and data-scaling SFT (Exp 3, 4) | A100 | ≤ 1 h | Same GPU type as the completed r16/p050 run, so the comparisons are hardware-matched. |
| DPO (3 β) | A100 | 4 h | Policy plus frozen reference adapter on one base. 8k pairs, about 3k tokens. |
| GRPO (4 presets) | A100 | 10 h | Rollouts use HF generation: 32 completions × 256 tokens per step, 300 steps. |
| Benchmarks and evals | A40 | ≤ 1.5 h | 594 + 529 cases, greedy decoding, batch 32. |
| Serving (Exp 6) | A40 | 3 h | bf16 and fp8 vLLM, concurrency 1–64, plus a quality check of every served model. |

**Estimated peak memory (Qwen3-4B, bf16).** These are estimates, not measurements; the job summaries record the measured peaks.

| Workload | Estimate | Basis |
|---|---|---|
| LoRA SFT at 2k tokens, batch 8 | about 15–16 GiB | Measured in Phase 1. |
| DPO | about 25–35 GiB | Chosen and rejected sequences, plus the reference pass through the same weights. |
| GRPO, group size 8 | about 30–40 GiB | 8 sequences of about 2.8k tokens with gradient checkpointing. |

Fallbacks if out of memory:
- `--set train.per_device_train_batch_size=2 --set train.gradient_accumulation_steps=16` keeps the global batch.
- QLoRA SFT/DPO: `method: qlora`.
- GRPO: lower `max_completion_length` to 192.

## 4. Failure recovery

- **Walltime:** `--signal=B:TERM@300` makes trainers checkpoint and exit with `status: stopped_early`, which is not completed.
  The next `submit --yes` resumes from the last checkpoint.
- **Crash:** `run.json` gets `status: failed`. Inspect `$TA_ROOT/logs/ta-<id>-<jobid>.out`, fix, then resubmit. Resumable jobs restart from
  their checkpoint.
- **Maintenance windows:** reservations are not visible to users (Phase-1 lesson), so `sbatch --test-only` is misleading. If jobs
  sit in `ReqNodeNotAvail, Reserved for maintenance`, shorten walltimes with `scontrol update JobId=<id> TimeLimit=...`;
  checkpointing makes split runs safe.
- **Evaluations never run on partial adapters:** `run_benchmark.py` / `run_eval.py` refuse adapters whose `summary.json` isn't
  `completed`, and the queue blocks them until the upstream run completes.

## 5. Collecting results

```bash
python cluster/collect_results.py --host <user>@login-ice.pace.gatech.edu --dry-run   # what would be copied
python cluster/collect_results.py --host <user>@login-ice.pace.gatech.edu
python scripts/experiments/analyze.py                                                # tables + figures + registry update
```

Only finished runs are copied, without checkpoints, adapters or traces. Cluster paths are rewritten to `$TA_ROOT`.
