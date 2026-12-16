# Testing and cluster runbook

## Test tiers

| Tier | Command | Needs | What it proves |
|---|---|---|---|
| Unit (CPU) | `pytest` | `.[dev]` | parsing, dedup/splits, loss masking (fake tokenizer), metrics, tools + SQL guard + sanitizer, rewards/preference pairs, configs/registry |
| Integration (CPU) | `pytest tests/integration` | `.[dev]` | HTTP → policy → validation → sandbox execution → response; recovery from malformed/invalid calls; injection handling; repeated-failure abort |
| Tokenizer | `pytest -m tokenizer` | `.[tokenize]` + network/cache | assistant-only masking against the real pinned Qwen3 chat template |
| GPU | `pytest -m gpu tests/gpu` (on a GPU node) | `.[train]` + CUDA | tiny LoRA SFT trains, checkpoints, resumes, saves; adapter reloads in a fresh process |

CI (`.github/workflows/ci.yml`) runs lint, format, unit and integration tests and checks that the application eval
set rebuilds byte-identically. GPU tests never run on free GitHub runners.

## PACE ICE runbook

Discovered resources (2026-12-16): association `account=coc`, `qos=coc-ice`; GPU partition `coc-gpu` (max 16 h),
CPU partition `coc-cpu`; GPUs A40 ×4, A100 ×8, L40S ×32, V100 ×22 (MI210 present but not supported by this stack).
These values live in `cluster/pace-ice.env`; job templates carry no account or partition names.

```bash
# one-time environment (login node; no GPU work)
python3.11 -m venv $TA_ROOT/venv && $TA_ROOT/venv/bin/pip install -e ".[train,dev]"
# jobs (all bounded; logs in $TA_ROOT/logs)
cluster/slurm/submit.sh cluster/slurm/data.sbatch --cpu
cluster/slurm/submit.sh cluster/slurm/eval.sbatch -- --model ... --eval ... --run-id ...
cluster/slurm/submit.sh cluster/slurm/train_sft.sbatch --time 04:00:00 -- --config configs/training/sft_lora_qwen3_4b.yaml
cluster/slurm/submit.sh cluster/slurm/train_ddp.sbatch --gpus 2 -- --config ...        # Experiment 5
NSYS=1 cluster/slurm/submit.sh cluster/slurm/profile.sbatch -- --config configs/training/sft_lora_smoke.yaml
python scripts/evaluate/collect_results.py --remote <user>@login-ice.pace.gatech.edu --item eval/<run>:reports/...
```

Operational notes learned the hard way:

- **Maintenance reservations are invisible to users** (`scontrol show res` is empty) but block jobs whose walltime
  overlaps them ("ReqNodeNotAvail, Reserved for maintenance"). `sbatch --test-only` ignores backfill and is
  misleading. Reduce `TimeLimit` with `scontrol update` until the job starts; training resumes from checkpoints.
- **Resume**: resubmitting the same config resumes from `checkpoints/checkpoint-*` automatically. `--signal=B:TERM@300`
  gives the trainer 5 minutes to save before walltime.
- **Do not chain eval on training with `afterok` blindly**: a walltime-interrupted run exits 0 with a partial adapter.
  `run_eval.py` refuses adapters whose `summary.json` status is not `completed` unless `--allow-partial`.
- Tokenization is CPU-bound (~80 ms/example per core on the Xeon 6538Y+); it is multiprocess and cached under
  `$TA_ROOT/cache/tokenized` with an integrity sidecar.
- Scratch quota is 300 GB (85% used at start); adapters are ~130 MB (LoRA r16 fp32 on 4B), checkpoints keep 2 at a time.

## Nsight Systems (optional)

`nsys` is not on the default module path. If it is available (`module spider nsight`), run
`NSYS=1 cluster/slurm/submit.sh cluster/slurm/profile.sbatch -- --config <cfg>`. This captures CUDA, NVTX and
OS-runtime traces for 20 steps to `$TA_ROOT/logs/nsys-<job>.nsys-rep`; open it in Nsight Systems on a workstation.
The PyTorch profiler path (`profile.enabled: true`) works without extra tools and writes `profile/key_averages.txt`.
