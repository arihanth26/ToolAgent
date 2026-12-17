"""One queue job = train -> evaluate -> clean up (idempotent and resumable).

    python scripts/experiments/sft_pipeline.py --config configs/training/wave1/<run>.yaml
    python scripts/experiments/sft_pipeline.py --eval-only --run-id bench-base [--adapter DIR] [--model CFG]

Steps (each skipped when its completion marker already exists, so a resubmitted job resumes):
1. SFT (resumes from the last checkpoint after a walltime stop).
2. Application benchmark on all five suites (strict evaluator v2) -> $TOOLAGENT_RUNS/benchmark/bench-<run>.
3. Phase-1 evaluation (Glaive held-out + 60-case suite) -> $TOOLAGENT_RUNS/eval/<run> (general-domain regression).
4. Delete checkpoints/ once 1-3 are complete (scratch quota); the final adapter and all metrics are kept.

QLoRA adapters are evaluated with the base loaded in 4-bit, as trained.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("TOOLAGENT_RUNS", REPO / "runs"))


def sh(args: list[str]) -> None:
    print("[pipeline] $", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, *args], cwd=REPO)
    if r.returncode != 0:
        sys.exit(r.returncode)


def status(p: Path) -> str | None:
    return json.loads(p.read_text()).get("status") if p.exists() else None


def dir_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**30 if p.exists() else 0.0


def retain_checkpoint(run_dir: Path) -> None:
    """Keep the last checkpoint (optimizer state, for continued training) while the project's runs/ stays under
    TA_DISK_BUDGET_GB (default 15); otherwise delete it. The final adapter (= trained weights), config, summary and
    metrics are always kept. Non-finalist checkpoints are pruned after promotion (scripts/experiments/prune_checkpoints.py)."""
    ck = run_dir / "checkpoints"
    if not ck.exists():
        return
    budget = float(os.environ.get("TA_DISK_BUDGET_GB", "15"))
    used = dir_gb(RUNS)
    if used <= budget:
        print(f"[pipeline] kept {ck} (runs/ = {used:.1f} GB <= budget {budget} GB)")
        return
    shutil.rmtree(ck)
    print(
        f"[pipeline] removed {ck}: runs/ = {used:.1f} GB > budget {budget} GB (adapter, config and metrics kept)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--system-prompt", default="default")
    ap.add_argument("--no-eval", action="store_true", help="training only (e.g. DDP throughput runs)")
    ap.add_argument("--suites", nargs="+", default=["test", "safety", "workflow", "ood", "dev"])
    ap.add_argument("--skip-glaive", action="store_true")
    args = ap.parse_args()

    if args.eval_only:
        model = args.model or "configs/models/qwen3_4b_instruct_2507.yaml"
        if not (RUNS / "benchmark" / args.run_id / "metadata.json").exists():
            cmd = [
                "scripts/evaluate/run_benchmark.py",
                "--policy",
                "hf",
                "--model",
                model,
                "--suites",
                *args.suites,
                "--run-id",
                args.run_id,
                "--out",
                str(RUNS / "benchmark"),
                "--system-prompt",
                args.system_prompt,
            ]
            if args.adapter:
                cmd += ["--adapter", args.adapter]
            if args.load_in_4bit:
                cmd.append("--load-in-4bit")
            sh(cmd)
        print(f"[pipeline] eval-only {args.run_id} done")
        return

    from toolagent.training.config import load_sft_config

    cfg = load_sft_config(args.config)
    root = cfg.output_root  # same mapping as scripts/train/train_sft.py
    if "TOOLAGENT_RUNS" in os.environ and root.startswith("runs/"):
        root = root.replace("runs", os.environ["TOOLAGENT_RUNS"], 1)
    run_dir = (REPO / root if not os.path.isabs(root) else Path(root)) / cfg.run_name
    model = cfg.model
    if status(run_dir / "summary.json") != "completed":
        sh(["scripts/train/train_sft.py", "--config", args.config])
    if int(os.environ.get("RANK", "0")) != 0:
        # multi-GPU jobs: only rank 0 writes summary.json, evaluates and cleans up. Return before reading it: a
        # non-zero rank can get here first, and exiting non-zero would make torchrun kill rank 0 mid-save.
        print("[pipeline] non-zero rank: training done, leaving the rest to rank 0")
        return
    if status(run_dir / "summary.json") != "completed":
        print("[pipeline] training stopped before completion (walltime?); resubmit to resume")
        sys.exit(3)
    adapter = run_dir / "adapter"
    q4 = ["--load-in-4bit"] if cfg.method == "qlora" else []
    if not args.no_eval:
        bench = RUNS / "benchmark" / f"bench-{cfg.run_name}"
        if not (bench / "metadata.json").exists():
            sh(
                [
                    "scripts/evaluate/run_benchmark.py",
                    "--policy",
                    "hf",
                    "--model",
                    model,
                    "--suites",
                    *args.suites,
                    "--run-id",
                    f"bench-{cfg.run_name}",
                    "--out",
                    str(RUNS / "benchmark"),
                    "--adapter",
                    str(adapter),
                    "--resume",
                    *q4,
                ]
            )
        if (
            not args.skip_glaive
            and not (RUNS / "eval" / cfg.run_name / "toolagent_internal" / "metrics.json").exists()
        ):
            sh(
                [
                    "scripts/evaluate/run_eval.py",
                    "--model",
                    model,
                    "--eval",
                    "configs/evaluation/glaive_test.yaml",
                    "--run-id",
                    cfg.run_name,
                    "--out",
                    str(RUNS / "eval"),
                    "--adapter",
                    str(adapter),
                    *q4,
                ]
            )
    retain_checkpoint(run_dir)
    print(f"[pipeline] {cfg.run_name} done")


if __name__ == "__main__":
    main()
