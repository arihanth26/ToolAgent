"""Wave-2 job driver: each queue job runs one stage end to end (train -> evaluate everything -> retain/prune).

Stages
  data       build pref_v3, pref_v3_noguard and the gds_targeted mixture on the cluster (CPU)
  promote    apply the pre-registered promotion rule to Wave-1 DEV results (dev + dev2) -> runs/selection/wave2.json
  sft        targeted / replicate SFT: train + full evaluation (dev, dev2, sealed held-out suites, Glaive)
  seeds      2 new seeds of the k-th ranked Wave-1 4B configuration (skips seeds that already exist)
  mine       on-policy negatives from the selected SFT adapter, merged with pref_v3 -> pref_v3_onpolicy
  dpo        DPO from the selected SFT adapter (pairs dir / beta / model given), then full evaluation
  grpo       GRPO from the selected SFT adapter (reward preset / steps), then full evaluation

Every evaluation includes dev2 so promotion of Wave-2 results uses 565 dev cases. Held-out suites are computed
and sealed (never exported by the dashboard). Selection-dependent stages fail fast if the selection is missing.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("TOOLAGENT_RUNS", REPO / "runs"))
SEL = RUNS / "selection" / "wave2.json"
ALL_SUITES = ["dev", "dev2", "test", "safety", "workflow", "ood"]
M4 = "configs/models/qwen3_4b_instruct_2507.yaml"


def sh(args: list[str], env: dict | None = None) -> None:
    print("[wave2] $", " ".join(map(str, args)), flush=True)
    r = subprocess.run([sys.executable, *map(str, args)], cwd=REPO, env={**os.environ, **(env or {})})
    if r.returncode != 0:
        sys.exit(r.returncode)


def status(p: Path) -> str | None:
    return json.loads(p.read_text()).get("status") if p.exists() else None


def selection() -> dict:
    if not SEL.exists():
        sys.exit(f"selection {SEL} missing: the promote stage has not completed")
    return json.loads(SEL.read_text())


def evaluate(run_name: str, adapter: Path, model: str, q4: bool) -> None:
    bench = RUNS / "benchmark" / f"bench-{run_name}"
    extra = ["--load-in-4bit"] if q4 else []
    if not (bench / "metadata.json").exists():
        sh(
            [
                "scripts/evaluate/run_benchmark.py",
                "--policy",
                "hf",
                "--model",
                model,
                "--suites",
                *ALL_SUITES,
                "--run-id",
                f"bench-{run_name}",
                "--out",
                RUNS / "benchmark",
                "--adapter",
                adapter,
                "--resume",
                *extra,
            ]
        )
    if not (RUNS / "eval" / run_name / "toolagent_internal" / "metrics.json").exists():
        sh(
            [
                "scripts/evaluate/run_eval.py",
                "--model",
                model,
                "--eval",
                "configs/evaluation/glaive_test.yaml",
                "--run-id",
                run_name,
                "--out",
                RUNS / "eval",
                "--adapter",
                adapter,
                *extra,
            ]
        )


def retain(run_dir: Path) -> None:
    sys.path.insert(0, str(REPO / "scripts" / "experiments"))
    from sft_pipeline import retain_checkpoint  # type: ignore[import-not-found]

    retain_checkpoint(run_dir)


def stage_sft(config: str) -> None:
    from toolagent.training.config import load_sft_config

    cfg = load_sft_config(config)
    run_dir = RUNS / "sft" / cfg.run_name
    if status(run_dir / "summary.json") != "completed":
        sh(["scripts/train/train_sft.py", "--config", config])
        if status(run_dir / "summary.json") != "completed":
            sys.exit(3)
    evaluate(cfg.run_name, run_dir / "adapter", cfg.model, cfg.method == "qlora")
    retain(run_dir)


def replicate_seeds(base_name: str, wave1_runs: set[str], n: int) -> list[int]:
    """The ``n`` replicate seeds this stage owns: the first ones not already covered by a Wave-1 run.

    Deliberately independent of which run directories exist, so a resubmission after a walltime stop finishes the
    same seeds (training and each evaluation skip what is complete) rather than starting new ones.
    """
    return [s for s in (43, 44, 45, 46, 47) if f"{base_name}-s{s}" not in wave1_runs][:n]


def stage_seeds(rank: int, n: int) -> None:
    sel = selection()
    src = sel["ranked_4b_configs"][rank]
    cfg = yaml.safe_load((REPO / src).read_text())
    base_name = cfg["run_name"].rsplit("-s4", 1)[0]
    wave1 = {p.stem.removeprefix("w1-") for p in (REPO / "configs/training/wave1").glob("*.yaml")}
    wave1_runs = {f"w1-{name}" for name in wave1}
    for s in replicate_seeds(base_name, wave1_runs, n):
        c = dict(cfg)
        c["run_name"] = f"{base_name}-s{s}"
        c["train"] = {**cfg["train"], "seed": s}
        c["description"] = f"Wave-2 seed replicate {s} of {cfg['run_name']}"
        out = REPO / "configs/training/wave2/generated" / f"{c['run_name']}.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(c, sort_keys=False))
        stage_sft(str(out.relative_to(REPO)))


def selected(model_size: str = "4b") -> tuple[str, Path, str, bool]:
    sel = selection()
    key = "selected_4b" if model_size == "4b" else "selected_0.5b"
    run = sel[key]
    cfg = yaml.safe_load((REPO / sel["configs"][run]).read_text())
    return run, RUNS / "sft" / run / "adapter", cfg["model"], cfg["method"] == "qlora"


def stage_dpo(name: str, pairs: str, beta: float, model_size: str, max_pairs: int) -> None:
    run, sft_adapter, model, q4 = selected(model_size)
    run_name = f"w2-dpo-{name}"
    run_dir = RUNS / "dpo" / run_name
    if status(run_dir / "summary.json") != "completed":
        sh(
            [
                "scripts/train/train_dpo.py",
                "--config",
                "configs/training/dpo_qwen3_4b_beta0.1.yaml",
                "--set",
                f"run_name={run_name}",
                "--set",
                f"sft_adapter={sft_adapter}",
                "--set",
                f"model={model}",
                "--set",
                f"method={'qlora' if q4 else 'lora'}",
                "--set",
                f"pairs_dir={pairs}",
                "--set",
                f"train.beta={beta}",
                "--set",
                f"max_train_pairs={max_pairs}",
                "--set",
                f"output_root={RUNS / 'dpo'}",
                "--set",
                f"description=Wave-2 DPO from {run}",
            ]
        )
        if status(run_dir / "summary.json") != "completed":
            sys.exit(3)
    evaluate(run_name, run_dir / "adapter", model, q4)
    retain(run_dir)


def stage_grpo(preset: str, steps: int) -> None:
    run, sft_adapter, model, q4 = selected("4b")
    if q4:
        print(
            "[wave2] selected SFT is QLoRA; GRPO runs on bf16 weights from the same adapter (init=sft_adapter)"
        )
    run_name = f"w2-grpo-{preset.replace('_', '-')}-{steps}"
    run_dir = RUNS / "grpo" / run_name
    if status(run_dir / "summary.json") != "completed":
        sh(
            [
                "scripts/train/train_grpo.py",
                "--config",
                f"configs/training/grpo_qwen3_4b_{preset}.yaml",
                "--set",
                f"run_name={run_name}",
                "--set",
                f"sft_adapter={sft_adapter}",
                "--set",
                f"model={model}",
                "--set",
                f"train.max_steps={steps}",
                "--set",
                f"output_root={RUNS / 'grpo'}",
                "--set",
                f"description=Wave-2 GRPO from {run}",
            ]
        )
        if status(run_dir / "summary.json") != "completed":
            sys.exit(3)
    evaluate(run_name, run_dir / "adapter", model, False)
    retain(run_dir)


def stage_mine(run_name: str, batch_size: int) -> None:
    _run, sft_adapter, model, q4 = selected("4b")
    out = REPO / "data/processed/preferences" / run_name
    if not (out / "manifest.json").exists():
        sh(
            [
                "scripts/data/mine_onpolicy_negatives.py",
                "--model",
                model,
                "--adapter",
                sft_adapter,
                "--out",
                out,
                "--n-prompts",
                "3000",
                "--samples",
                "4",
                "--batch-size",
                str(batch_size),
                *(["--load-in-4bit"] if q4 else []),
            ]
        )
    n_on = sum(1 for _ in (out / "train.jsonl").open())
    take = min(n_on, 4000)
    frac = round(take / 8000, 4)
    sh(
        [
            "scripts/data/merge_preferences.py",
            "--inputs",
            "data/processed/preferences/pref_v3",
            out,
            "--fractions",
            str(1 - frac),
            str(frac),
            "--total",
            "8000",
            "--out",
            "data/processed/preferences/pref_v3_onpolicy",
        ]
    )


def stage_promote() -> None:
    out = RUNS / "selection"
    out.mkdir(parents=True, exist_ok=True)
    sh(
        [
            "scripts/experiments/promote.py",
            "--suite-dirs",
            f"dev={RUNS / 'benchmark'}",
            f"dev2={RUNS / 'benchmark_dev2'}",
            "--glaive-root",
            RUNS / "eval",
            "--wave-queue",
            "cluster/waves/wave1.yaml",
            "--out",
            out / "promotion_wave1.json",
            "--selection-out",
            SEL,
        ]
    )


def stage_data() -> None:
    for cfg in ("configs/data/preferences/pref_v3.yaml", "configs/data/preferences/pref_v3_noguard.yaml"):
        name = yaml.safe_load((REPO / cfg).read_text())["name"]
        if not (REPO / "data/processed/preferences" / name / "manifest.json").exists():
            sh(["scripts/data/build_preferences_v2.py", "--config", cfg])
    if not (REPO / "data/processed/mixtures/gds_targeted/manifest.json").exists():
        sh(["scripts/data/build_mixture.py", "--config", "configs/data/mixtures/gds_targeted.yaml"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "promote", "sft", "seeds", "mine", "dpo", "grpo"])
    ap.add_argument("--config")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--name")
    ap.add_argument("--pairs", default="data/processed/preferences/pref_v3")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--betas", type=float, nargs="*", default=None)
    ap.add_argument("--model-size", default="4b", choices=["4b", "0.5b"])
    ap.add_argument("--max-pairs", type=int, default=4000)
    ap.add_argument("--preset", nargs="+")
    ap.add_argument("--mine-run", default="onpolicy-r2", help="output directory name of the mining run")
    ap.add_argument("--mine-batch-size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--keep-checkpoints", action="store_true", help="never prune checkpoints (recovery runs)")
    a = ap.parse_args()
    if a.keep_checkpoints:
        os.environ["TA_DISK_BUDGET_GB"] = "inf"
    if a.stage == "data":
        stage_data()
    elif a.stage == "promote":
        stage_promote()
    elif a.stage == "sft":
        stage_sft(a.config)
    elif a.stage == "seeds":
        stage_seeds(a.rank, a.n)
        (RUNS / "selection" / f"seeds{a.rank}.done").write_text("ok\n")  # queue completion marker
    elif a.stage == "mine":
        stage_mine(a.mine_run, a.mine_batch_size)
    elif a.stage == "dpo":
        for b in a.betas or [a.beta]:  # several betas = several DPO runs combined in one job (sequential)
            stage_dpo(f"{a.name}-b{b}", a.pairs, b, a.model_size, a.max_pairs)
    else:
        for p in a.preset:  # several presets = several GRPO runs combined in one job (sequential)
            stage_grpo(p, a.steps)
    print(f"[wave2] stage {a.stage} done")


if __name__ == "__main__":
    main()
