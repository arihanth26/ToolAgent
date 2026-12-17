"""Regressions for the Wave-2 recovery: mining OOM backoff, seed resume, DDP ranks, suite resume."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys

import pytest

from toolagent.common.io import REPO_ROOT


def load(rel: str):
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class OutOfMemoryError(RuntimeError):
    pass


def test_mining_halves_batch_on_oom_and_covers_every_prompt_once():
    mine = load("scripts/data/mine_onpolicy_negatives.py")
    prompts = [str(i) for i in range(11)]
    sizes: list[int] = []

    def generate(chunk):
        if len(chunk) > 2:
            raise OutOfMemoryError("CUDA out of memory")
        return chunk

    out = list(mine.generate_with_backoff(generate, prompts, 8, sizes.append))
    assert sizes == [4, 2]
    assert [p for _, chunk, _ in out for p in chunk] == prompts
    assert [i for i, _, _ in out] == list(range(0, 11, 2))


def test_mining_reraises_when_one_prompt_does_not_fit():
    mine = load("scripts/data/mine_onpolicy_negatives.py")

    def generate(chunk):
        raise OutOfMemoryError("CUDA out of memory")

    with pytest.raises(OutOfMemoryError):
        list(mine.generate_with_backoff(generate, ["a", "b"], 4))


def test_seed_replicates_do_not_move_on_after_an_interrupted_run():
    job = load("scripts/experiments/wave2_job.py")
    # no Wave-1 replicate of this config: always 43 and 44, whatever directories a stopped job left behind
    assert job.replicate_seeds("w1-lora-r16-gds20k", {"w1-lora-r16-gds20k"}, 2) == [43, 44]
    # Wave 1 already ran 43 and 44 of the anchor
    wave1 = {"w1-anchor", "w1-anchor-s43", "w1-anchor-s44"}
    assert job.replicate_seeds("w1-anchor", wave1, 2) == [45, 46]


def test_non_zero_rank_exits_cleanly_before_reading_summary(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pipeline = load("scripts/experiments/sft_pipeline.py")
    calls: list[list[str]] = []
    monkeypatch.setattr(pipeline, "sh", calls.append)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("TOOLAGENT_RUNS", str(tmp_path))  # no summary.json: rank 0 has not written it yet
    monkeypatch.setattr(sys, "argv", ["x", "--config", "configs/training/wave1/w1-ddp2gpu-gds.yaml"])
    pipeline.main()
    assert [c[0] for c in calls] == ["scripts/train/train_sft.py"]


def test_resume_keeps_finished_suites_byte_for_byte(tmp_path):
    cmd = [
        sys.executable,
        "scripts/evaluate/run_benchmark.py",
        "--policy",
        "rule",
        "--run-id",
        "r",
        "--out",
        str(tmp_path),
        "--limit",
        "12",
        "--n-boot",
        "50",
    ]
    subprocess.run([*cmd, "--suites", "dev"], cwd=REPO_ROOT, check=True)
    before = {p.name: p.read_bytes() for p in (tmp_path / "r" / "dev").iterdir()}
    (tmp_path / "r" / "metadata.json").unlink()  # what a walltime stop leaves behind
    subprocess.run([*cmd, "--suites", "dev", "safety", "--resume"], cwd=REPO_ROOT, check=True)
    assert {p.name: p.read_bytes() for p in (tmp_path / "r" / "dev").iterdir()} == before
    meta = json.loads((tmp_path / "r" / "metadata.json").read_text())
    assert meta["suites_reused_from_interrupted_run"] == ["dev"]
    assert set(meta["suites"]) == {"dev", "safety"}


def test_recovery_queue_is_valid_for_the_allocation():
    subprocess.run(
        [
            sys.executable,
            "cluster/validate_queue.py",
            "validate",
            "--queue",
            "cluster/waves/wave2_recovery.yaml",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
