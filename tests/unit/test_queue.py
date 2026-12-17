"""Experiment queue: validation, idempotent planning, dependency handling (synthetic cluster snapshots)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from toolagent.cluster.queue import ClusterState, Queue, config_hash, plan, read_allocation, validate
from toolagent.common.io import REPO_ROOT

ALLOC = read_allocation(REPO_ROOT / "cluster/pace-ice.env")
TA = "/scratch/ta"


@pytest.fixture(scope="module")
def queue() -> Queue:
    return Queue(**yaml.safe_load((REPO_ROOT / "cluster/experiment_queue.yaml").read_text()))


def by(decisions):
    return {d.job: d for d in decisions}


def test_committed_queue_is_valid(queue):
    assert validate(queue, ALLOC, REPO_ROOT) == []
    assert ALLOC.max_time_s == 16 * 3600 and "mi210" not in ALLOC.gpu_types
    exps = {j.experiment for j in queue.jobs}
    assert {f"exp{i}" for i in range(1, 9)} <= {e.split("_")[0] for e in exps}


def test_existing_phase1_jobs_are_never_resubmitted_while_in_flight(queue):
    st = ClusterState(sacct={7790577: "PENDING", 7790578: "RUNNING", 7790579: "PENDING", 7790580: "PENDING"})
    d = by(plan(queue, ALLOC, st, TA, REPO_ROOT))
    for j in ("sft-lora-p100", "sft-qlora-p100", "eval-lora-p100", "eval-qlora-p100"):
        assert d[j].action == "skip_in_flight", d[j]
    # downstream benchmark chains on the in-flight training job
    assert d["bench-sft-lora-p100"].action == "submit" and d["bench-sft-lora-p100"].dependency == "7790577"


def test_completed_runs_are_skipped_and_failed_resumable_runs_resume(queue):
    files = {f"{TA}/runs/sft/sft-lora-r16-qwen3-4b-p100/summary.json": {"status": "completed"}}
    st = ClusterState(sacct={7790577: "COMPLETED", 7790578: "TIMEOUT"}, files=files)
    d = by(plan(queue, ALLOC, st, TA, REPO_ROOT))
    assert d["sft-lora-p100"].action == "skip_completed"
    assert d["sft-qlora-p100"].action == "submit" and d["sft-qlora-p100"].reason == "resume from checkpoint"
    # stopped_early (SIGTERM) summary does not count as completed
    files2 = {f"{TA}/runs/sft/sft-lora-r16-qwen3-4b-p100/summary.json": {"status": "stopped_early"}}
    d2 = by(plan(queue, ALLOC, ClusterState(sacct={7790577: "COMPLETED"}, files=files2), TA, REPO_ROOT))
    assert d2["sft-lora-p100"].action == "submit"


def test_squeue_job_name_prevents_duplicates(queue):
    st = ClusterState(squeue={"ta-bench-base": [(123, "RUNNING")]})
    assert by(plan(queue, ALLOC, st, TA, REPO_ROOT))["bench-base"].action == "skip_in_flight"


def test_selection_gates_dpo_and_grpo(queue):
    d = by(plan(queue, ALLOC, ClusterState(), TA, REPO_ROOT))
    assert d["dpo-beta0.1"].action == "blocked" and "SELECTED_SFT_RUN" in d["dpo-beta0.1"].reason
    q2 = queue.model_copy(deep=True)
    q2.vars["SELECTED_SFT_RUN"] = "sft-lora-r16-qwen3-4b-mix-generic-domain-safety"
    d2 = by(plan(q2, ALLOC, ClusterState(), TA, REPO_ROOT))
    assert d2["dpo-beta0.1"].action == "submit"
    assert any("mix-generic-domain-safety/adapter" in a for a in d2["dpo-beta0.1"].command)


def test_missing_upstream_blocks_when_nothing_will_produce_it(queue):
    d = by(plan(queue, ALLOC, ClusterState(), TA, REPO_ROOT))
    assert d["bench-sft-generic-p050"].action == "blocked"
    files = {f"{TA}/runs/sft/sft-lora-r16-qwen3-4b-p050-a100/summary.json": {"status": "completed"}}
    assert (
        by(plan(queue, ALLOC, ClusterState(files=files), TA, REPO_ROOT))["bench-sft-generic-p050"].action
        == "submit"
    )


def test_run_id_collision_is_refused(queue):
    st = ClusterState(submissions={"sft-rank8": {"config_hash": "deadbeef"}})
    d = by(plan(queue, ALLOC, st, TA, REPO_ROOT))
    assert d["sft-rank8"].action == "blocked" and "collision" in d["sft-rank8"].reason
    ok = ClusterState(
        submissions={
            "sft-rank8": {
                "config_hash": config_hash(REPO_ROOT / "configs/training/sft_lora_qwen3_4b_p050_r8.yaml")
            }
        }
    )
    assert by(plan(queue, ALLOC, ok, TA, REPO_ROOT))["sft-rank8"].action == "submit"


def test_commands_use_discovered_allocation_and_allowlisted_template(queue):
    d = by(plan(queue, ALLOC, ClusterState(), TA, REPO_ROOT))
    cmd = d["ddp-2gpu"].command
    assert cmd[:2] == ["sbatch", "-J"] and "--gres=gpu:a40:2" in cmd and "ALL,TA_NPROC=2" in cmd
    assert (
        cmd[cmd.index("-A") + 1] == "coc"
        and cmd[cmd.index("-q") + 1] == "coc-ice"
        and cmd[cmd.index("-p") + 1] == "coc-gpu"
    )
    assert "cluster/slurm/run_python.sbatch" in cmd
    assert d["data-preferences-v2"].command[d["data-preferences-v2"].command.index("-p") + 1] == "coc-cpu"


def _mini(jobs):
    return Queue(version=1, jobs=jobs)


def test_validation_catches_bad_resources_cycles_and_scripts(tmp_path: Path):
    base = dict(
        experiment="x",
        kind="eval",
        script="scripts/evaluate/run_benchmark.py",
        run_dir="/r",
        done_when={"file": "m.json"},
    )
    errs = validate(_mini([{**base, "id": "aaa", "gpu": {"type": "h100", "count": 1}}]), ALLOC, REPO_ROOT)
    assert any("h100" in e for e in errs)
    errs = validate(
        _mini([{**base, "id": "aaa", "gpu": {"type": "a40", "count": 1}, "time": "20:00:00"}]),
        ALLOC,
        REPO_ROOT,
    )
    assert any("exceeds" in e for e in errs)
    errs = validate(
        _mini([{**base, "id": "aaa", "depends_on": ["bbb"]}, {**base, "id": "bbb", "depends_on": ["aaa"]}]),
        ALLOC,
        REPO_ROOT,
    )
    assert any("cycle" in e for e in errs)
    with pytest.raises(ValueError):
        _mini([{**base, "id": "aaa", "script": "/bin/rm"}])
    errs = validate(_mini([{**base, "id": "aaa", "kind": "train"}]), ALLOC, REPO_ROOT)
    assert any("need a GPU" in e for e in errs)


def test_wave1_manifest_valid_and_configs_load():
    from toolagent.training.config import load_sft_config

    q = Queue(**yaml.safe_load((REPO_ROOT / "cluster/waves/wave1.yaml").read_text()))
    assert validate(q, ALLOC, REPO_ROOT) == []
    assert len(q.jobs) <= 45 and sum(j.gpu.count for j in q.jobs if j.gpu) <= 45
    names = set()
    for j in q.jobs:
        if j.config:
            c = load_sft_config(REPO_ROOT / j.config)
            assert c.run_name not in names
            names.add(c.run_name)
            if c.data.mixture:
                assert c.data.max_seq_len >= 3072, "domain/safety examples reach ~2.45k tokens"


def test_queue_entry_scripts_parse_their_arguments():
    """Every script a queue job runs must at least build its CLI (catches argparse errors before GPU time)."""
    import subprocess
    import sys

    for script in (
        "scripts/evaluate/run_benchmark.py",
        "scripts/experiments/sft_pipeline.py",
        "scripts/evaluate/run_eval.py",
        "scripts/train/train_sft.py",
        "scripts/train/train_dpo.py",
        "scripts/train/train_grpo.py",
        "scripts/benchmark/hf_generation_benchmark.py",
        "scripts/experiments/wave_status.py",
        "scripts/experiments/batch_eval.py",
        "scripts/experiments/wave2_job.py",
        "scripts/experiments/promote.py",
        "scripts/data/merge_preferences.py",
        "scripts/data/mine_onpolicy_negatives.py",
        "scripts/experiments/sft_pipeline.py",
    ):
        r = subprocess.run(
            [sys.executable, str(REPO_ROOT / script), "--help"], capture_output=True, text=True, cwd=REPO_ROOT
        )
        assert r.returncode == 0, (script, r.stderr[-500:])


def test_wave2_manifest_valid():
    q = Queue(**yaml.safe_load((REPO_ROOT / "cluster/waves/wave2.yaml").read_text()))
    assert validate(q, ALLOC, REPO_ROOT) == []
    assert all(j.done_when for j in q.jobs)
