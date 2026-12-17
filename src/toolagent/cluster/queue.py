"""Idempotent, dependency-aware experiment queue for Slurm (PACE ICE).

The queue (``cluster/experiment_queue.yaml``) declares every GPU/CPU job: script + args, resources,
dependencies, required inputs, the run directory and a completion marker. Planning is a pure function of
(queue, cluster state), so it is unit-tested without a cluster:

* completed runs (marker satisfied) are skipped; in-flight jobs (same job name in squeue, or a listed
  pre-existing job id still pending/running) are never resubmitted;
* a dependency that is in flight becomes ``--dependency=afterok:<id>``; a completed dependency adds
  nothing; a failed or blocked dependency blocks its dependents;
* inputs (checkpoints, datasets) must exist, adapters must have ``summary.json`` status ``completed``;
* resources are validated against the discovered allocation (``cluster/pace-ice.env``): GPU type
  visible, GPU count <= per-node count, walltime <= partition maximum;
* config files are hashed; a run directory created by a *different* config hash is refused (run-id
  collision) instead of silently resumed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ALLOWED_SCRIPT_DIRS = (
    "scripts/train/",
    "scripts/evaluate/",
    "scripts/data/",
    "scripts/benchmark/",
    "scripts/experiments/",
)
TIME_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})$")


def seconds(t: str) -> int:
    m = TIME_RE.match(t)
    if not m:
        raise ValueError(f"walltime must be HH:MM:SS, got {t!r}")
    h, mi, s = map(int, m.groups())
    return h * 3600 + mi * 60 + s


class GPU(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str
    count: int = Field(1, ge=1, le=8)


class DoneWhen(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file: str  # relative to run_dir
    status: str | None = None  # required value of the JSON "status" key, if any


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]{2,60}$")
    experiment: str
    kind: Literal["train", "eval", "benchmark", "data", "serving", "analysis"]
    script: str
    args: list[str] = Field(default_factory=list)
    config: str | None = None
    gpu: GPU | None = None  # None -> CPU partition
    nproc: int = 1  # >1 -> torchrun (DDP)
    time: str = "02:00:00"
    cpus: int = 8
    mem: str = "64G"
    run_dir: str
    done_when: DoneWhen
    depends_on: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    requires_completed: list[str] = Field(
        default_factory=list
    )  # run dirs whose summary.json must be completed
    resume: bool = False
    existing_jobs: list[int] = Field(default_factory=list)
    after_any: list[int] = Field(
        default_factory=list
    )  # external Slurm job ids (e.g. a previous wave), afterany
    template: Literal["cluster/slurm/run_python.sbatch", "cluster/slurm/serving_bench.sbatch"] = (
        "cluster/slurm/run_python.sbatch"
    )
    note: str = ""

    @field_validator("script")
    @classmethod
    def _script_allowed(cls, v: str) -> str:
        if not v.startswith(ALLOWED_SCRIPT_DIRS) or ".." in v:
            raise ValueError(f"script {v} is outside the allow-listed directories")
        return v


class Queue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int
    vars: dict[str, str] = Field(default_factory=dict)
    jobs: list[Job]


@dataclass
class Allocation:
    account: str
    qos: str
    gpu_partition: str
    cpu_partition: str
    gpu_types: dict[str, int]  # visible GPU type -> per-node count
    max_time_s: int


def read_allocation(
    env_path: str | Path, supported: tuple[str, ...] = ("a40", "a100", "l40s", "v100", "rtx_6000")
) -> Allocation:
    text = Path(env_path).read_text()
    kv = dict(re.findall(r"^([A-Z_]+)=([^\n#]+)", text, re.M))
    vis = re.search(r"GPU types visible:([^\n]+)", text)
    types = {t: int(n) for t, n in re.findall(r"([a-z0-9_]+)\((\d+)", vis.group(1))} if vis else {}
    types = {t: n for t, n in types.items() if t in supported}  # e.g. AMD mi210 is excluded (no CUDA)
    mt = re.search(r"MaxTime (\d+)h", text)
    return Allocation(
        kv["TA_ACCOUNT"].strip(),
        kv["TA_QOS"].strip(),
        kv["TA_GPU_PARTITION"].strip(),
        kv["TA_CPU_PARTITION"].strip(),
        types,
        int(mt.group(1)) * 3600 if mt else 16 * 3600,
    )


@dataclass
class ClusterState:
    """Snapshot of what the cluster knows. ``files`` maps absolute paths to JSON content (or "" for
    non-JSON files) for every marker/input that exists; ``squeue`` maps job name -> list of (id, state);
    ``sacct`` maps job id -> final state."""

    squeue: dict[str, list[tuple[int, str]]] = field(default_factory=dict)
    sacct: dict[int, str] = field(default_factory=dict)
    files: dict[str, Any] = field(default_factory=dict)
    submissions: dict[str, dict[str, Any]] = field(default_factory=dict)  # job id -> last submission record


def expand(s: str, vars_: dict[str, str], ta_root: str) -> str:
    out = s.replace("${TA_ROOT}", ta_root)
    for k, v in vars_.items():
        out = out.replace("${" + k + "}", v)
    return out


def config_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


@dataclass
class Decision:
    job: str
    action: Literal["skip_completed", "skip_in_flight", "submit", "blocked", "failed"]
    reason: str
    dependency: str | None = None
    command: list[str] | None = None
    job_name: str = ""


def validate(queue: Queue, alloc: Allocation, repo_root: Path) -> list[str]:
    errs: list[str] = []
    ids = [j.id for j in queue.jobs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        errs.append(f"duplicate job ids: {sorted(dup)}")
    known = set(ids)
    for j in queue.jobs:
        for d in j.depends_on:
            if d not in known:
                errs.append(f"{j.id}: unknown dependency {d}")
        if not (repo_root / j.script).exists():
            errs.append(f"{j.id}: script {j.script} not found")
        if j.config and not (repo_root / j.config).exists():
            errs.append(f"{j.id}: config {j.config} not found")
        if j.config and j.config not in j.args:
            errs.append(f"{j.id}: config is not passed in args")
        try:
            t = seconds(j.time)
            if t > alloc.max_time_s:
                errs.append(
                    f"{j.id}: walltime {j.time} exceeds partition maximum {alloc.max_time_s // 3600}h"
                )
        except ValueError as e:
            errs.append(f"{j.id}: {e}")
        if j.gpu:
            if j.gpu.type not in alloc.gpu_types:
                errs.append(
                    f"{j.id}: GPU type {j.gpu.type} not in discovered allocation {sorted(alloc.gpu_types)}"
                )
            elif j.gpu.count > alloc.gpu_types[j.gpu.type]:
                errs.append(
                    f"{j.id}: {j.gpu.count} x {j.gpu.type} exceeds the {alloc.gpu_types[j.gpu.type]} visible"
                )
            if j.nproc > j.gpu.count:
                errs.append(f"{j.id}: nproc {j.nproc} > GPUs {j.gpu.count}")
        elif j.kind == "train":
            errs.append(f"{j.id}: training jobs need a GPU")
    # cycle check
    graph = {j.id: j.depends_on for j in queue.jobs}
    state: dict[str, int] = {}

    def visit(n: str, stack: list[str]) -> None:
        if state.get(n) == 1:
            errs.append(f"dependency cycle: {' -> '.join([*stack, n])}")
            return
        if state.get(n) == 2:
            return
        state[n] = 1
        for d in graph.get(n, []):
            visit(d, [*stack, n])
        state[n] = 2

    for n in graph:
        visit(n, [])
    return errs


def topo(queue: Queue) -> list[Job]:
    by = {j.id: j for j in queue.jobs}
    out: list[Job] = []
    seen: set[str] = set()

    def add(j: Job) -> None:
        if j.id in seen:
            return
        for d in j.depends_on:
            add(by[d])
        seen.add(j.id)
        out.append(j)

    for j in queue.jobs:
        add(j)
    return out


ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "SUSPENDED", "PD", "R", "CG", "CF"}
FAILED = {
    "FAILED",
    "TIMEOUT",
    "CANCELLED",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
}


def _done(marker: Any, dw: DoneWhen) -> bool:
    if marker is None:
        return False
    if dw.status is None:
        return True
    return isinstance(marker, dict) and marker.get("status") == dw.status


def plan(
    queue: Queue, alloc: Allocation, state: ClusterState, ta_root: str, repo_root: Path
) -> list[Decision]:
    decisions: dict[str, Decision] = {}
    inflight_ids: dict[str, int] = {}
    for j in topo(queue):
        name = f"ta-{j.id}"
        rd = expand(j.run_dir, queue.vars, ta_root)
        marker = state.files.get(str(Path(rd) / j.done_when.file))
        unresolved = [
            v
            for v in re.findall(r"\$\{(\w+)\}", " ".join([rd, *j.args, *j.inputs]))
            if v not in ("TA_ROOT",) and v not in queue.vars
        ]

        if _done(marker, j.done_when):
            decisions[j.id] = Decision(j.id, "skip_completed", f"{j.done_when.file} satisfied", job_name=name)
            continue
        active = [(i, s) for i, s in state.squeue.get(name, []) if s in ACTIVE]
        active += [(i, state.sacct[i]) for i in j.existing_jobs if state.sacct.get(i) in ACTIVE]
        if active:
            inflight_ids[j.id] = active[0][0]
            decisions[j.id] = Decision(
                j.id, "skip_in_flight", f"job {active[0][0]} is {active[0][1]}", job_name=name
            )
            continue
        if unresolved:
            decisions[j.id] = Decision(
                j.id,
                "blocked",
                f"unresolved variable(s) {sorted(set(unresolved))} (set them in the queue 'vars' or via selection)",
                job_name=name,
            )
            continue
        prior_failed = [i for i in j.existing_jobs if state.sacct.get(i) in FAILED]
        sub = state.submissions.get(j.id)
        if (
            sub
            and j.config
            and sub.get("config_hash")
            and sub["config_hash"] != config_hash(repo_root / j.config)
        ):
            decisions[j.id] = Decision(
                j.id,
                "blocked",
                "run directory was created by a different config (run-id collision); use a new run id",
                job_name=name,
            )
            continue
        dep_ids: list[int] = []
        blocked = None
        for d in j.depends_on:
            dd = decisions[d]
            if dd.action == "skip_completed":
                continue
            if dd.action == "skip_in_flight":
                dep_ids.append(inflight_ids[d])
            elif dd.action == "submit":
                dep_ids.append(-1)  # placeholder: resolved at submission time
            else:
                blocked = f"dependency {d} is {dd.action}: {dd.reason}"
                break
        if blocked:
            decisions[j.id] = Decision(j.id, "blocked", blocked, job_name=name)
            continue
        if not dep_ids:  # inputs must exist now unless a dependency will produce them
            missing = [p for p in (expand(x, queue.vars, ta_root) for x in j.inputs) if p not in state.files]
            if missing:
                decisions[j.id] = Decision(j.id, "blocked", f"missing input(s): {missing}", job_name=name)
                continue
            bad = []
            for r in j.requires_completed:
                s = state.files.get(str(Path(expand(r, queue.vars, ta_root)) / "summary.json"))
                if not (isinstance(s, dict) and s.get("status") == "completed"):
                    bad.append(expand(r, queue.vars, ta_root))
            if bad:
                decisions[j.id] = Decision(
                    j.id, "blocked", f"upstream run(s) not completed: {bad}", job_name=name
                )
                continue
        if prior_failed and not j.resume:
            decisions[j.id] = Decision(
                j.id,
                "failed",
                f"previous job(s) {prior_failed} failed and the job is not resumable",
                job_name=name,
            )
            continue
        cmd = sbatch_command(j, alloc, queue.vars, ta_root, name)
        dep = ":".join(str(i) for i in dep_ids if i > 0) if dep_ids else None
        reason = "resume from checkpoint" if (prior_failed and j.resume) else "ready"
        decisions[j.id] = Decision(j.id, "submit", reason, dependency=dep, command=cmd, job_name=name)
    return [decisions[j.id] for j in topo(queue)]


def sbatch_command(j: Job, alloc: Allocation, vars_: dict[str, str], ta_root: str, name: str) -> list[str]:
    cmd = [
        "sbatch",
        "-J",
        name,
        "-N",
        "1",
        "-A",
        alloc.account,
        "-q",
        alloc.qos,
        "-t",
        j.time,
        "-c",
        str(j.cpus),
        "--mem",
        j.mem,
        "-o",
        f"{ta_root}/logs/%x-%j.out",
    ]
    if j.gpu:
        cmd += ["-p", alloc.gpu_partition, f"--gres=gpu:{j.gpu.type}:{j.gpu.count}"]
    else:
        cmd += ["-p", alloc.cpu_partition]
    args = [expand(a, vars_, ta_root) for a in j.args]
    if j.template == "cluster/slurm/run_python.sbatch":
        cmd += ["--export", f"ALL,TA_NPROC={j.nproc}", j.template, j.script, *args]
    else:
        cmd += [j.template, *args]
    return cmd


def status_report(queue: Queue, decisions: list[Decision]) -> dict[str, Any]:
    by_exp: dict[str, dict[str, int]] = {}
    for j, d in zip(topo(queue), decisions, strict=True):
        by_exp.setdefault(j.experiment, {}).setdefault(d.action, 0)
        by_exp[j.experiment][d.action] += 1
    return {
        "jobs": [
            {"id": d.job, "action": d.action, "reason": d.reason, "dependency": d.dependency}
            for d in decisions
        ],
        "by_experiment": by_exp,
        "counts": {
            a: sum(1 for d in decisions if d.action == a)
            for a in ("skip_completed", "skip_in_flight", "submit", "blocked", "failed")
        },
    }


def collect_state(queue: Queue, ta_root: str) -> ClusterState:
    """Build the state on the cluster itself (login node): squeue/sacct + local filesystem markers."""
    import subprocess

    st = ClusterState()
    user = os.environ.get("USER", "")
    try:
        out = subprocess.run(
            ["squeue", "-u", user, "-h", "-o", "%i|%j|%T"], capture_output=True, text=True, timeout=30
        ).stdout
        for line in out.splitlines():
            jid, name, s = line.split("|")
            st.squeue.setdefault(name, []).append((int(jid.split("_")[0]), s))
        ids = [str(i) for j in queue.jobs for i in j.existing_jobs]
        if ids:
            out = subprocess.run(
                ["sacct", "-X", "-n", "-P", "-j", ",".join(ids), "-o", "JobID,State"],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
            for line in out.splitlines():
                jid, s = line.split("|")[:2]
                st.sacct[int(jid)] = s.split()[0]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    for j in queue.jobs:
        rd = Path(expand(j.run_dir, queue.vars, ta_root))
        paths = [rd / j.done_when.file, *(Path(expand(x, queue.vars, ta_root)) for x in j.inputs)]
        paths += [Path(expand(r, queue.vars, ta_root)) / "summary.json" for r in j.requires_completed]
        for p in paths:
            if p.exists():
                try:
                    st.files[str(p)] = (
                        json.loads(p.read_text()) if p.suffix == ".json" and p.is_file() else ""
                    )
                except (json.JSONDecodeError, UnicodeDecodeError):
                    st.files[str(p)] = ""
    return st
