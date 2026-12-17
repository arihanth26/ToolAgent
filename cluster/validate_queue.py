"""Validate, plan, submit and report the experiment queue (see cluster/experiment_queue.yaml).

    python cluster/validate_queue.py validate                 # static checks; runs anywhere (CI runs it)
    python cluster/validate_queue.py plan                     # dry run: proposed sbatch commands + reasons
    python cluster/validate_queue.py submit --yes             # submit ready jobs in dependency order
    python cluster/validate_queue.py status                   # write cluster/state/status.json
    python cluster/validate_queue.py plan --state snapshot.json   # plan against a saved cluster snapshot

``plan``/``submit``/``status`` read squeue/sacct and run-directory markers on the cluster. Nothing is ever
submitted without ``submit --yes``; ``--only`` restricts submission to selected job ids.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import yaml  # noqa: E402

from toolagent.cluster.queue import (  # noqa: E402
    ClusterState,
    Queue,
    collect_state,
    config_hash,
    plan,
    read_allocation,
    status_report,
    validate,
)

STATE_DIR = REPO / "cluster/state"


def load_queue(path: Path, ta_root: str) -> Queue:
    q = Queue(**yaml.safe_load(path.read_text()))
    sel = Path(ta_root) / "runs/selection/sft.json"
    if sel.exists() and "SELECTED_SFT_RUN" not in q.vars:
        q.vars["SELECTED_SFT_RUN"] = json.loads(sel.read_text())["selected_run"]
    return q


def ta_root() -> str:
    env = (REPO / "cluster/pace-ice.env").read_text()
    default = (
        os.path.expandvars(env.split("TA_ROOT=${TA_ROOT:-", 1)[1].split("}", 1)[0])
        if "TA_ROOT=${TA_ROOT:-" in env
        else "runs"
    )
    return os.environ.get("TA_ROOT", default)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["validate", "plan", "submit", "status"])
    ap.add_argument("--queue", default=str(REPO / "cluster/experiment_queue.yaml"))
    ap.add_argument(
        "--state", default=None, help="JSON snapshot of cluster state (for offline planning/tests)"
    )
    ap.add_argument("--yes", action="store_true", help="required to actually submit")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    root = ta_root()
    alloc = read_allocation(REPO / "cluster/pace-ice.env")
    queue = load_queue(Path(args.queue), root)
    errs = validate(queue, alloc, REPO)
    if errs:
        print("INVALID QUEUE:\n  " + "\n  ".join(errs))
        sys.exit(1)
    if args.command == "validate":
        print(
            f"queue valid: {len(queue.jobs)} jobs, allocation {alloc.account}/{alloc.qos}, GPU types {alloc.gpu_types}"
        )
        return

    if args.state:
        raw = json.loads(Path(args.state).read_text())
        state = ClusterState(
            squeue={k: [tuple(x) for x in v] for k, v in raw.get("squeue", {}).items()},
            sacct={int(k): v for k, v in raw.get("sacct", {}).items()},
            files=raw.get("files", {}),
        )
    else:
        state = collect_state(queue, root)
    subs_path = STATE_DIR / "submissions.jsonl"
    if subs_path.exists():
        for line in subs_path.read_text().splitlines():
            r = json.loads(line)
            state.submissions[r["job"]] = r
    decisions = plan(queue, alloc, state, root, REPO)

    if args.command == "status":
        rep = status_report(queue, decisions) | {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds")
        }
        STATE_DIR.mkdir(exist_ok=True)
        (STATE_DIR / "status.json").write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps(rep["counts"]), "->", STATE_DIR / "status.json")
        return

    submitted: dict[str, int] = {}
    for d in decisions:
        if args.only is not None and d.job not in args.only:
            continue
        line = f"[{d.action:15s}] {d.job:34s} {d.reason}"
        if d.action != "submit":
            print(line)
            continue
        cmd = list(d.command or [])
        deps = [x for x in (d.dependency or "").split(":") if x]
        job = next(j for j in queue.jobs if j.id == d.job)
        deps += [str(submitted[x]) for x in job.depends_on if x in submitted]
        planned = [
            x
            for x in job.depends_on
            if x not in submitted and any(e.job == x and e.action == "submit" for e in decisions)
        ]
        if planned and args.command == "submit" and args.yes:
            print(line + f"  SKIPPED: planned dependency {planned} was not submitted in this invocation")
            continue
        spec = []
        if deps:
            spec.append(f"afterok:{':'.join(deps)}")
        if job.after_any:
            spec.append(f"afterany:{':'.join(map(str, job.after_any))}")
        if spec:
            cmd.insert(1, f"--dependency={','.join(spec)}")
        after = deps + [f"<{x}>" for x in planned]
        print(line + ("" if not after else f" (after {', '.join(after)})"))
        print("    " + " ".join(cmd))
        if args.command == "submit" and args.yes:
            out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True).stdout
            jid = int(out.strip().split()[-1])
            submitted[d.job] = jid
            STATE_DIR.mkdir(exist_ok=True)
            with subs_path.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "job": d.job,
                            "slurm_id": jid,
                            "submitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
                            "config_hash": config_hash(REPO / job.config) if job.config else None,
                            "command": cmd,
                            "git_commit": subprocess.run(
                                ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
                            ).stdout.strip(),
                        }
                    )
                    + "\n"
                )
            print(f"    -> submitted {jid}")
    if args.command == "submit" and not args.yes:
        print("\n(dry run: add --yes to submit)")


if __name__ == "__main__":
    main()
