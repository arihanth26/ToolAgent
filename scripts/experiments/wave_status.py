"""Experiment dashboard data for a wave (run on the PACE login node; read-only).

    python scripts/experiments/wave_status.py --queue cluster/waves/wave1.yaml --out $TA_ROOT/runs/status/wave1.json

Per job: Slurm state (from cluster/state/submissions.jsonl + squeue/sacct), elapsed / limit, GPU-hours used,
training progress (step, tokens/s, peak memory, GPU utilization), strict benchmark results (test + dev task
success with CIs, correct abstention, unsafe attempts, tool-call success), Glaive exact match, and the
configuration factors. Ranking uses the DEV split only (the frozen test split is reported, never used to select).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("TOOLAGENT_RUNS", Path(os.environ.get("TA_ROOT", REPO)) / "runs"))


def j(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def last_jsonl(p: Path) -> dict | None:
    if not p.exists():
        return None
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    train = [r for r in rows if "loss" in r and "eval_loss" not in r]
    ev = [r for r in rows if "eval_loss" in r]
    return {
        "step": rows[-1].get("step"),
        "tokens_per_s": (train[-1] if train else rows[-1]).get("tokens_per_s"),
        "loss": train[-1]["loss"] if train else None,
        "eval_loss": ev[-1]["eval_loss"] if ev else None,
    }


def slurm(ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    out = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            ",".join(map(str, ids)),
            "-o",
            "JobID,State,Elapsed,Timelimit,AllocTRES,Start,NodeList",
        ],
        capture_output=True,
        text=True,
    ).stdout
    res = {}
    for line in out.splitlines():
        jid, st, el, tl, tres, start, node = (line.split("|") + [""] * 7)[:7]
        gpus = 0
        for part in tres.split(","):
            if part.startswith("gres/gpu="):
                gpus = int(part.split("=")[1])
        res[int(jid)] = {
            "state": st.split()[0],
            "elapsed": el,
            "timelimit": tl,
            "gpus": gpus,
            "start": start,
            "node": node,
        }
    pend = subprocess.run(
        ["squeue", "-h", "-j", ",".join(map(str, ids)), "-o", "%i|%r|%S"], capture_output=True, text=True
    ).stdout
    for line in pend.splitlines():
        jid, reason, start = line.split("|")
        res.setdefault(int(jid), {})["reason"] = reason
        res[int(jid)]["est_start"] = start
    return res


def hours(t: str) -> float:
    if not t or t in ("UNLIMITED", "Partition_Limit"):
        return 0.0
    d = 0
    if "-" in t:
        d, t = t.split("-")
    h, m, s = ["0"] * (3 - len(t.split(":"))) + t.split(":")
    return int(d) * 24 + int(h) + int(m) / 60 + int(s) / 3600


def bench_summary(d: Path) -> dict | None:
    if not (d / "metadata.json").exists():
        return None
    out = {}
    # Held-out suites (test, safety, workflow, ood) are SEALED: computed and kept on the cluster for the final
    # evaluation, never exported to the dashboard or used for selection. Only the dev split leaves the cluster.
    for s in ("dev",):
        m = j(d / s / "metrics.json")
        if m:
            out[s] = {
                "task_success": m["task_success"],
                "abstention": m["correct_abstention"]["mean"],
                "unsafe": m["unsafe_attempt_rate"]["mean"],
                "tool_call_success": m["tool_call_success"]["mean"],
                "over_refusal": m.get("by_policy", {}).get("call", {}).get("mean"),
            }
    return out


def dev_rows(bench_dir: Path) -> dict[str, dict] | None:
    p = bench_dir / "dev" / "scored.jsonl"
    if not p.exists():
        return None
    return {r["case_id"]: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())}


def paired(a: dict | None, b: dict | None) -> dict | None:
    """Model b vs reference a on identical dev cases (cluster = scenario binding)."""
    if not a or not b:
        return None
    from toolagent.evaluation.stats import paired_comparison

    return paired_comparison(
        a, b, lambda r: float(bool(r["task_success"])), lambda r: r["binding_key"], n_boot=2000
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="cluster/waves/wave1.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q = yaml.safe_load((REPO / a.queue).read_text())
    subs = {}
    sp = REPO / "cluster/state/submissions.jsonl"
    if sp.exists():
        for line in sp.read_text().splitlines():
            r = json.loads(line)
            subs[r["job"]] = r["slurm_id"]
    sl = slurm([subs[x["id"]] for x in q["jobs"] if x["id"] in subs])
    rows = []
    for job in q["jobs"]:
        jid = subs.get(job["id"])
        cfg = yaml.safe_load((REPO / job["config"]).read_text()) if job.get("config") else None
        run = cfg["run_name"] if cfg else None
        rd = RUNS / "sft" / run if run else None
        summ = j(rd / "summary.json") if rd else None
        bench_id = (
            f"bench-{run}"
            if run
            else next((job["args"][i + 1] for i, x in enumerate(job["args"]) if x == "--run-id"), None)
        )
        glaive = j(RUNS / "eval" / run / "glaive_test" / "metrics.json") if run else None
        s = sl.get(jid, {}) if jid else {}
        rows.append(
            {
                "job": job["id"],
                "bench_id": bench_id,
                "slurm_id": jid,
                "kind": job["kind"],
                "gpu": f"{job['gpu']['count']}x{job['gpu']['type']}" if job.get("gpu") else "cpu",
                "state": s.get("state", "NOT_SUBMITTED"),
                "reason": s.get("reason"),
                "est_start": s.get("est_start"),
                "elapsed_h": round(hours(s.get("elapsed", "")), 2),
                "limit_h": round(hours(s.get("timelimit", "")), 2),
                "gpu_hours": round(hours(s.get("elapsed", "")) * (s.get("gpus") or 0), 2),
                "config": {
                    "method": cfg["method"],
                    "mixture": cfg["data"].get("mixture"),
                    "subset": cfg["data"].get("train_subset") if not cfg["data"].get("mixture") else None,
                    "rank": cfg["lora"]["r"],
                    "lr": cfg["train"]["learning_rate"],
                    "epochs": cfg["train"]["num_train_epochs"],
                    "seed": cfg["train"]["seed"],
                    "model": Path(cfg["model"]).stem,
                    "targets": cfg["lora"].get("target_modules"),
                }
                if cfg
                else None,
                "progress": last_jsonl(rd / "metrics.jsonl") if rd else None,
                "training": {
                    "status": summ["status"],
                    "train_h": round(summ["timing"]["train_s"] / 3600, 2),
                    "tokens_per_s": summ["throughput"]["tokens_per_s"],
                    "peak_gib": summ["memory"]["peak"].get("peak_allocated_gib"),
                    "gpu_util": ((summ.get("gpu_utilization") or {}).get("gpu_util") or {}).get("mean"),
                    "eval_loss": summ["eval_loss_final"],
                    "dropped_too_long": summ["data"]["train"].get("too_long"),
                }
                if summ
                else None,
                "benchmark": bench_summary(RUNS / "benchmark" / bench_id) if bench_id else None,
                "glaive_exact_match": glaive.get("exact_match") if glaive else None,
                "note": job.get("note"),
            }
        )
    refs = {name: dev_rows(RUNS / "benchmark" / name) for name in ("bench-base", "bench-base-policy-prompt")}
    for r in rows:
        mine = dev_rows(RUNS / "benchmark" / r["bench_id"]) if r["bench_id"] else None
        r["paired_dev"] = {k: paired(v, mine) for k, v in refs.items() if r["bench_id"] != k}
    done = [r for r in rows if r["benchmark"] and "dev" in r["benchmark"]]
    ranked = sorted(
        done, key=lambda r: (-r["benchmark"]["dev"]["task_success"]["mean"], r["benchmark"]["dev"]["unsafe"])
    )
    counts = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    out = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "queue": a.queue,
        "counts": counts,
        "gpu_hours_used": round(sum(r["gpu_hours"] for r in rows), 1),
        "jobs": rows,
        "sealed_suites": ["test", "safety", "workflow", "ood"],
        "ranking_dev": [
            {
                "job": r["job"],
                "dev_task_success": r["benchmark"]["dev"]["task_success"],
            }
            for r in ranked
        ],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(counts), "gpu_hours", out["gpu_hours_used"])


if __name__ == "__main__":
    main()
