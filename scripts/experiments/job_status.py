"""Write reports/experiments/final/JOB_STATUS.md from the sacct export (jobs.csv), plus later checks.

    python scripts/experiments/job_status.py --asof "2026-12-18 08:06 EST" --update 7821307=COMPLETED,0:0,01:14

``--update JOB=STATE,EXIT,H:M`` records a state seen in a later ``sacct`` check than the export. Every update is listed
in the file so the table never silently differs from the accounting export.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "reports/experiments/final/jobs.csv"))
    ap.add_argument("--out", default=str(ROOT / "reports/experiments/final/JOB_STATUS.md"))
    ap.add_argument("--asof", required=True)
    ap.add_argument(
        "--extra",
        default="",
        help="rows missing from the export (e.g. a pending job): JOB,NAME,STATE,EXIT,H:M;...",
    )
    ap.add_argument(
        "--update", default="", help="comma-free list: JOB=STATE,EXIT,H:M; repeat the flag via ';'"
    )
    a = ap.parse_args()
    with open(a.jobs) as f:
        rows = list(csv.DictReader(f))
    upd = {}
    for item in filter(None, a.update.split(";")):
        j, rest = item.split("=")
        s, e, t = rest.split(",")
        upd[j] = (s, e, t)
    out = []
    for r in rows:
        el = int(r.get("ElapsedRaw") or 0)
        t = f"{el // 3600:02d}:{el % 3600 // 60:02d}"
        s, e = r["State"], r["ExitCode"]
        if r["JobID"] in upd:
            s, e, t = upd[r["JobID"]]
        out.append((r["JobID"], r["JobName"], s, e, t))
    extra = [tuple(x.split(",")) for x in a.extra.split(";") if x]
    out += [e for e in extra if e[0] not in {o[0] for o in out}]
    out.sort(key=lambda o: int(o[0]))
    c = Counter(o[2] for o in out)
    L = [
        "# Job status",
        "",
        f"All ToolAgent Slurm jobs known to accounting, as of {a.asof}. Raw accounting export: [`jobs.csv`](jobs.csv).",
        "State, exit code and elapsed time come from the export, except for these rows updated from a later `sacct` "
        f"check: {', '.join(sorted(upd)) or 'none'}; rows added from `squeue`: {', '.join(e[0] for e in extra) or 'none'}.",
        "",
        "| State | Jobs |",
        "|---|---:|",
        *[f"| {k} | {v} |" for k, v in sorted(c.items())],
        "",
        "FAILED and CANCELLED rows from 2026-12-16 (early setup errors, a maintenance window, a replaced submission) "
        "and 2026-12-17 (the first serving run, 7813892) are kept for the record. The failures are explained in "
        "[`RECOVERY_REPORT.md`](RECOVERY_REPORT.md). 7799422 is still PENDING with `DependencyNeverSatisfied`; it can "
        "never run and is superseded by 7812438.",
        "",
        "| Job | Name | State | Exit | Elapsed (h:m) |",
        "|---|---|---|---|---:|",
        *[f"| {j} | {n} | {s} | {e} | {t} |" for j, n, s, e, t in out],
        "",
    ]
    Path(a.out).write_text("\n".join(L))
    print(dict(c))


if __name__ == "__main__":
    main()
