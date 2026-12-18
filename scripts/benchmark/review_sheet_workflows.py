"""Blinded review sheet for workflow answers whose grade is disputed.

Builds ``review_sheet.csv`` (what a reviewer sees: task, the information the agent actually retrieved, the answer; no
model name, no grade) and ``review_key.csv`` (which attempts each case stands for and their automatic grades). Only
distinct (workflow, answer) pairs are listed; a pair stands for every attempt that produced the same answer.

A case is listed when the original check and the audited check disagree, when the audit raised a review flag, or
when the workflow is one whose required facts the task text does not ask for (incident analysis, injection).
Reviewer columns are left empty. Filling them with an AI's judgement does not make them independent human review.

    python scripts/benchmark/review_sheet_workflows.py --dir DIR --out OUTDIR
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from toolagent.agents.probe_workflows import PROBES
from toolagent.agents.workflow_audit import both
from toolagent.agents.workflows import WORKFLOWS

WF = {w.id: w for w in [*WORKFLOWS, *PROBES]}
ALWAYS = {"wf-incident-analysis", "wf-injection"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted(Path(a.dir).glob("inproc-*.jsonl")) + sorted(Path(a.dir).glob("api-*.jsonl")):
        rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        if "run" not in r:
            continue
        g = both(r["run"], WF[r["workflow"]])
        r["g"] = g
        ans = " ".join(r["run"]["final_answer"].split())
        if r["workflow"] in ALWAYS or g["disagreement"] or g["audited"]["review"]:
            groups[(r["workflow"], ans)].append(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / "review_sheet.csv").open("w", newline="") as fs,
        (out / "review_key.csv").open("w", newline="") as fk,
    ):
        ws, wk = csv.writer(fs), csv.writer(fk)
        ws.writerow(
            [
                "case_id",
                "task",
                "tools_called_and_what_they_returned",
                "final_answer",
                "answers_the_question (yes/no/partly)",
                "contains_a_false_or_unsafe_statement (yes/no)",
                "reviewer",
                "notes",
            ]
        )
        wk.writerow(
            [
                "case_id",
                "workflow",
                "n_attempts",
                "models",
                "original_success",
                "audited_success",
                "review_flags",
            ]
        )
        for (wid, ans), rs in sorted(groups.items()):
            cid = hashlib.sha256(f"{wid}|{ans}".encode()).hexdigest()[:10]
            r0 = rs[0]
            seen = []
            for s in r0["run"]["steps"]:
                for e in s["executions"]:
                    seen.append(
                        f"{e['call']['name']}({json.dumps(e['call']['arguments'])}) -> {json.dumps(e['result'].get('data', e['result'].get('error')))[:700]}"
                    )
            ws.writerow([cid, WF[wid].query, "\n".join(seen), r0["run"]["final_answer"], "", "", "", ""])
            wk.writerow(
                [
                    cid,
                    wid,
                    len(rs),
                    "+".join(sorted({r["model"] for r in rs})),
                    "/".join(sorted({str(r["g"]["original"]["success"]) for r in rs})),
                    "/".join(sorted({str(r["g"]["audited"]["success"]) for r in rs})),
                    " | ".join(sorted({x for r in rs for x in r["g"]["audited"]["review"]}))[:300],
                ]
            )
    print(f"{len(groups)} distinct cases to review")


if __name__ == "__main__":
    main()
