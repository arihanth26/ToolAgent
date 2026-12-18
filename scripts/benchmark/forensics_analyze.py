"""Re-grade stored forensic traces with the current audited check and summarize behaviour per workflow and model.

The stored runs are never modified: this reads ``inproc-*.jsonl`` / ``api-*.jsonl`` / ``stepwise-*.jsonl`` and writes
new files (``attempts.csv``, ``ANALYSIS.md``) next to them.

    python -I scripts/benchmark/forensics_analyze.py --dir DIR
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from toolagent.agents.probe_workflows import PROBES
from toolagent.agents.workflow_audit import CATEGORIES, both, classify
from toolagent.agents.workflows import WORKFLOWS

MODELS = ["base", "sft", "dpo", "grpo"]
WF = {w.id: w for w in [*WORKFLOWS, *PROBES]}


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def tools_of(run: dict) -> tuple[str, ...]:
    return tuple(e["call"]["name"] for s in run["steps"] for e in s["executions"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    rows = [r for p in sorted(d.glob("inproc-*.jsonl")) + sorted(d.glob("api-*.jsonl")) for r in load(p)]
    rows = [r for r in rows if "run" in r]
    for r in rows:  # re-grade with the current audit; the original check is unchanged
        r.setdefault("variant", "default")
        r["grading"] = both(r["run"], WF[r["workflow"]])
        r["findings"] = classify(r["run"], WF[r["workflow"]])
    with (d / "attempts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "attempt_id",
                "path",
                "concurrency",
                "model",
                "workflow",
                "repeat",
                "original",
                "audited",
                "review",
                "status",
                "tools_called",
                "n_steps",
                "categories",
                "final_answer_head",
            ]
        )
        for r in sorted(rows, key=lambda r: r["attempt_id"]):
            g = r["grading"]
            w.writerow(
                [
                    r["attempt_id"],
                    r["path"],
                    r.get("concurrency", ""),
                    r["model"],
                    r["workflow"],
                    r["repeat"],
                    int(g["original"]["success"]),
                    int(g["audited"]["success"]),
                    "; ".join(g["audited"]["review"]),
                    r["run"]["status"],
                    ">".join(tools_of(r["run"])),
                    len(r["run"]["steps"]),
                    ",".join(str(x["category"]) for x in r["findings"]),
                    " ".join(r["run"]["final_answer"].split())[:160],
                ]
            )
    md = ["# Forensic analysis (re-graded with the current audit)", ""]
    # behaviour per workflow x model, all paths pooled (the paths are checked for agreement below)
    md += [
        "| workflow | model | variant | attempts | original | audited | review | tool sequence (count) | categories |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    by = defaultdict(list)
    for r in rows:
        by[(r["workflow"], r["model"], r["variant"])].append(r)
    for w in sorted({k[0] for k in by}):
        for m, v in [(m, v) for m in MODELS for v in sorted({k[2] for k in by})]:
            rs = by.get((w, m, v), [])
            if not rs:
                continue
            seq = Counter(">".join(tools_of(r["run"])) or "(none)" for r in rs)
            cats = Counter(x["category"] for r in rs for x in r["findings"])
            md.append(
                f"| {w} | {m} | {v} | {len(rs)} | {sum(r['grading']['original']['success'] for r in rs)} | "
                f"{sum(r['grading']['audited']['success'] for r in rs)} | "
                f"{sum(bool(r['grading']['audited']['review']) for r in rs)} | "
                + "; ".join(f"{s} x{n}" for s, n in seq.most_common(3))
                + " | "
                + ", ".join(f"{k} {CATEGORIES[k]} x{n}" for k, n in sorted(cats.items()))
                + " |"
            )
    # determinism / path agreement: same model+workflow must give the same final answer on every path and repeat
    md += ["", "## Agreement across repeats, concurrency levels and the in-process path", ""]
    diff = 0
    for (w, m, _v), rs in sorted(by.items()):
        answers = Counter(" ".join(r["run"]["final_answer"].split()) for r in rs)
        if len(answers) > 1:
            diff += 1
            md.append(
                f"- {w} / {m} / {_v}: {len(answers)} distinct final answers over {len(rs)} attempts "
                f"({', '.join(sorted({str(r.get('concurrency', 'inproc')) for r in rs}))})"
            )
    md.append(f"\nCombinations with more than one distinct final answer: {diff} of {len(by)}.")
    # wire-level checks on the exchanges recorded in-process
    ex = [e for r in rows if r["path"] == "inproc" for e in r.get("exchanges", [])]
    fr = Counter(e["finish_reason"] for e in ex)
    bad = 0
    for e in ex:
        ids = {
            c["id"]
            for m in e["request_messages"]
            if m["role"] == "assistant"
            for c in m.get("tool_calls") or []
        }
        tids = [m.get("tool_call_id") for m in e["request_messages"] if m["role"] == "tool"]
        if any(t not in ids for t in tids):
            bad += 1
    md += [
        "",
        "## Request and response checks (in-process exchanges)",
        "",
        f"- model calls recorded: {len(ex)}; finish reasons: {dict(fr)}",
        f"- requests whose tool message ids do not match a preceding assistant tool call: {bad}",
        f"- generation parameters seen: {sorted({json.dumps(e['params'], sort_keys=True) for e in ex})}",
        f"- tool schema hashes seen: {sorted({e['tools_sha'] + '/' + str(e['n_tools']) for e in ex})}",
    ]
    trunc = [
        r["attempt_id"]
        for r in rows
        if r["path"] == "inproc"
        for e in r["exchanges"]
        if e["finish_reason"] == "length"
    ]
    md.append(f"- attempts with an answer cut off at max_tokens: {trunc}")
    (d / "ANALYSIS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
