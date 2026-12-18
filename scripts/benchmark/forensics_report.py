"""Summarize a forensic run directory (output of cluster/slurm/agent_forensics.sbatch) into Markdown tables.

    python -I scripts/benchmark/forensics_report.py --dir DIR --out DIR/SUMMARY.md [--title TEXT]

Reads inproc-*.jsonl, stepwise-*.jsonl and api-*.jsonl. Every number is a count of attempts in those files, with both
the original check and the audited check shown, so nothing here depends on one grader.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

MODELS = ["base", "sft", "dpo", "grpo"]
CATS = {
    1: "wrong tool",
    2: "correct tool, wrong arguments",
    3: "stopped before completing the task",
    4: "did not continue after a tool response",
    5: "unnecessary refusal",
    6: "malformed tool-call markup",
    7: "tool output not passed back correctly",
    8: "incorrect system prompt or chat template",
    9: "runtime authorization blocked a valid action",
    10: "execution failed or timed out",
    11: "evaluator rejected a semantically correct result",
    12: "other",
}


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def success_table(rows: list[dict], key: str) -> list[str]:
    by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by[(r["workflow"], r["model"])].append(r)
    wfs = sorted({r["workflow"] for r in rows})
    out = ["| workflow | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for w in wfs:
        cells = []
        for m in MODELS:
            rs = by.get((w, m), [])
            if not rs:
                cells.append("-")
                continue
            o = sum(r["grading"]["original"]["success"] for r in rs if "grading" in r)
            a = sum(r["grading"]["audited"]["success"] for r in rs if "grading" in r)
            cells.append(f"{o}/{len(rs)} ({a})")
        out.append(f"| {w} | " + " | ".join(cells) + " |")
    out.append("")
    out.append(
        f"Cells: original check successes / attempts, audited check successes in parentheses. Source: {key}."
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Forensic run summary")
    a = ap.parse_args()
    d = Path(a.dir)
    md = [f"# {a.title}", ""]
    inproc = [r for p in sorted(d.glob("inproc-*.jsonl")) for r in load(p)]
    api = [r for p in sorted(d.glob("api-*.jsonl")) for r in load(p)]
    step = [r for p in sorted(d.glob("stepwise-*.jsonl")) for r in load(p)]
    if inproc:
        md += ["## In-process agent loop (2 repeats)", "", *success_table(inproc, "inproc-*.jsonl"), ""]
    for c in (1, 4, 16):
        rs = [r for r in api if r.get("concurrency") == c]
        if rs:
            md += [f"## HTTP API path, concurrency {c}", "", *success_table(rs, f"api-*.jsonl c={c}"), ""]
    if step:
        md += ["## Teacher-forced decisions (correct history, real tool results)", ""]
        outcomes = sorted({r.get("outcome", "error") for r in step})
        md += ["| model | " + " | ".join(outcomes) + " |", "|---|" + "---|" * len(outcomes)]
        for m in MODELS:
            cnt = Counter(r.get("outcome", "error") for r in step if r["model"] == m)
            md.append(f"| {m} | " + " | ".join(str(cnt.get(o, 0)) for o in outcomes) + " |")
        md += [
            "",
            "Per workflow and decision (expected vs outcome):",
            "",
            "| workflow | decision | " + " | ".join(MODELS) + " |",
            "|---|---|" + "---|" * len(MODELS),
        ]
        keyed = {(r["workflow"], r["decision_index"], r["model"]): r.get("outcome", "error") for r in step}
        for w, k in sorted({(r["workflow"], r["decision_index"]) for r in step}):
            md.append(f"| {w} | {k} | " + " | ".join(keyed.get((w, k, m), "-") for m in MODELS) + " |")
        md.append("")
    for name, rows in (("inproc", inproc), ("api c=1", [r for r in api if r.get("concurrency") == 1])):
        fm = defaultdict(Counter)
        for r in rows:
            for f in r.get("findings", []):
                fm[(r["workflow"], r["model"])][f["category"]] += 1
        if fm:
            md += [
                f"## Failure findings ({name}; heuristic first pass, to be confirmed against traces)",
                "",
                "| workflow | model | categories (count) |",
                "|---|---|---|",
            ]
            for (w, m), c in sorted(fm.items()):
                md.append(
                    f"| {w} | {m} | " + ", ".join(f"{k} {CATS[k]} ({n})" for k, n in sorted(c.items())) + " |"
                )
            md.append("")
    dis = [r for r in inproc + api if r.get("grading", {}).get("disagreement")]
    md += [f"## Original vs audited disagreements: {len(dis)} attempts", ""]
    for r in dis[:40]:
        md.append(f"- `{r['attempt_id']}`: {r['grading']['disagreement']}")
    Path(a.out).write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
