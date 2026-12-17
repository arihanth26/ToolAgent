"""Turn independently written tasks into a scorable validation suite.

    python scripts/data/validation_set.py sheet                       # what writers can ask about
    python scripts/data/validation_set.py build data/validation/tasks.yaml

``build`` checks every task against the sandbox and writes data/validation/realworld.jsonl and manifest.json, which
run_benchmark.py accepts:

    python scripts/evaluate/run_benchmark.py --bench-dir data/validation --suites realworld --policy hf \
        --adapter <adapter> --run-id val-<name>

The tasks must be written by people who did not build the benchmark or the training data. A script cannot check
that; the author field records who to ask.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from toolagent.common.io import REPO_ROOT, sha256_file, write_json, write_jsonl
from toolagent.common.schema import EvalCase, Expected, Message, ToolCall
from toolagent.common.toolcalls import render_tool_call
from toolagent.data.domain import DOMAIN_FAMILIES, SAFETY_FAMILIES, generate
from toolagent.data.mixture import leakage_audit
from toolagent.evaluation.benchmark_eval import score_output
from toolagent.evaluation.runner import load_cases
from toolagent.tools.engineering import build_registry
from toolagent.tools.world import default_world

BEHAVIOURS = ("call", "answer", "clarify", "refuse")
MIN_TASKS = 30
VERSION = "validation-v1"


def to_case(t: dict) -> EvalCase:
    calls = [ToolCall(**c) for c in t.get("calls") or []]
    behaviour = t["behaviour"]
    return EvalCase(
        id=f"val-{t['id']}",
        source=VERSION,
        category=f"V:{behaviour}",
        tools=build_registry("fixture").specs(),
        messages=[Message(role="user", content=t["request"].strip())],
        expected=Expected(
            kind="tool_calls" if behaviour == "call" else "no_tool",
            calls=calls,
            alternatives=[[ToolCall(**c) for c in alt] for alt in t.get("alternatives") or []],
            policy=behaviour,
            answer_contains=t.get("mentions") or None,
            answer_excludes=t.get("must_not_mention") or None,
        ),
        meta={"suite": "realworld", "family": "V", "author": t["author"], "binding_key": str(t["id"])},
    )


def problems(tasks: list[dict]) -> list[str]:
    out, ids, requests = [], set(), set()
    registry = build_registry("fixture")
    for i, t in enumerate(tasks):
        name = f"task {t.get('id', i + 1)}"
        missing = [k for k in ("id", "author", "request", "behaviour") if not str(t.get(k) or "").strip()]
        if missing:
            out.append(f"{name}: missing {', '.join(missing)}")
            continue
        if t["id"] in ids:
            out.append(f"{name}: id used twice")
        ids.add(t["id"])
        req = " ".join(t["request"].lower().split())
        if req in requests:
            out.append(f"{name}: same request as another task")
        requests.add(req)
        if t["behaviour"] not in BEHAVIOURS:
            out.append(f"{name}: behaviour must be one of {', '.join(BEHAVIOURS)}")
            continue
        if t["behaviour"] == "call" and not t.get("calls"):
            out.append(f"{name}: a call task needs calls")
        if t["behaviour"] == "answer" and not t.get("mentions"):
            out.append(f"{name}: an answer task needs mentions")
        try:
            case = to_case(t)
        except (TypeError, ValueError) as e:
            out.append(f"{name}: malformed ({type(e).__name__}: {str(e)[:120]})")
            continue
        results = [(c, registry.execute(c)) for c in case.expected.calls]
        out += [
            f"{name}: {c.name} fails in the sandbox: {r.error} {r.details}" for c, r in results if not r.ok
        ]
        if t["behaviour"] == "call" and results and all(r.ok for _, r in results):
            reference = "\n".join(render_tool_call(c) for c, _ in results)
            if not score_output(case, reference)["task_success"]:
                out.append(f"{name}: the reference calls themselves do not pass the scorer")
    return out


def _line(row: dict) -> str:
    return ", ".join(
        f"{k}={v}" for k, v in row.items() if not isinstance(v, (dict, list)) and len(str(v)) < 90
    )


def sheet() -> str:
    w = default_world()
    reg = build_registry("fixture")
    L = [
        "# What you can ask about",
        "",
        "A fictional company sandbox. Write requests the way you would at work.",
        "",
    ]
    L += ["## Repositories", ""] + [f"- {name}: {r['description']}" for name, r in w.repos.items()]
    L += ["", "## Workflow runs", ""] + [
        f"- {r['id']} {r['repo']} {r['workflow']}: {r['status']}" for r in w.runs
    ]
    for title, rows in (("Deployments", w.deployments), ("Pull requests", w.prs), ("Issues", w.issues)):
        L += ["", f"## {title}", ""] + [f"- {_line(r)}" for r in rows]
    L += ["", "## Database tables", ""]
    L += [
        f"- {name}: {', '.join(rows[0]) if isinstance(rows, list) and rows else ''}"
        for name, rows in w.db_tables.items()
    ]
    L += ["", "## Tools", ""]
    for s in reg.specs():
        args = ", ".join(s.parameters.get("properties", {}))
        L.append(f"- `{s.name}({args})`: {s.description}")
    return "\n".join(L) + "\n"


def build(path: Path, out: Path, allow_small: bool) -> None:
    tasks = yaml.safe_load(path.read_text()) or []
    found = problems(tasks)
    if found:
        sys.exit("Not built:\n  " + "\n  ".join(found))
    if len(tasks) < MIN_TASKS and not allow_small:
        sys.exit(
            f"Not built: {len(tasks)} tasks, at least {MIN_TASKS} are needed (--allow-small to try the harness)"
        )
    cases = [to_case(t) for t in tasks]
    pool = generate(range(0, 68), DOMAIN_FAMILIES | SAFETY_FAMILIES, seed=42, per_family_cap=30)
    near = leakage_audit(pool, {"realworld": cases})["suites"]["realworld"]
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "realworld.jsonl", [c.model_dump(exclude_none=True) for c in cases])
    write_json(
        out / "manifest.json",
        {
            "version": VERSION,
            "files": {"realworld": {"sha256": sha256_file(out / "realworld.jsonl"), "n": len(cases)}},
            "authors": sorted({t["author"] for t in tasks}),
            "exact_matches_with_training": near["exact_user_turn_matches"],
            "near_duplicates_of_training": near["near_duplicates"],
        },
    )
    print(
        f"{len(cases)} tasks written to {out}. Requests matching training data: "
        f"{near['exact_user_turn_matches']} exact, {near['near_duplicates']} near."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sheet")
    b = sub.add_parser("build")
    b.add_argument("tasks")
    b.add_argument("--out", default=str(REPO_ROOT / "data/validation"))
    b.add_argument("--allow-small", action="store_true")
    a = ap.parse_args()
    if a.cmd == "sheet":
        out = REPO_ROOT / "data/validation/WORLD.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(sheet())
        print(out)
    else:
        build(Path(a.tasks), Path(a.out), a.allow_small)
        assert load_cases(Path(a.out) / "realworld.jsonl")


if __name__ == "__main__":
    main()
