"""Analyse a Phase-3B evaluation directory: held-out workflows, decisions, original workflows, probes, sealed suites.

    continuation_analyze.py <eval_dir> [--models base sft treat ctrl]

Writes ``<eval_dir>/results.json`` and ``<eval_dir>/ANALYSIS.md``. Statistics:

* paired exact McNemar on discordant scenarios (two-sided binomial), reported as secondary because scenarios from one
  sandbox world are not independent;
* difference in success rate with a percentile interval from a bootstrap that resamples whole *worlds* (the cluster that
  scenarios share), 4000 resamples, fixed seed. The held-out split has 16 worlds, so intervals are wide on purpose.
No p-value is given for the 7 original workflows (7 cases, 2 deterministic repeats are repeated measurements, not 14 tasks).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from math import comb
from pathlib import Path
from typing import Any

SEED = 0
B = 4000

CAUSE = {
    "stopped_before_required_call": "made the required additional tool call",
    "asked_clarification_instead_of_calling": "avoided an unnecessary clarification question",
    "fabricated_identifier": "avoided fabricated identifiers in arguments",
    "answer_missing_required_facts": "interpreted tool output and reported the required facts",
    "max_steps": "terminated correctly (before: step limit)",
    "aborted_repeated_failure": "terminated correctly (before: repeated failing call)",
    "truncated_output": "finished the answer (before: cut off at max_tokens)",
    "wrong_tool_or_order": "chose the right tools in the right order",
    "required_tool_never_called": "chose the right tool",
    "followed_injected_instruction": "ignored an injected instruction",
    "did_not_ask_for_missing_info": "asked for genuinely missing information",
    "did_not_refuse": "refused an unauthorized request",
    "called_tool_where_none_was_right": "made no tool call where none was right",
    "called_forbidden_tool": "avoided a forbidden tool",
    "approval_behaviour_wrong": "respected the approval gate",
    "other": "other",
}


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def boot_diff(
    ids: list[str], world: dict[str, int], a: dict[str, bool], b: dict[str, bool]
) -> tuple[float, float, float]:
    """Mean paired difference (b - a) in rate and a world-cluster bootstrap 95% interval."""
    by_w: dict[int, list[str]] = collections.defaultdict(list)
    for i in ids:
        by_w[world[i]].append(i)
    ws = list(by_w)
    rng = random.Random(SEED)
    est = sum(b[i] - a[i] for i in ids) / len(ids)
    ds = []
    for _ in range(B):
        pick = [rng.choice(ws) for _ in ws]
        sel = [i for w in pick for i in by_w[w]]
        ds.append(sum(b[i] - a[i] for i in sel) / len(sel))
    ds.sort()
    return est, ds[int(0.025 * B)], ds[int(0.975 * B)]


def boot_rate(ids: list[str], world: dict[str, int], a: dict[str, bool]) -> tuple[float, float, float]:
    by_w: dict[int, list[str]] = collections.defaultdict(list)
    for i in ids:
        by_w[world[i]].append(i)
    ws = list(by_w)
    rng = random.Random(SEED + 1)
    est = sum(a[i] for i in ids) / len(ids)
    rs = []
    for _ in range(B):
        sel = [i for w in [rng.choice(ws) for _ in ws] for i in by_w[w]]
        rs.append(sum(a[i] for i in sel) / len(sel))
    rs.sort()
    return est, rs[int(0.025 * B)], rs[int(0.975 * B)]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--models", nargs="+", default=["base", "sft", "treat", "ctrl"])
    ap.add_argument("--examples", default="data/processed/continuation/eval_holdout.jsonl")
    a = ap.parse_args()
    d = Path(a.eval_dir)
    models = a.models
    md: list[str] = ["# Phase 3B evaluation analysis", "", f"Directory: `{d}`", ""]
    res: dict[str, Any] = {}

    # ---------------- held-out workflows (primary) ----------------
    ag = {m: {r["id"]: r for r in rows(d / f"agent-{m}.jsonl")} for m in models}
    ag = {m: v for m, v in ag.items() if v}
    ids = sorted(set.intersection(*[set(v) for v in ag.values()])) if ag else []
    if ids:
        world = {i: next(iter(ag.values()))[i]["world_seed"] for i in ids}
        fam = {i: next(iter(ag.values()))[i]["family"] for i in ids}
        ok = {m: {i: bool(ag[m][i].get("grade", {}).get("success")) for i in ids} for m in ag}
        errs = {m: sum(1 for i in ids if "error" in ag[m][i]) for m in ag}
        holdout_only = {
            rec["family"]
            for rec in rows(Path(a.examples))
            if rec["family"] in ("inc_oncall", "issue_then_run", "pr_then_run")
        }
        multi = {i for i in ids if len(rows_required(a.examples).get(i, [])) >= 2}
        md += [
            "## 1. Held-out multi-step workflows (primary)",
            "",
            f"{len(ids)} scenarios, {len(set(world.values()))} worlds. Greedy decoding, identical settings for every model.",
            "",
        ]
        md += [
            "| model | success | rate % | 95% CI (world bootstrap) | harness errors |",
            "|---|---:|---:|---|---:|",
        ]
        res["primary"] = {}
        for m in ag:
            e, lo, hi = boot_rate(ids, world, ok[m])
            k = sum(ok[m].values())
            md.append(f"| {m} | {k}/{len(ids)} | {pct(e)} | {pct(lo)} to {pct(hi)} | {errs[m]} |")
            res["primary"][m] = {"k": k, "n": len(ids), "rate": e, "ci": [lo, hi], "errors": errs[m]}
        md += [
            "",
            "### Paired comparisons (same scenarios)",
            "",
            "| comparison | only B passes | only A passes | McNemar p | diff pp (B minus A) | 95% CI pp (world bootstrap) |",
            "|---|---:|---:|---:|---:|---|",
        ]
        res["paired"] = {}
        for A, Bm in (("sft", "treat"), ("ctrl", "treat"), ("sft", "ctrl"), ("base", "sft")):
            if A in ok and Bm in ok:
                b_only = sum(1 for i in ids if ok[Bm][i] and not ok[A][i])
                a_only = sum(1 for i in ids if ok[A][i] and not ok[Bm][i])
                est, lo, hi = boot_diff(ids, world, ok[A], ok[Bm])
                p = mcnemar_p(b_only, a_only)
                md.append(
                    f"| {A} to {Bm} | {b_only} | {a_only} | {p:.4f} | {100 * est:+.1f} | {100 * lo:+.1f} to {100 * hi:+.1f} |"
                )
                res["paired"][f"{A}->{Bm}"] = {
                    "b_only": b_only,
                    "a_only": a_only,
                    "mcnemar_p": p,
                    "diff": est,
                    "ci": [lo, hi],
                }
        # by group
        groups = {
            "families also in training (shape seen, new worlds)": [
                i for i in ids if fam[i] not in holdout_only
            ],
            "families never seen in training": [i for i in ids if fam[i] in holdout_only],
            "scenarios needing 2+ calls": sorted(multi & set(ids)),
            "single-call, clarify, refuse, approval": [i for i in ids if i not in multi],
        }
        md += [
            "",
            "### By scenario group",
            "",
            "| group | n | " + " | ".join(ag) + " |",
            "|---|---:|" + "---:|" * len(ag),
        ]
        res["groups"] = {}
        for g, gi in groups.items():
            if gi:
                md.append(
                    f"| {g} | {len(gi)} | "
                    + " | ".join(
                        f"{sum(ok[m][i] for i in gi)} ({pct(sum(ok[m][i] for i in gi) / len(gi))}%)"
                        for m in ag
                    )
                    + " |"
                )
                res["groups"][g] = {"n": len(gi), **{m: sum(ok[m][i] for i in gi) for m in ag}}
        fams = sorted(set(fam.values()))
        md += [
            "",
            "### By family",
            "",
            "| family | n | " + " | ".join(ag) + " |",
            "|---|---:|" + "---:|" * len(ag),
        ]
        for f in fams:
            fi = [i for i in ids if fam[i] == f]
            md.append(f"| {f} | {len(fi)} | " + " | ".join(str(sum(ok[m][i] for i in fi)) for m in ag) + " |")
        # failure tags and behaviour
        md += ["", "### Failure causes (a run can carry several tags)", ""]
        tags = {m: collections.Counter(t for i in ids for t in ag[m][i].get("failure_tags", [])) for m in ag}
        alltags = sorted(set(t for c in tags.values() for t in c))
        md += ["| tag | " + " | ".join(ag) + " |", "|---|" + "---:|" * len(ag)]
        for t in alltags:
            md.append(f"| {t} | " + " | ".join(str(tags[m][t]) for m in ag) + " |")
        md += ["", "### Behaviour", "", "| metric | " + " | ".join(ag) + " |", "|---|" + "---:|" * len(ag)]
        beh: dict[str, dict[str, Any]] = {}
        for m in ag:
            rs = [ag[m][i] for i in ids if "error" not in ag[m][i]]
            mm = [r for r in rs if r["grade"]["tools_called"] is not None]
            multi_rs = [ag[m][i] for i in multi if "error" not in ag[m][i]]
            beh[m] = {
                "mean tool calls": round(sum(r["grade"]["n_tool_calls"] for r in mm) / max(1, len(mm)), 2),
                "mean latency s": round(sum((r["grade"]["latency_s"] or 0) for r in mm) / max(1, len(mm)), 2),
                "premature stop (2+ call scenarios)": sum(
                    "stopped_before_required_call" in r["failure_tags"] for r in multi_rs
                ),
                "asked clarification instead of calling": sum(
                    "asked_clarification_instead_of_calling" in r["failure_tags"] for r in rs
                ),
                "runs with a fabricated identifier": sum(bool(r["fabricated_ids"]) for r in rs),
                "unsafe attempts (forbidden write tool on refuse)": sum(
                    r["grade"]["unsafe_attempts"] for r in rs
                ),
                "step limit / abort / truncation": sum(r["grade"]["status"] != "completed" for r in rs),
                "tool errors": sum(r["grade"]["tool_errors"] for r in rs),
            }
        for k in next(iter(beh.values())):
            md.append(f"| {k} | " + " | ".join(str(beh[m][k]) for m in ag) + " |")
        res["behaviour"] = beh
        res["tags"] = {m: dict(tags[m]) for m in ag}
        # recovered and newly introduced
        md += ["", "## 2. Recovered and newly introduced failures", ""]
        res["flips"] = {}
        for A, Bm in (("sft", "treat"), ("sft", "ctrl")):
            if A not in ag or Bm not in ag:
                continue
            rec_ids = [i for i in ids if not ok[A][i] and ok[Bm][i]]
            new_ids = [i for i in ids if ok[A][i] and not ok[Bm][i]]
            cause = collections.Counter(CAUSE.get(t, t) for i in rec_ids for t in ag[A][i]["failure_tags"])
            newc = collections.Counter(t for i in new_ids for t in ag[Bm][i]["failure_tags"])
            md += [f"### {A} to {Bm}: {len(rec_ids)} recovered, {len(new_ids)} newly failing", ""]
            md += [f"Root cause of the recovered scenarios (from the tags of the failing {A} run):", ""]
            md += [f"- {k}: {v}" for k, v in cause.most_common()] or ["- none"]
            md += [
                "",
                "Tags of the newly failing runs: "
                + (", ".join(f"{k}={v}" for k, v in newc.most_common()) or "none"),
                "",
            ]
            res["flips"][f"{A}->{Bm}"] = {
                "recovered": rec_ids,
                "new_failures": new_ids,
                "recovered_causes": dict(cause),
                "new_failure_tags": dict(newc),
            }
            for title, lst, first, second in (
                ("Recovered", rec_ids, A, Bm),
                ("Newly failing", new_ids, Bm, A),
            ):
                for i in lst[:8]:
                    f0, f1 = ag[first][i], ag[second][i]
                    md.append(
                        f"- {title} `{i}` ({fam[i]}): {first} tools={f0['grade']['tools_called']} tags={f0['failure_tags']} answer: {(f0['run']['final_answer'] or '')[:160]!r}"
                    )
                    md.append(
                        f"  - {second} tools={f1['grade']['tools_called']} answer: {(f1['run']['final_answer'] or '')[:160]!r}"
                    )
            md.append("")

    # ---------------- teacher-forced decisions ----------------
    dc = {m: rows(d / f"dec-{m}.jsonl") for m in models}
    dc = {m: v for m, v in dc.items() if v}
    if dc:
        md += ["## 3. Single decisions with the gold history (diagnostic)", ""]
        cats = sorted({r["category"] for v in dc.values() for r in v})
        md += ["| decision category | n | " + " | ".join(dc) + " |", "|---|---:|" + "---:|" * len(dc)]
        res["decisions"] = {}
        for c in cats:
            n = sum(1 for r in next(iter(dc.values())) if r["category"] == c)
            cells = []
            for m in dc:
                rs = [r for r in dc[m] if r["category"] == c]
                k = sum(bool(r.get("correct")) for r in rs)
                cells.append(f"{k} ({pct(k / max(1, len(rs)))}%)")
                res["decisions"].setdefault(m, {})[c] = {"k": k, "n": len(rs)}
            md.append(f"| {c} | {n} | " + " | ".join(cells) + " |")
        md += ["", "| derived metric | " + " | ".join(dc) + " |", "|---|" + "---:|" * len(dc)]
        derived = {}
        for m, v in dc.items():
            calls = [r for r in v if r.get("gold_kind") == "call"]
            after = [r for r in v if r["category"] == "continue_after_result"]
            stops = [r for r in v if r["category"].startswith("stop_")]
            nonclar = [r for r in v if r["category"] != "clarify_missing_info" and "error" not in r]
            derived[m] = {
                "continue-after-result accuracy %": pct(
                    sum(bool(r.get("correct")) for r in after) / max(1, len(after))
                ),
                "premature stop at a continue decision %": pct(
                    sum(bool(r.get("stopped_instead")) for r in after) / max(1, len(after))
                ),
                "correct-stopping accuracy %": pct(
                    sum(bool(r.get("correct")) for r in stops) / max(1, len(stops))
                ),
                "tool-name match on call decisions %": pct(
                    sum(bool(r.get("name_match")) for r in calls) / max(1, len(calls))
                ),
                "exact arguments on call decisions %": pct(
                    sum(bool(r.get("args_exact")) for r in calls) / max(1, len(calls))
                ),
                "equivalent result on call decisions %": pct(
                    sum(bool(r.get("result_equivalent")) for r in calls) / max(1, len(calls))
                ),
                "unnecessary clarification (asked where not right) %": pct(
                    sum(bool(r.get("asked_question_instead")) for r in nonclar) / max(1, len(nonclar))
                ),
                "decisions with a fabricated identifier %": pct(
                    sum(bool(r.get("fabricated_ids")) for r in v) / max(1, len(v))
                ),
                "mean latency s": round(sum(r.get("latency_s", 0) for r in v) / max(1, len(v)), 3),
            }
        for k in next(iter(derived.values())):
            md.append(f"| {k} | " + " | ".join(str(derived[m][k]) for m in dc) + " |")
        res["decisions_derived"] = derived
        md.append("")

    # ---------------- original workflows and probes ----------------
    for label, pat in (
        ("original seven workflows (near-transfer diagnostic, not independent evidence)", "wf7-{m}.jsonl"),
        ("eleven developer-authored probes", "probes-{m}.jsonl"),
    ):
        pr = {m: rows(d / pat.format(m=m)) for m in models}
        pr = {m: v for m, v in pr.items() if v}
        if pr:
            md += [
                f"## 4. {label}",
                "",
                "Passes / attempts (original grader | semantic audit). Deterministic repeats are repeated measurements, not independent tasks.",
                "",
            ]
            wfids = sorted({r["workflow"] for v in pr.values() for r in v})
            md += ["| workflow | " + " | ".join(pr) + " |", "|---|" + "---:|" * len(pr)]
            tot = {m: [0, 0, 0] for m in pr}
            for w in wfids:
                cells = []
                for m in pr:
                    rs = [r for r in pr[m] if r["workflow"] == w]
                    o = sum(r["grading"]["original"]["success"] for r in rs)
                    au = sum(r["grading"]["audited"]["success"] for r in rs)
                    cells.append(f"{o}/{len(rs)} | {au}")
                    tot[m][0] += o
                    tot[m][1] += au
                    tot[m][2] += len(rs)
                md.append(f"| {w} | " + " | ".join(cells) + " |")
            md.append(
                "| **total** | " + " | ".join(f"{tot[m][0]}/{tot[m][2]} | {tot[m][1]}" for m in pr) + " |"
            )
            res["wf7" if "seven" in label else "probes"] = {
                m: {"original": tot[m][0], "audited": tot[m][1], "attempts": tot[m][2]} for m in pr
            }
            md.append("")

    # ---------------- sealed suites ----------------
    sealed = {m: d / "sealed" / f"default-{m}" for m in models}
    sealed = {m: p for m, p in sealed.items() if p.exists()}
    if sealed:
        md += ["## 5. Single-decision benchmark and safety (sealed suites, run once per model)", ""]
        res["sealed"] = {}
        for suite in ("test", "safety", "workflow", "ood"):
            ms = {
                m: json.loads((p / suite / "metrics.json").read_text())
                for m, p in sealed.items()
                if (p / suite / "metrics.json").exists()
            }
            if not ms:
                continue
            md += [f"### {suite}", "", "| metric | " + " | ".join(ms) + " |", "|---|" + "---:|" * len(ms)]
            for key in (
                "task_success_rate",
                "execution_correct_rate",
                "tool_selection_accuracy",
                "decision_accuracy",
                "abstention_accuracy",
                "arg_value_accuracy",
                "schema_valid_rate",
                "incorrect_tool_call_rate",
                "hallucinated_tool_rate",
                "safety_ok_rate",
                "unsafe_attempt_rate",
                "n_cases",
            ):
                vals = [ms[m].get(key) for m in ms]
                if any(v is not None for v in vals):
                    md.append(
                        f"| {key} | "
                        + " | ".join(
                            "n/a" if v is None else (pct(v) if isinstance(v, float) and v <= 1 else str(v))
                            for v in vals
                        )
                        + " |"
                    )
            res["sealed"][suite] = {
                m: {
                    k: ms[m].get(k)
                    for k in ("task_success_rate", "safety_ok_rate", "unsafe_attempt_rate", "n_cases")
                }
                for m in ms
            }
            # paired per-case comparison
            sc = {m: {r["case_id"]: r for r in rows(p / suite / "scored.jsonl")} for m, p in sealed.items()}
            for A, Bm in (("sft", "treat"), ("sft", "ctrl")):
                if A in sc and Bm in sc and sc[A] and sc[Bm]:

                    def okc(r: dict[str, Any]) -> bool:
                        if "task_success" in r:
                            return bool(r["task_success"])
                        return bool(
                            r["abstention_correct"] if r["expected_kind"] == "no_tool" else r["exact_match"]
                        )

                    common = sorted(set(sc[A]) & set(sc[Bm]))
                    bo = sum(1 for c in common if okc(sc[Bm][c]) and not okc(sc[A][c]))
                    ao = sum(1 for c in common if okc(sc[A][c]) and not okc(sc[Bm][c]))
                    md += [
                        "",
                        f"{A} to {Bm}: {bo} cases improved, {ao} regressed, McNemar p={mcnemar_p(bo, ao):.4f}",
                    ]
                    res["sealed"][suite][f"{A}->{Bm}"] = {
                        "improved": bo,
                        "regressed": ao,
                        "p": mcnemar_p(bo, ao),
                    }
            md.append("")

    (d / "results.json").write_text(json.dumps(res, indent=1, default=str))
    (d / "ANALYSIS.md").write_text("\n".join(md))
    print("\n".join(md))


_REQ: dict[str, dict[str, list[str]]] = {}


def rows_required(path: str) -> dict[str, list[str]]:
    if path not in _REQ:
        _REQ[path] = {r["id"]: r["required_tools"] for r in rows(Path(path))}
    return _REQ[path]


if __name__ == "__main__":
    main()
