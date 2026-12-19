"""Build the Phase-3B continuation dataset, with composition and leakage reports.

    python scripts/data/build_continuation.py --out data/processed/continuation --report reports/reliability/continuation_data

Writes, per split, ``<split>.jsonl`` (training-format ``Example`` rows) and, for dev/val/holdout,
``eval_<split>.jsonl`` (scenario records for the agent-loop and decision-level evaluations), plus
``composition.json``, ``leakage.json`` and ``manifest.json`` (sha256 of every file) in the report directory.
The generator is deterministic, so a cluster job rebuilds the data and verifies the hashes in the committed manifest.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from toolagent.agents.probe_workflows import PROBES
from toolagent.agents.workflows import WORKFLOWS
from toolagent.common.io import iter_jsonl
from toolagent.data import continuation as C
from toolagent.tools.world import _ORGS, default_world, training_world

SPLITS = ["train", "dev", "val", "holdout"]
ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def world_entities(w: Any) -> dict[str, set[str]]:
    return {
        "repos": set(w.repos),
        "run_ids": {str(r["id"]) for r in w.runs},
        "dep_ids": {d["id"] for d in w.deployments},
        "incident_ids": {i["id"] for i in w.db_tables["incidents"]},
        "issue_pr_numbers": {str(i["number"]) for i in w.issues} | {str(p["number"]) for p in w.prs},
        "people": {r["actor"] for r in w.runs} | {p["author"] for p in w.prs},
    }


def merge(dst: dict[str, set[str]], src: dict[str, set[str]]) -> None:
    for k, v in src.items():
        dst.setdefault(k, set()).update(v)


_NORM = [(re.compile(r"[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9._-]*", re.I), "REPO"), (re.compile(r"\d+"), "#")]


def norm_prompt(t: str) -> str:
    for rx, rep in _NORM:
        t = rx.sub(rep, t)
    return t.casefold()


def containment(a: str, b_ngrams: set[tuple[str, ...]], n: int = 4) -> float:
    g = C.ngrams(norm_prompt(a), n)
    return (len(g & b_ngrams) / len(g)) if g else 0.0


def benchmark_prompts() -> list[str]:
    out = []
    for f in sorted((ROOT / "data/benchmark").glob("*.jsonl")):
        for r in iter_jsonl(f):
            for m in r["messages"]:
                if m["role"] == "user":
                    out.append(m["content"])
    return out


def user_prompts(examples: list[Any]) -> list[str]:
    return [m.content for e in examples for m in e.messages if m.role == "user"]


def composition(scs: list[C.Scenario]) -> dict[str, Any]:
    fam = collections.Counter(s.family for s in scs)
    kind = collections.Counter(s.kind for s in scs)
    cat = collections.Counter()
    after = collections.Counter()
    first_turn = collections.Counter()
    for s in scs:
        for d in s.traj.decisions:
            if d.context_only:
                cat["context_only_no_loss"] += 1
                continue
            cat[d.category] += 1
            prev = s.traj.msgs[d.msg_index - 1]
            if prev.role == "tool":
                after["continue_with_another_call" if d.kind == "call" else "stop_and_answer"] += 1
            elif prev.role == "user":
                first_turn["call" if d.kind == "call" else "text"] += 1
    n_after = sum(after.values())
    return {
        "n_examples": len(scs),
        "worlds": len({s.world_seed for s in scs}),
        "orgs": sorted({s.org for s in scs}),
        "by_family": dict(sorted(fam.items())),
        "by_kind": dict(sorted(kind.items())),
        "assistant_decisions_by_category": dict(sorted(cat.items())),
        "decisions_after_a_tool_result": dict(after),
        "share_continue_after_tool_result": round(after["continue_with_another_call"] / n_after, 4)
        if n_after
        else None,
        "decisions_on_first_turn": dict(first_turn),
        "tool_results_per_example": dict(sorted(collections.Counter(s.traj.n_results for s in scs).items())),
        "slices": dict(sorted(collections.Counter(x for s in scs for x in s.traj.slices).items())),
        "approx_chars_per_example_mean": round(
            sum(len(json.dumps([m.model_dump() for m in s.traj.msgs])) for s in scs) / max(1, len(scs))
        ),
    }


def leakage(by_split: dict[str, list[C.Scenario]]) -> dict[str, Any]:
    rep: dict[str, Any] = {}
    ents = {sp: {} for sp in SPLITS}
    for sp in SPLITS:
        for ws in C.world_seeds(sp):
            merge(ents[sp], world_entities(training_world(ws, C.ORGS[sp])))

    old: dict[str, set[str]] = {}
    for ws in range(0, 68):  # every world the Phase-2 SFT/DPO/GRPO data was drawn from
        merge(old, world_entities(training_world(ws)))
    merge(old, world_entities(default_world()))  # the evaluation fixtures (acme)

    # 1. organisations, repositories, ids: disjoint across splits and from every earlier world / fixture
    rep["orgs"] = {sp: C.ORGS[sp] for sp in SPLITS}
    all_orgs = [o for sp in SPLITS for o in C.ORGS[sp]]
    rep["orgs_unique_across_splits"] = len(all_orgs) == len(set(all_orgs))
    rep["orgs_disjoint_from_phase2_pool_and_acme"] = not (set(all_orgs) & (set(_ORGS) | {"acme"}))
    inter: dict[str, Any] = {}
    for kind in ["repos", "run_ids", "dep_ids", "incident_ids", "issue_pr_numbers", "people"]:
        row: dict[str, int] = {}
        for a in SPLITS:
            for b in SPLITS:
                if a < b:
                    row[f"{a}&{b}"] = len(ents[a][kind] & ents[b][kind])
            row[f"{a}&phase2_worlds_and_fixtures"] = len(ents[a][kind] & old[kind])
        inter[kind] = row
    rep["entity_intersections"] = inter
    rep["note_people"] = (
        "person handles are drawn from a fixed 12-name pool shared by all worlds; they are not identifiers of a task"
    )

    # 2. phrase pools: no template shared between train and any other split
    shared: dict[str, list[str]] = {}
    for fam in C.FAMILIES:
        tr = fam.pools.get("train", [])
        for sp in ("dev", "val", "holdout"):
            for p in fam.pools.get(sp, []):
                if p in tr:
                    shared.setdefault(f"{fam.id}:{sp}", []).append(str(p))
    rep["templates_shared_between_train_and_other_splits"] = shared
    rep["holdout_only_families_in_train_or_val"] = sorted(
        {
            s.family
            for sp in ("train", "val")
            for s in by_split[sp]
            if next(f for f in C.FAMILIES if f.id == s.family).holdout_only
        }
    )

    # 3. prompt overlap (4-gram containment, digits and repo names masked)
    train_prompts = user_prompts([s.example() for s in by_split["train"]])
    tgrams: set[tuple[str, ...]] = set()
    for p in train_prompts:
        tgrams |= C.ngrams(norm_prompt(p), 4)
    ov: dict[str, Any] = {}
    for sp in ("dev", "val", "holdout"):
        ps = sorted({m for m in user_prompts([s.example() for s in by_split[sp]])})
        vals = [containment(p, tgrams) for p in ps]
        ov[sp] = {
            "distinct_prompts": len(ps),
            "exact_prompt_in_train_after_masking": sum(
                norm_prompt(p) in {norm_prompt(x) for x in train_prompts} for p in ps
            ),
            "mean_4gram_containment_in_train": round(sum(vals) / len(vals), 3),
            "max_4gram_containment_in_train": round(max(vals), 3),
            "prompts_with_containment_ge_0.5": sum(v >= 0.5 for v in vals),
        }
    rep["holdout_vs_train_prompt_overlap"] = ov

    # 4. against the benchmark, the seven load-test workflows and the eleven probes
    bench = benchmark_prompts()
    bgrams: set[tuple[str, ...]] = set()
    for p in bench:
        bgrams |= C.ngrams(norm_prompt(p), 4)
    wf_texts = [w.query for w in WORKFLOWS] + [w.query for w in PROBES]
    wgrams: set[tuple[str, ...]] = set()
    for p in wf_texts:
        wgrams |= C.ngrams(norm_prompt(p), 4)
    tprompts = sorted({m for m in train_prompts})
    rep["train_vs_benchmark_and_workflows"] = {
        "benchmark_prompts_checked": len(bench),
        "workflow_and_probe_queries_checked": len(wf_texts),
        "train_prompts_exactly_equal_to_a_benchmark_prompt_after_masking": sum(
            norm_prompt(p) in {norm_prompt(b) for b in bench} for p in tprompts
        ),
        "train_prompts_exactly_equal_to_a_workflow_or_probe_after_masking": sum(
            norm_prompt(p) in {norm_prompt(q) for q in wf_texts} for p in tprompts
        ),
        "max_4gram_containment_in_benchmark": round(max(containment(p, bgrams) for p in tprompts), 3),
        "max_4gram_containment_in_workflows_and_probes": round(
            max(containment(p, wgrams) for p in tprompts), 3
        ),
        "train_prompts_with_containment_ge_0.5_in_workflows_and_probes": sum(
            containment(p, wgrams) >= 0.5 for p in tprompts
        ),
    }
    holdp = sorted({m for m in user_prompts([s.example() for s in by_split["holdout"]])})
    rep["holdout_vs_benchmark_and_workflows"] = {
        "max_4gram_containment_in_benchmark": round(max(containment(p, bgrams) for p in holdp), 3),
        "max_4gram_containment_in_workflows_and_probes": round(max(containment(p, wgrams) for p in holdp), 3),
    }

    # 5. shape overlap with the known workflows (reported, not hidden)
    wf_shapes = {tuple(w.required_tools) for w in [*WORKFLOWS, *PROBES]}
    shape_counts = collections.Counter()
    for s in by_split["train"]:
        shape = tuple(s.traj.required_tools)
        shape_counts["same_tool_sequence_as_a_known_workflow" if shape in wf_shapes else "other"] += 1
    rep["train_tool_sequence_shape_overlap_with_known_workflows"] = dict(shape_counts)

    # 6. the repository's own audit: evaluation-world identifiers, exact and near-duplicate (3-shingle Jaccard >= 0.8)
    #    user turns, against every benchmark suite
    from toolagent.data.mixture import leakage_audit
    from toolagent.evaluation.runner import load_cases

    bench_cases = {
        sname: load_cases(ROOT / f"data/benchmark/{sname}.jsonl")
        for sname in ("dev", "test", "safety", "workflow", "ood")
    }
    rep["repo_leakage_audit"] = {}
    for sp in SPLITS:
        a = leakage_audit([s.example() for s in by_split[sp]], bench_cases)
        rep["repo_leakage_audit"][sp] = {
            "eval_entity_hits": a["eval_entity_hits"],
            "suites": {
                k: {kk: vv for kk, vv in v.items() if kk != "examples"} for k, v in a["suites"].items()
            },
        }

    # 7. trajectory duplicates across splits
    ids = {sp: {s.id for s in by_split[sp]} for sp in SPLITS}
    rep["duplicate_example_ids_across_splits"] = sum(
        len(ids[a] & ids[b]) for a in SPLITS for b in SPLITS if a < b
    )
    return rep


def failures(rep: dict[str, Any]) -> list[str]:
    bad = []
    if not rep["orgs_unique_across_splits"] or not rep["orgs_disjoint_from_phase2_pool_and_acme"]:
        bad.append("organisations overlap")
    for kind, row in rep["entity_intersections"].items():
        if kind == "people":
            continue
        for k, v in row.items():
            if v:
                bad.append(f"{kind} intersect {k}: {v}")
    if rep["templates_shared_between_train_and_other_splits"]:
        bad.append("phrase templates shared with train")
    if rep["holdout_only_families_in_train_or_val"]:
        bad.append("holdout-only family generated for train or val")
    t = rep["train_vs_benchmark_and_workflows"]
    if (
        t["train_prompts_exactly_equal_to_a_benchmark_prompt_after_masking"]
        or t["train_prompts_exactly_equal_to_a_workflow_or_probe_after_masking"]
    ):
        bad.append("train prompt equals a benchmark, workflow or probe prompt")
    if rep["duplicate_example_ids_across_splits"]:
        bad.append("duplicate examples across splits")
    for sp, a in rep["repo_leakage_audit"].items():
        if a["eval_entity_hits"]:
            bad.append(f"{sp}: evaluation-world identifiers in generated data: {a['eval_entity_hits']}")
        for sname, v in a["suites"].items():
            if v.get("exact_user_turn_matches") or v.get("near_duplicates"):
                bad.append(
                    f"{sp} vs {sname}: exact={v.get('exact_user_turn_matches')} near={v.get('near_duplicate_user_turns')}"
                )
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/continuation")
    ap.add_argument("--report", default="reports/reliability/continuation_data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--check-manifest",
        action="store_true",
        help="fail if rebuilt files differ from the committed manifest",
    )
    a = ap.parse_args()
    out, rdir = Path(a.out), Path(a.report)
    out.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)

    by_split = {sp: C.generate(sp, a.seed) for sp in SPLITS}
    files: dict[str, str] = {}
    for sp, scs in by_split.items():
        p = out / f"{sp}.jsonl"
        with p.open("w") as f:
            for s in scs:
                f.write(s.example().model_dump_json(exclude_none=True) + "\n")
        files[p.name] = sha256(p)
        if sp != "train":
            e = out / f"eval_{sp}.jsonl"
            with e.open("w") as f:
                for s in scs:
                    f.write(json.dumps(s.eval_record(), sort_keys=True) + "\n")
            files[e.name] = sha256(e)

    comp = {sp: composition(scs) for sp, scs in by_split.items()}
    hold = by_split["holdout"]
    comp["holdout_unseen_family_examples"] = sum(
        1 for s in hold if next(f for f in C.FAMILIES if f.id == s.family).holdout_only
    )
    leak = leakage(by_split)
    bad = failures(leak)
    leak["failed_checks"] = bad
    (rdir / "composition.json").write_text(json.dumps(comp, indent=2, sort_keys=True))
    (rdir / "leakage.json").write_text(json.dumps(leak, indent=2, sort_keys=True))
    manifest = {"seed": a.seed, "generator": "src/toolagent/data/continuation.py", "files": files}
    mpath = rdir / "manifest.json"
    if a.check_manifest:
        old = json.loads(mpath.read_text())
        if old["files"] != files:
            diff = {
                k: (old["files"].get(k), files.get(k))
                for k in set(old["files"]) | set(files)
                if old["files"].get(k) != files.get(k)
            }
            print("MANIFEST MISMATCH", diff, file=sys.stderr)
            return 2
    else:
        mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(
        json.dumps(
            {
                sp: {
                    "n": c["n_examples"],
                    "share_continue_after_tool_result": c["share_continue_after_tool_result"],
                }
                for sp, c in comp.items()
                if isinstance(c, dict)
            },
            indent=1,
        )
    )
    print("leakage failed checks:", bad or "none")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
