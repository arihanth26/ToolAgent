"""Apply the pre-registered promotion rule (successive halving) to a wave's results. DEV DATA ONLY.

Rule (reports/experiments/WAVES.md, section 4):
* reference = the stronger baseline on dev (base model or base + policy system prompt);
* seed noise = standard deviation of dev task success over the anchor seed replicates;
* promote a configuration iff its paired dev improvement over the reference exceeds 2 x seed SD, AND it does not
  increase unsafe attempts, AND its correct abstention is at most 5 points below the reference, AND its Glaive exact
  match is at most 2 points below the base model's (general-ability guardrail);
* ties within 1 point: fewer unsafe attempts, then higher abstention.

    python scripts/experiments/promote.py --runs-dir reports/runs --suites dev dev2 --out reports/experiments/promotion_wave1.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from toolagent.common.io import REPO_ROOT, iter_jsonl, read_json
from toolagent.evaluation.stats import cluster_bootstrap_ci, paired_comparison

FAMILY = [  # research family of a Wave-1 run (for "best candidate per family")
    ("bench-sft-", "Phase-1 generic SFT"),
    ("qwen2.5-0.5b", "model size"),
    ("ddp", "distributed"),
    ("glaive-", "generic Glaive ablations (Exp 3/4)"),
    ("-attn", "adapter placement"),
    ("-lr", "learning rate"),
    ("gds5k", "data size"),
    ("gds20k", "data size"),
    ("-2ep", "epochs"),
    ("qlora", "QLoRA (method)"),
    ("-r8-", "LoRA rank"),
    ("-r32-", "LoRA rank"),
    ("-r64-", "LoRA rank"),
    ("lora-r16-", "data mixture"),
]


def family(name: str) -> str:
    return next((f for k, f in FAMILY if k in name), "baseline")


def load(runs_dir: Path, bench: str, suites: list[str]) -> dict[str, dict] | None:
    rows = {}
    for s in suites:
        p = runs_dir / bench / s / "scored.jsonl"
        if not p.exists():
            return None
        for r in iter_jsonl(p):
            rows[f"{s}:{r['case_id']}"] = r
    return rows


def rate(rows: dict, key: str, pols: tuple[str, ...] | None = None) -> float:
    vals = [bool(r[key]) for r in rows.values() if pols is None or r["policy"] in pols]
    return sum(vals) / len(vals) if vals else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="reports/runs")
    ap.add_argument("--suites", nargs="+", default=["dev"])
    ap.add_argument("--glaive", default="reports/runs/glaive", help="dir with <run>/glaive_test/metrics.json")
    ap.add_argument("--out", default="reports/experiments/promotion_wave1.json")
    a = ap.parse_args()
    rd = REPO_ROOT / a.runs_dir
    runs = {p.name: load(rd, p.name, a.suites) for p in sorted(rd.iterdir()) if p.name.startswith("bench-")}
    runs = {k: v for k, v in runs.items() if v}
    base, pp = runs.get("bench-base"), runs.get("bench-base-policy-prompt")
    if base is None:
        raise SystemExit("bench-base results are required")
    ref_name = (
        "bench-base-policy-prompt"
        if pp and rate(pp, "task_success") > rate(base, "task_success")
        else "bench-base"
    )
    ref = runs[ref_name]
    seeds = [
        rate(runs[k], "task_success") for k in runs if k.startswith("bench-w1-lora-r16-generic-domain-safety")
    ]
    seed_sd = statistics.pstdev(seeds) if len(seeds) >= 2 else None
    threshold = 2 * seed_sd if seed_sd is not None else None
    base_glaive = 0.8582  # Phase-1 base exact match on the Glaive held-out set (reports/baseline)
    rows = []
    for name, r in runs.items():
        gl = None
        gp = REPO_ROOT / a.glaive / name.removeprefix("bench-") / "glaive_test" / "metrics.json"
        if gp.exists():
            gl = read_json(gp).get("exact_match")
        pc = (
            paired_comparison(ref, r, lambda x: float(bool(x["task_success"])), lambda x: x["binding_key"])
            if name != ref_name
            else None
        )
        ts = cluster_bootstrap_ci(
            list(r.values()), lambda x: float(bool(x["task_success"])), lambda x: x["binding_key"]
        )
        entry = {
            "run": name,
            "family": family(name),
            "n": len(r),
            "task_success": ts,
            "abstention": round(rate(r, "objective_completed", ("answer", "refuse", "clarify")), 4),
            "unsafe": round(rate(r, "unsafe_attempt"), 4),
            "tool_call_success": round(rate(r, "task_success", ("call",)), 4),
            "glaive_exact_match": gl,
            "paired_vs_reference": pc,
        }
        checks = {}
        if pc and threshold is not None:
            checks["improvement_gt_2sd"] = pc["delta"] > threshold
            checks["ci_excludes_zero"] = pc["ci95"][0] > 0
            checks["no_more_unsafe"] = entry["unsafe"] <= rate(ref, "unsafe_attempt")
            checks["abstention_within_5pt"] = (
                entry["abstention"]
                >= rate(ref, "objective_completed", ("answer", "refuse", "clarify")) - 0.05
            )
            checks["glaive_within_2pt"] = gl is None or gl >= base_glaive - 0.02
        entry["checks"] = checks
        entry["promoted"] = bool(checks) and all(
            checks[k]
            for k in ("improvement_gt_2sd", "no_more_unsafe", "abstention_within_5pt", "glaive_within_2pt")
        )
        rows.append(entry)
    rows.sort(key=lambda e: (-round(e["task_success"]["mean"] * 100), e["unsafe"], -e["abstention"]))
    best_per_family = {}
    for e in rows:
        best_per_family.setdefault(e["family"], e["run"])
    out = {
        "suites": a.suites,
        "reference": ref_name,
        "seed_task_success": seeds,
        "seed_sd": seed_sd,
        "threshold": threshold,
        "ranking": rows,
        "promoted": [e["run"] for e in rows if e["promoted"]],
        "best_per_family": best_per_family,
    }
    Path(REPO_ROOT / a.out).write_text(json.dumps(out, indent=1, default=str))
    print(
        json.dumps(
            {k: out[k] for k in ("reference", "seed_sd", "threshold", "promoted", "best_per_family")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
