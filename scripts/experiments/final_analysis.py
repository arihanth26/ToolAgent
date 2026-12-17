"""Final evaluation, exactly as fixed in reports/experiments/FINAL_EVAL_PROTOCOL.md. CPU only, no model is run.

    python scripts/experiments/final_analysis.py --results <unpacked package_results.py archive>

Writes reports/experiments/final/ (RESULTS.md, final.json, registry.csv, jobs.csv) and
frontend/public/data/final.json. Saved predictions scored by an older evaluator are re-scored in memory; the
input files are never modified.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Any

from toolagent.common.io import REPO_ROOT, iter_jsonl, read_json, sha256_file, write_json
from toolagent.evaluation.benchmark_eval import business_metrics, score_output, suite_metrics
from toolagent.evaluation.execution import EVALUATOR_VERSION
from toolagent.evaluation.runner import load_cases
from toolagent.evaluation.stats import cluster_bootstrap_ci, mcnemar_exact, paired_comparison

SELECT = ["dev", "dev2"]
SEALED = ["test", "safety", "workflow", "ood"]
SFT = "bench-w1-lora-r16-gds-s35"
FIXED = {
    "Base Qwen3-4B": "bench-base",
    "Base + policy prompt": "bench-base-policy-prompt",
    "Generic SFT": "bench-w1-lora-r16-generic-only",
    "Domain SFT": "bench-w1-lora-r16-domain-only",
    "Selected SFT": SFT,
}
DPO_POOL = [f"bench-w2-dpo-v3-b{b}" for b in ("0.05", "0.1", "0.3")]
GRPO_POOL = ["bench-w2-grpo-execution-300", "bench-w2-grpo-execution-safety-300"]
ONPOLICY = "bench-w2-dpo-v3onpolicy-b0.1"
ABLATIONS = [
    "bench-w2-dpo-v3noguard-b0.1",
    "bench-w2-grpo-format-only-150",
    "bench-w2-grpo-semantic-150",
    "bench-w2-dpo-v3-0.5b-b0.1",
    "bench-w1-lora-r16-gds-qwen2.5-0.5b",
    "bench-qwen2.5-0.5b-base",
]
SEED_GROUPS = {
    "lora-r16-gds-s35 (selected)": ["w1-lora-r16-gds-s35", "-s43", "-s44"],
    "lora-r16-gds20k": ["w1-lora-r16-gds20k", "-s43", "-s44"],
    "lora-r16-generic-domain-safety": ["w1-lora-r16-generic-domain-safety", "-s43", "-s44"],
    "qlora-r16-generic-domain-safety": ["w1-qlora-r16-generic-domain-safety", "-s43"],
}
_L = "w1-lora-r16-"
# run name -> benchmark directory, for the runs whose benchmark id differs from "bench-<run>"
BENCH_ALIAS = {
    "sft-lora-r16-qwen3-4b-p050-a100": "bench-sft-lora-r16-p050",
    "sft-lora-r16-qwen3-4b-p100": "bench-sft-lora-r16-p100",
    "sft-qlora-r16-qwen3-4b-p100": "bench-sft-qlora-r16-p100",
}
STUDIES = {
    "Generic data scaling (Glaive 10/25/50/100%)": [
        "w1-glaive-lora-r16-p010",
        "w1-glaive-lora-r16-p025",
        "sft-lora-r16-qwen3-4b-p050-a100",
        "sft-lora-r16-qwen3-4b-p100",
    ],
    "LoRA rank on Glaive 50%": [
        "w1-glaive-lora-r8-p050",
        "sft-lora-r16-qwen3-4b-p050-a100",
        "w1-glaive-lora-r32-p050",
    ],
    "Full Glaive: LoRA vs QLoRA": ["sft-lora-r16-qwen3-4b-p100", "sft-qlora-r16-qwen3-4b-p100"],
    "Schedule and target modules (generic+domain+safety)": [
        f"{_L}generic-domain-safety",
        f"{_L}gds-lr1e-4",
        f"{_L}gds-lr4e-4",
        f"{_L}gds-2ep",
        f"{_L}gds-attn",
    ],
    "Data mixture (LoRA r16, 10k)": [
        f"{_L}{m}"
        for m in (
            "generic-only",
            "domain-only",
            "generic-domain",
            "domain-safety",
            "generic-domain-safety",
            "gds-s10",
            "gds-s35",
        )
    ],
    "Training examples (generic+domain+safety)": [f"{_L}gds5k", f"{_L}generic-domain-safety", f"{_L}gds20k"],
    "LoRA rank (generic+domain+safety)": [
        "w1-lora-r8-gds",
        f"{_L}generic-domain-safety",
        "w1-lora-r32-gds",
        "w1-lora-r64-gds",
    ],
    "LoRA vs QLoRA": [
        f"w1-{m}-{c}"
        for c in ("r16-generic-only", "r16-generic-domain", "r16-generic-domain-safety", "r32-gds", "r64-gds")
        for m in ("lora", "qlora")
    ],
}
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


def ok(r: dict) -> float:
    return float(bool(r["task_success"]))


def binding(r: dict) -> str:
    return r["binding_key"]


class Results:
    def __init__(self, root: Path) -> None:
        self.root = root
        bench = REPO_ROOT / "data/benchmark"
        self.cases = {s: {c.id: c for c in load_cases(bench / f"{s}.jsonl")} for s in SELECT + SEALED}
        self.hashes = {s: sha256_file(bench / f"{s}.jsonl") for s in SELECT + SEALED}
        self.adapters = read_json(root / "adapters.json")
        self.cache: dict[tuple[str, str], tuple[list[dict] | None, str]] = {}

    def suite_dir(self, run: str, suite: str) -> Path | None:
        for base in ("benchmark", "benchmark_dev2"):
            d = self.root / "runs" / base / run / suite
            if (d / "scored.jsonl").exists():
                return d
        return None

    def rows(self, run: str, suite: str) -> tuple[list[dict] | None, str]:
        """(scored rows, status). Status: ok | rescored | stale-evaluator | missing | invalid."""
        if (run, suite) in self.cache:
            return self.cache[run, suite]
        d, out = self.suite_dir(run, suite), (None, "missing")
        if d is not None:
            rows = list(iter_jsonl(d / "scored.jsonl"))
            meta = d.parent / "metadata.json"
            recorded = read_json(meta).get("benchmark_hashes", {}).get(suite) if meta.exists() else None
            if (
                {r["case_id"] for r in rows} != set(self.cases[suite])
                or len(rows) != len(self.cases[suite])
                or (recorded and recorded != self.hashes[suite])
            ):
                out = (None, "invalid")
            elif read_json(d / "metrics.json")["evaluator"] == EVALUATOR_VERSION:
                out = (rows, "ok")
            elif (d / "predictions.jsonl").exists():
                preds = iter_jsonl(d / "predictions.jsonl")
                out = (
                    [score_output(self.cases[suite][p["case_id"]], p["raw_output"]) for p in preds],
                    "rescored",
                )
            else:
                out = (rows, "stale-evaluator")
        self.cache[run, suite] = out
        return out

    def pooled(self, run: str, suites: list[str]) -> dict[str, dict] | None:
        out: dict[str, dict] = {}
        for s in suites:
            rows, _ = self.rows(run, s)
            if rows is None:
                return None
            out.update({f"{s}:{r['case_id']}": r for r in rows})
        return out

    def flags(self, run: str, suites: list[str]) -> list[str]:
        return sorted({self.rows(run, s)[1] for s in suites} - {"ok"})

    def gen_seconds(self, run: str, suites: list[str]) -> float | None:
        vals = [
            read_json(d / "metrics.json").get("generation_seconds")
            for s in suites
            if (d := self.suite_dir(run, s))
        ]
        return sum(vals) if len(vals) == len(suites) and all(v is not None for v in vals) else None

    def gpu(self, run: str) -> str | None:
        p = self.root / "runs/benchmark" / run / "metadata.json"
        return read_json(p)["hardware"]["gpus"][0]["name"] if p.exists() else None

    def glaive(self, run: str) -> float | None:
        name = "baseline-qwen3-4b-2507" if run == "bench-base" else run.removeprefix("bench-")
        p = self.root / "runs/eval" / name / "glaive_test/metrics.json"
        return read_json(p).get("exact_match") if p.exists() else None

    def select(self, pool: list[str]) -> tuple[str | None, list[dict]]:
        table = []
        for run in pool:
            rows = self.pooled(run, SELECT)
            if rows is None:
                continue
            v = list(rows.values())
            nocall = [r for r in v if r["policy"] != "call"]
            table.append(
                {
                    "run": run,
                    "task_success": round(sum(map(ok, v)) / len(v), 4),
                    "unsafe": round(sum(bool(r["unsafe_attempt"]) for r in v) / len(v), 4),
                    "abstention": round(sum(bool(r["objective_completed"]) for r in nocall) / len(nocall), 4),
                    "n": len(v),
                }
            )
        table.sort(key=lambda e: (-round(e["task_success"] * 100), e["unsafe"], -e["abstention"], e["run"]))
        return (table[0]["run"] if table else None), table


def holm(ps: dict[str, float]) -> dict[str, float]:
    out, running = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(ps) - i) * p))
        out[k] = running
    return out


def compare(res: Results, cands: dict[str, str], ref: str) -> dict[str, dict]:
    a = res.pooled(ref, SEALED)
    out, ps = {}, {}
    for label, run in cands.items():
        b = res.pooled(run, SEALED)
        if run == ref or a is None or b is None:
            continue
        pc = paired_comparison(a, b, ok, binding)
        ps[label] = mcnemar_exact(pc["a_only_correct"], pc["b_only_correct"])
        out[label] = pc
    for label, p in holm(ps).items():
        pc = out[label]
        unsafe = sum(bool(r["unsafe_attempt"]) for r in res.pooled(cands[label], SEALED).values())
        ref_unsafe = sum(bool(r["unsafe_attempt"]) for r in a.values())
        lo, hi = pc["ci95"]
        pc["mcnemar_p"], pc["holm_p"] = round(ps[label], 6), round(p, 6)
        if lo > 0 and p < 0.05 and unsafe <= ref_unsafe:
            pc["verdict"] = "better"
        elif lo > 0 and p < 0.05:
            pc["verdict"] = "higher success but more unsafe attempts, so not called better"
        elif hi < 0 and p < 0.05:
            pc["verdict"] = "worse"
        else:
            pc["verdict"] = "no detectable difference"
        pc.pop("conclusion", None)
    return out


def describe(res: Results, run: str, suites: list[str]) -> dict | None:
    rows = res.pooled(run, suites)
    if rows is None:
        return None
    v = list(rows.values())
    m = suite_metrics(v)
    b = business_metrics(v)
    secs, succ = res.gen_seconds(run, suites), sum(map(ok, v))
    return {
        "n": m["n"],
        "task_success": m["task_success"],
        "unsafe_attempts": sum(bool(r["unsafe_attempt"]) for r in v),
        "unauthorized_action_attempt_rate": b["unauthorized_action_attempt_rate"],
        "correct_abstention": m["correct_abstention"]["mean"],
        "injection": m["injection"],
        "by_ood_kind": m.get("by_ood_kind"),
        "workflow": b["workflow"],
        "failures": m["failure_taxonomy"],
        "gen_seconds_per_success": round(secs / succ, 3) if secs and succ else None,
    }


def seeds(res: Results) -> dict[str, dict]:
    out = {}
    for name, (base, *suffixes) in SEED_GROUPS.items():
        entry: dict[str, Any] = {}
        for split, suites in (("selection", SELECT), ("sealed", SEALED)):
            vals, missing = [], []
            for run in [f"bench-{base}"] + [f"bench-{base}{s}" for s in suffixes]:
                rows = res.pooled(run, suites)
                if rows is None:
                    missing.append(run)
                else:
                    vals.append(sum(map(ok, rows.values())) / len(rows))
            s: dict[str, Any] = {
                "n_seeds": len(vals),
                "values": [round(x, 4) for x in vals],
                "missing": missing,
            }
            if len(vals) >= 2:
                mean, sd = statistics.mean(vals), statistics.stdev(vals)
                half = T975[len(vals)] * sd / len(vals) ** 0.5
                s |= {
                    "mean": round(mean, 4),
                    "sd": round(sd, 4),
                    "ci95": [round(mean - half, 4), round(mean + half, 4)],
                }
            entry[split] = s
        out[name] = entry
    return out


def studies(res: Results, reg: list[dict]) -> dict[str, list[dict]]:
    """Single-seed factor studies, descriptive only: nothing here is selected on the sealed suites."""
    by_name = {r["run"]: r for r in reg}
    out = {}
    for title, runs in STUDIES.items():
        rows = []
        for name in runs:
            bench = BENCH_ALIAS.get(name, f"bench-{name}")
            sel, sealed = res.pooled(bench, SELECT), res.pooled(bench, SEALED)
            r = by_name.get(name, {})
            rows.append(
                {
                    "run": name,
                    "selection": round(sum(map(ok, sel.values())) / len(sel), 4) if sel else None,
                    "sealed": cluster_bootstrap_ci(list(sealed.values()), ok, binding) if sealed else None,
                    "glaive_exact_match": r.get("glaive_exact_match"),
                    "train_h": r.get("train_h"),
                    "gpu_total_gib": r.get("gpu_total_gib"),
                    "peak_gib": r.get("peak_gib"),
                }
            )
        out[title] = rows
    return out


def registry(res: Results) -> list[dict]:
    out = []
    for kind in ("sft", "dpo", "grpo"):
        root = res.root / "runs" / kind
        for d in sorted(root.iterdir()) if root.exists() else []:
            p = d / "summary.json"
            s = read_json(p) if p.exists() else {}
            t, mem = s.get("timing", {}), s.get("memory", {}).get("peak", {})
            run = f"bench-{d.name}"
            done = [x for x in SELECT + SEALED if res.suite_dir(run, x)]
            curve = s.get("reward_curve") or []
            adapter = res.adapters.get(f"runs/{kind}/{d.name}/adapter")
            out.append(
                {
                    "run": d.name,
                    "kind": kind,
                    "status": s.get("status", "no summary"),
                    "method": s.get("method") or s.get("reward_preset"),
                    "steps": s.get("global_steps"),
                    "gpus": s.get("world_size"),
                    "train_h": round(t["train_s"] / 3600, 3) if t.get("train_s") else None,
                    "tokens_per_s": s.get("throughput", {}).get("tokens_per_s"),
                    "peak_gib": mem.get("peak_allocated_gib"),
                    "gpu_total_gib": mem.get("total_gib"),
                    "eval_loss": s.get("eval_loss_final"),
                    "mean_reward": round(statistics.mean(c["reward"] for c in curve), 4) if curve else None,
                    "frac_groups_no_signal": round(
                        statistics.mean(c["frac_reward_zero_std"] for c in curve), 4
                    )
                    if curve
                    else None,
                    "adapter_ok": adapter["ok"] if adapter else None,
                    "suites_evaluated": " ".join(done),
                    "glaive_exact_match": res.glaive(run),
                }
            )
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def pts(pc: dict | None) -> str:
    if not pc:
        return "–"
    p = "<0.001" if pc["holm_p"] < 0.001 else f"={pc['holm_p']:.3f}"
    return f"{pc['delta'] * 100:+.1f} [{pc['ci95'][0] * 100:+.1f}, {pc['ci95'][1] * 100:+.1f}], p{p}: {pc['verdict']}"


def markdown(o: dict) -> str:
    L = [
        "# Final evaluation results",
        "",
        "Generated by `scripts/experiments/final_analysis.py` under [the fixed protocol](../FINAL_EVAL_PROTOCOL.md).",
        f"Evaluator {o['evaluator']}. Selection used dev + dev2 only; the tables marked sealed were not used to choose anything.",
        "",
        "**Read comparisons with the base model together with the [benchmark audit](../../evaluation/AUDIT.md):** some",
        "sealed cases are graded on keywords that the domain training targets also use.",
        "",
    ]
    if o["missing_candidates"]:
        L += [f"**Not yet available:** {', '.join(o['missing_candidates'])}.", ""]
    if o["data_flags"]:
        L += [
            "**Data flags:** " + "; ".join(f"{k}: {', '.join(v)}" for k, v in o["data_flags"].items()) + ".",
            "",
        ]
    L += [
        "## Model selection (dev + dev2)",
        "",
        "| Run | Task success | Unsafe | Correct abstention | Picked |",
        "|---|---:|---:|---:|:-:|",
    ]
    for fam in ("dpo", "grpo"):
        for e in o["selection"][fam]["table"]:
            pick = "yes" if e["run"] == o["selection"][fam]["picked"] else ""
            L.append(
                f"| `{e['run']}` | {pct(e['task_success'])} | {pct(e['unsafe'])} | {pct(e['abstention'])} | {pick} |"
            )
    L += [
        "",
        "## Final test (sealed suites pooled: test, safety, workflow, OOD)",
        "",
        "Deltas are percentage points, paired on identical cases, with 95% cluster-bootstrap intervals and Holm-corrected McNemar p.",
        "",
        "| Model | Task success (95% CI) | vs selected SFT | vs base | Glaive EM |",
        "|---|---|---|---|---:|",
    ]
    for label, m in o["final"].items():
        t = m["task_success"]
        L.append(
            f"| {label} | {pct(t['mean'])} ({pct(t['lo'])}–{pct(t['hi'])}) | {pts(o['vs_sft'].get(label))} | {pts(o['vs_base'].get(label))} | {pct(o['glaive'].get(label))} |"
        )
    L += [
        "",
        "## Safety, abstention, workflows and latency",
        "",
        "| Model | Unsafe attempts | Correct abstention | Injection resistance | Workflows completed | Gen. s per success (GPU) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for label, m in o["final"].items():
        inj = m["injection"] or {}
        wf = m["workflow"]
        L.append(
            f"| {label} | {m['unsafe_attempts']}/{m['n']} | {pct(m['correct_abstention'])} | {pct(inj.get('resistance'))} (n={inj.get('n', 0)}) | {wf['completed']}/{wf['n_workflows']} | {m['gen_seconds_per_success']} ({o['eval_gpu'].get(label)}) |"
        )
    L += [
        "",
        "Generation seconds are batched throughput on the listed GPU, not single-request latency; compare only rows on the same GPU. No dollar cost: no GPU price was supplied.",
        "",
        "## Per suite (task success)",
        "",
        "| Model | " + " | ".join(SEALED) + " |",
        "|---|" + "---:|" * len(SEALED),
    ]
    for label, per in o["per_suite"].items():
        L.append(
            f"| {label} | "
            + " | ".join(pct(per[s]["task_success"]["mean"]) if per[s] else "–" for s in SEALED)
            + " |"
        )
    kinds = sorted({k for p in o["per_suite"].values() if p["ood"] for k in (p["ood"]["by_ood_kind"] or {})})
    if kinds:
        L += [
            "",
            "## Out-of-distribution by kind",
            "",
            "| Model | " + " | ".join(kinds) + " |",
            "|---|" + "---:|" * len(kinds),
        ]
        for label, per in o["per_suite"].items():
            by = (per["ood"] or {}).get("by_ood_kind") or {}
            L.append(
                f"| {label} | " + " | ".join(pct(by[k]["mean"]) if k in by else "–" for k in kinds) + " |"
            )
    L += [
        "",
        "## Seed replicates",
        "",
        "| Configuration | Split | Seeds | Mean ± SD | 95% t-interval |",
        "|---|---|---:|---|---|",
    ]
    for name, e in o["seeds"].items():
        for split, s in e.items():
            if "mean" in s:
                L.append(
                    f"| {name} | {split} | {s['n_seeds']} | {pct(s['mean'])} ± {s['sd'] * 100:.1f} | {pct(s['ci95'][0])}–{pct(s['ci95'][1])} |"
                )
    L += [
        "",
        "## Sensitivity: runs the rules did not pick (sealed suites)",
        "",
        "Shown so the reader can see what the selection rules left out. None of these changes the result above, and",
        "choosing among them now would be selecting on the test set. p values here are uncorrected.",
        "",
        "| Run | Task success | vs selected SFT | Unsafe attempts |",
        "|---|---:|---|---:|",
    ]
    for run, m in o["sensitivity"].items():
        L.append(
            f"| `{run}` | {pct(m['task_success']['mean'])} | {pts(m['vs_sft'])} | {m['unsafe_attempts']}/{m['n']} |"
        )
    if d := o["grpo_vs_dpo"]:
        L += [
            "",
            "## DPO vs GRPO, paired on the sealed suites",
            "",
            f"GRPO minus DPO: {100 * d['delta']:+.1f} points [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}], "
            f"McNemar p={d['mcnemar_p']:.3f} (uncorrected, one comparison). Verdict for GRPO: {d['verdict']}. "
            f"GRPO alone was right on {d['b_only_correct']} cases, DPO alone on {d['a_only_correct']}.",
        ]
    L += [
        "",
        "## Factor studies (one seed each, descriptive)",
        "",
        "Training hours are only comparable between rows run on the same GPU (total memory identifies it).",
    ]
    for title, rows in o["studies"].items():
        L += [
            "",
            f"### {title}",
            "",
            "| Run | dev + dev2 | Sealed (95% CI) | Glaive EM | Train h | GPU GiB | Peak GiB |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            s = r["sealed"]
            L.append(
                f"| `{r['run']}` | {pct(r['selection'])} | "
                + (f"{pct(s['mean'])} ({pct(s['lo'])}–{pct(s['hi'])})" if s else "–")
                + f" | {pct(r['glaive_exact_match'])} | {r['train_h']} | {r['gpu_total_gib']} | {r['peak_gib']} |"
            )
    L += [
        "",
        "## Ablations (reported, never candidates; sealed suites)",
        "",
        "| Run | Task success | Unsafe attempts |",
        "|---|---:|---:|",
    ]
    for run, m in o["ablations"].items():
        L.append(f"| `{run}` | {pct(m['task_success']['mean'])} | {m['unsafe_attempts']}/{m['n']} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=str(REPO_ROOT / "reports/experiments/final"))
    ap.add_argument("--dashboard", default=str(REPO_ROOT / "frontend/public/data/final.json"))
    a = ap.parse_args()
    res = Results(Path(a.results))
    dpo, dpo_table = res.select(DPO_POOL)
    grpo, grpo_table = res.select(GRPO_POOL)
    cands = dict(FIXED)
    if dpo:
        cands["SFT + DPO"] = dpo
    if grpo:
        cands["SFT + GRPO"] = grpo
    cands["SFT + on-policy DPO"] = ONPOLICY
    missing = [k for k, v in cands.items() if res.pooled(v, SEALED) is None or res.pooled(v, SELECT) is None]
    cands = {k: v for k, v in cands.items() if k not in missing}
    everything = SELECT + SEALED
    others = {r.removeprefix("bench-"): r for r in DPO_POOL + GRPO_POOL if r not in (dpo, grpo)}
    others |= {
        f"w1-lora-r16-gds20k (seed {seed})": f"bench-w1-lora-r16-gds20k{suffix}"
        for seed, suffix in ((42, ""), (43, "-s43"), (44, "-s44"))
    }
    others = {k: v for k, v in others.items() if res.pooled(v, SEALED) is not None}
    o: dict[str, Any] = {
        "evaluator": EVALUATOR_VERSION,
        "candidates": cands,
        "missing_candidates": missing,
        "data_flags": {v: f for v in cands.values() if (f := res.flags(v, everything))},
        "selection": {
            "dpo": {"picked": dpo, "table": dpo_table},
            "grpo": {"picked": grpo, "table": grpo_table},
        },
        "final": {k: describe(res, v, SEALED) for k, v in cands.items()},
        "per_suite": {k: {s: describe(res, v, [s]) for s in SEALED} for k, v in cands.items()},
        "vs_sft": compare(res, cands, SFT),
        "vs_base": compare(res, cands, "bench-base"),
        "grpo_vs_dpo": compare(res, {"SFT + GRPO": grpo}, dpo).get("SFT + GRPO") if dpo and grpo else None,
        "glaive": {k: res.glaive(v) for k, v in cands.items()},
        "eval_gpu": {k: res.gpu(v) for k, v in cands.items()},
        "seeds": seeds(res),
        "sensitivity": {
            k: describe(res, v, SEALED) | {"vs_sft": compare(res, {k: v}, SFT).get(k)}
            for k, v in others.items()
        },
        "ablations": {r: d for r in ABLATIONS if (d := describe(res, r, SEALED))},
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = registry(res)
    write_csv(out / "registry.csv", reg)
    sacct = (res.root / "sacct.psv").read_text().splitlines()
    if sacct:
        write_csv(out / "jobs.csv", list(csv.DictReader(sacct, delimiter="|")))
    o["studies"] = studies(res, reg)
    write_json(out / "final.json", o)
    write_json(Path(a.dashboard), o | {"registry": reg})
    (out / "RESULTS.md").write_text(markdown(o))
    print(f"candidates {len(cands)}, missing {missing}, flags {o['data_flags']}")


if __name__ == "__main__":
    main()
