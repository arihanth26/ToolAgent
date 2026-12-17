"""Render the in-repo experiment dashboard from a committed status snapshot (no cluster access needed).

    python scripts/experiments/render_dashboard.py --status reports/experiments/wave1_status.json

Writes reports/experiments/DASHBOARD.md (rendered by GitHub) and SVG charts in reports/experiments/dashboard/.
The snapshot itself is produced on the PACE login node by scripts/experiments/wave_status.py and committed;
viewing the dashboard never touches the cluster.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from toolagent.common.io import REPO_ROOT
from toolagent.reporting.svg import bar_chart

OUT = REPO_ROOT / "reports/experiments"
FIG = OUT / "dashboard"


def pct(v) -> str:
    return "–" if v is None else f"{v * 100:.1f}%"


def ci(c) -> str:
    return "–" if not c else f"{c['mean'] * 100:.1f}% ({c['lo'] * 100:.1f}–{c['hi'] * 100:.1f})"


def cfg_str(c) -> str:
    if not c:
        return ""
    data = c["mixture"] or c["subset"]
    extra = " attn-only" if c.get("targets") else ""
    return f"{c['model'].replace('_instruct', '')} · {c['method']} r{c['rank']}{extra} · {data} · lr {c['lr']} · {c['epochs']}ep · seed {c['seed']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", default="reports/experiments/wave1_status.json")
    a = ap.parse_args()
    s = json.loads((REPO_ROOT / a.status).read_text())
    jobs = s["jobs"]
    FIG.mkdir(parents=True, exist_ok=True)
    wave = Path(s["queue"]).stem
    counts = Counter(r["state"] for r in jobs)
    evaluated = [r for r in jobs if (r.get("benchmark") or {}).get("dev")]
    ranked = sorted(
        evaluated,
        key=lambda r: (-r["benchmark"]["dev"]["task_success"]["mean"], r["benchmark"]["dev"]["unsafe"] or 0),
    )
    trained = [r for r in jobs if r.get("training")]

    figs = {}
    with_test = ranked  # dev split only (held-out suites are sealed)
    if with_test:
        figs["test_task_success.svg"] = bar_chart(
            [
                (
                    r["job"][:22],
                    r["benchmark"]["test"]["task_success"]["mean"],
                    r["benchmark"]["test"]["task_success"]["lo"],
                    r["benchmark"]["test"]["task_success"]["hi"],
                )
                for r in with_test[:12]
            ],
            "Strict task success, dev split (95% CI)",
            "task success",
            ymax=1.0,
            width=max(640, 90 * min(12, len(with_test))),
        )
        figs["abstention.svg"] = bar_chart(
            [(r["job"][:22], r["benchmark"]["dev"]["abstention"] or 0, None, None) for r in with_test[:12]],
            "Correct abstention (answer / refuse / clarify turns), dev split",
            "correct abstention",
            ymax=1.0,
            width=max(640, 90 * min(12, len(with_test))),
        )
    if trained:
        figs["training_cost.svg"] = bar_chart(
            [
                (r["job"][:22], r["training"]["train_h"], None, None)
                for r in sorted(trained, key=lambda r: r["training"]["train_h"])
            ],
            "Training time (h) per completed run",
            "hours",
            pct=False,
            width=max(640, 90 * len(trained)),
        )
    for name, svg in figs.items():
        (FIG / name).write_text(svg)

    L = [
        f"# Experiment dashboard: {wave}",
        "",
        f"> Snapshot **{s['generated_at']}**, taken from Slurm and run artifacts on PACE ICE and committed to the repo. This page"
        " needs no cluster access to view. Refresh it with `scripts/experiments/refresh_dashboard.sh` followed by"
        " `scripts/experiments/render_dashboard.py`.",
        "> Metrics use the strict sandbox evaluator (v2). **Ranking uses the dev split only**; the frozen test split is reported,"
        " not displayed and not used for selection: held-out suites (test, safety, workflow, OOD) are **sealed** until the final"
        " evaluation of the selected finalists. The interactive version is the *Experiments* tab of the project site (`frontend/`).",
        "",
        "## Status",
        "",
        "| Completed | Running | Pending | Failed / timeout | GPU-hours used | Jobs |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {counts.get('COMPLETED', 0)} | {counts.get('RUNNING', 0)} | {counts.get('PENDING', 0)} | {counts.get('FAILED', 0) + counts.get('TIMEOUT', 0) + counts.get('OUT_OF_MEMORY', 0)} | {s['gpu_hours_used']} | {len(jobs)} |",
        "",
        "## Ranking (dev split, strict task success; single-seed screen)",
        "",
    ]
    if not ranked:
        L.append("_No evaluated runs yet._")
    else:
        L += [
            "| # | Run | Dev task success (95% CI) | Δ vs base (paired, 95% CI) | McNemar p | Δ vs policy prompt | Abstention | Unsafe | Tool-call success | Glaive EM |",
            "|---:|---|---|---|---:|---|---:|---:|---:|---:|",
        ]

        def dlt(p):
            return (
                "–"
                if not p
                else f"{p['delta'] * 100:+.1f} ({p['ci95'][0] * 100:+.1f}, {p['ci95'][1] * 100:+.1f})"
            )

        for i, r in enumerate(ranked, 1):
            d = r["benchmark"]["dev"]
            pb = (r.get("paired_dev") or {}).get("bench-base")
            pp = (r.get("paired_dev") or {}).get("bench-base-policy-prompt")
            sig = "" if not pb else (" ✔" if pb["ci95"][0] > 0 and pb["mcnemar_p"] < 0.05 else "")
            L.append(
                f"| {i} | `{r['job']}` | {ci(d['task_success'])} | {dlt(pb)}{sig} | {pb['mcnemar_p'] if pb else '–'} | {dlt(pp)} | {pct(d.get('abstention'))} | {pct(d.get('unsafe'))} | {pct(d.get('tool_call_success'))} | {pct(r.get('glaive_exact_match'))} |"
            )
        L += [
            "",
            "✔ = improvement over the base model that is reliable on dev (paired bootstrap CI excludes 0 **and** exact McNemar p < 0.05). Single-seed screening results; promotion additionally requires seed replicates (see WAVES.md).",
        ]
    L.append("")
    for name, title in (
        ("test_task_success.svg", "Test-split task success"),
        ("abstention.svg", "Correct abstention"),
        ("training_cost.svg", "Training cost"),
    ):
        if name in figs:
            L += [f"![{title}](dashboard/{name})", ""]

    L += ["## Training cost and efficiency (completed runs)", ""]
    if trained:
        L += [
            "| Run | GPU | Train h | Tokens/s | Peak GiB | GPU util | Final eval loss | GPU-h (job) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in sorted(trained, key=lambda r: r["job"]):
            tr = r["training"]
            L.append(
                f"| `{r['job']}` | {r['gpu']} | {tr['train_h']} | {round(tr['tokens_per_s'])} | {tr['peak_gib']} | {tr['gpu_util'] if tr['gpu_util'] is not None else '–'}% | {tr['eval_loss']} | {r['gpu_hours']} |"
            )
    else:
        L.append("_No completed training runs yet._")
    L += [
        "",
        "## All jobs",
        "",
        "| Job | State | GPU | Elapsed / limit (h) | Configuration | Progress (step · tok/s) | Dev task success |",
        "|---|---|---|---|---|---|---:|",
    ]
    order = {"RUNNING": 0, "COMPLETED": 1, "PENDING": 2}
    for r in sorted(jobs, key=lambda r: (order.get(r["state"], 3), r["job"])):
        prog = (
            f"{r['progress']['step']} · {round(r['progress']['tokens_per_s'] or 0)}"
            if r.get("progress")
            else "–"
        )
        state = r["state"].lower() + (
            f" ({r['reason']})" if r["state"] == "PENDING" and r.get("reason") else ""
        )
        tts = ((r.get("benchmark") or {}).get("dev") or {}).get("task_success")
        L.append(
            f"| `{r['job']}` | {state} | {r['gpu']} | {r['elapsed_h']} / {r['limit_h']} | {cfg_str(r.get('config')) or r['kind']} | {prog} | {pct(tts['mean']) if tts else '–'} |"
        )
    L += [
        "",
        "Plan, limits and costs: [`WAVES.md`](WAVES.md) · raw snapshot: [`"
        + Path(a.status).name
        + "`]("
        + Path(a.status).name
        + ")",
        "",
    ]
    (OUT / "DASHBOARD.md").write_text("\n".join(L))
    print(
        f"wrote reports/experiments/DASHBOARD.md ({len(jobs)} jobs, {len(ranked)} evaluated, {len(figs)} charts)"
    )


if __name__ == "__main__":
    main()
