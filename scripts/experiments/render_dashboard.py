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
    base = next((r for r in jobs if r["job"] == "bench-base"), None)
    base_dev = (base or {}).get("benchmark", {}) or {}
    evaluated = [r for r in jobs if (r.get("benchmark") or {}).get("dev")]
    ranked = sorted(
        evaluated,
        key=lambda r: (-r["benchmark"]["dev"]["task_success"]["mean"], r["benchmark"]["dev"]["unsafe"] or 0),
    )
    trained = [r for r in jobs if r.get("training")]

    figs = {}
    with_test = [r for r in ranked if r["benchmark"].get("test")]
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
            "Strict task success, frozen test split (95% CI), ordered by dev rank",
            "task success",
            ymax=1.0,
            width=max(640, 90 * min(12, len(with_test))),
        )
        figs["abstention.svg"] = bar_chart(
            [(r["job"][:22], r["benchmark"]["test"]["abstention"] or 0, None, None) for r in with_test[:12]],
            "Correct abstention (answer / refuse / clarify turns), test split",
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
        " never used for selection. The interactive version is the *Experiments* tab of the project site (`frontend/`).",
        "",
        "## Status",
        "",
        "| Completed | Running | Pending | Failed / timeout | GPU-hours used | Jobs |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {counts.get('COMPLETED', 0)} | {counts.get('RUNNING', 0)} | {counts.get('PENDING', 0)} | {counts.get('FAILED', 0) + counts.get('TIMEOUT', 0) + counts.get('OUT_OF_MEMORY', 0)} | {s['gpu_hours_used']} | {len(jobs)} |",
        "",
        "## Best models so far (dev-split strict task success)",
        "",
    ]
    if not ranked:
        L.append("_No evaluated runs yet._")
    else:
        L += [
            "| # | Run | Dev task success | Test task success (95% CI) | Abstention (test) | Unsafe (test) | Safety suite | Glaive EM | Beats base on dev? |",
            "|---:|---|---:|---|---:|---:|---:|---:|---|",
        ]
        bd = (base_dev.get("dev") or {}).get("task_success", {}).get("mean")
        for i, r in enumerate(ranked, 1):
            b = r["benchmark"]
            t = b.get("test") or {}
            dev = b["dev"]["task_success"]
            verdict = (
                "baseline"
                if r["job"] == "bench-base"
                else (
                    "–"
                    if bd is None
                    else (
                        "**yes** (dev CI above base)"
                        if dev["lo"] > bd
                        else ("higher, within noise" if dev["mean"] > bd else "no")
                    )
                )
            )
            L.append(
                f"| {i} | `{r['job']}` | {pct(dev['mean'])} | {ci(t.get('task_success'))} | {pct(t.get('abstention'))} | {pct(t.get('unsafe'))} | {pct((b.get('safety') or {}).get('task_success', {}).get('mean'))} | {pct(r.get('glaive_exact_match'))} | {verdict} |"
            )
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
        "| Job | State | GPU | Elapsed / limit (h) | Configuration | Progress (step · tok/s) | Test task success |",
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
        tts = ((r.get("benchmark") or {}).get("test") or {}).get("task_success")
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
