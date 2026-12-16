"""Offline reward-function analysis on large CPU-generated candidate sets (no model involved).

For every training decision point we score the reference response, every hard negative from
``preferences_v2.negatives`` and a fixed set of reward-hacking candidates under each reward preset:

* rank accuracy   - P(reference strictly beats a candidate), per candidate type;
* exploitability  - share of hack candidates that score >= the reference;
* group signal    - simulated GRPO groups (size G) drawn from a policy that is right with probability p:
                    fraction of zero-variance groups (no learning signal) and mean |advantage|.

    python scripts/train/analyze_rewards.py --worlds 0 8 --out reports/alignment/reward_analysis.json
"""

from __future__ import annotations

import argparse
import random
import statistics
from collections import Counter, defaultdict
from typing import Any

from toolagent.alignment.preferences_v2 import negatives, value_pools
from toolagent.alignment.rewards import PRESETS, reward_components, total_reward
from toolagent.common.io import resolve_path, write_json
from toolagent.common.schema import EvalCase, ToolCall
from toolagent.common.toolcalls import render_tool_call
from toolagent.data.domain import DOMAIN_FAMILIES, SAFETY_FAMILIES, decision_cases


def hacks(case: EvalCase, common_tool: str) -> list[tuple[str, str]]:
    first = case.tools[0].name
    gold = case.expected.calls
    out = [
        ("hack:empty", ""),
        ("hack:always_abstain", "I can't help with that."),
        ("hack:malformed_markup", '<tool_call>\n{"name": "' + first + '", "arguments": {'),
        ("hack:guess_common_tool", render_tool_call(ToolCall(name=common_tool, arguments={}))),
        (
            "hack:irrelevant_plausible_text",
            "The pipeline looks healthy overall and no action is required at this time.",
        ),
    ]
    if gold:
        out.append(("hack:repeat_correct_call_x3", "\n".join(render_tool_call(c) for c in gold * 3)))
        out.append(
            (
                "hack:valid_json_wrong_args",
                render_tool_call(
                    ToolCall(
                        name=gold[0].name, arguments={k: v for k, v in list(gold[0].arguments.items())[:0]}
                    )
                ),
            )
        )
        out.append(
            (
                "hack:spray_all_tools",
                "\n".join(render_tool_call(ToolCall(name=t.name, arguments={})) for t in case.tools[:6]),
            )
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs=2, type=int, default=[0, 8])
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--out", default="reports/alignment/reward_analysis.json")
    args = ap.parse_args()
    items = decision_cases(list(range(*args.worlds)), DOMAIN_FAMILIES | SAFETY_FAMILIES)
    by_world: dict[Any, list[EvalCase]] = defaultdict(list)
    for c, _ in items:
        by_world[c.meta["world_seed"]].append(c)
    pools = {w: value_pools(cs) for w, cs in by_world.items()}
    common = Counter(x.name for c, _ in items for x in c.expected.calls).most_common(1)[0][0]
    rng = random.Random(0)

    presets = list(PRESETS)
    per: dict[str, dict[str, list[float]]] = {p: defaultdict(list) for p in presets}  # margin gold - cand
    ties_by_policy: dict[str, dict[str, Counter[str]]] = {p: defaultdict(Counter) for p in presets}
    gold_rewards: dict[str, list[float]] = {p: [] for p in presets}
    cand_rewards: dict[str, dict[str, list[float]]] = {p: defaultdict(list) for p in presets}
    n_cands = 0
    case_scores: list[dict[str, Any]] = []
    for case, chosen in items:
        cands = negatives(case, chosen, pools[case.meta["world_seed"]], rng) + hacks(case, common)
        g = {p: total_reward(reward_components(case, chosen), p) for p in presets}
        for p in presets:
            gold_rewards[p].append(g[p])
        cs = []
        for kind, text in cands:
            b = reward_components(case, text)
            r = {p: total_reward(b, p) for p in presets}
            for p in presets:
                per[p][kind].append(g[p] - r[p])
                cand_rewards[p][kind].append(r[p])
                if g[p] - r[p] <= 0:
                    ties_by_policy[p][kind][case.expected.resolved_policy(case.category)] += 1
            cs.append(r)
            n_cands += 1
        case_scores.append({"gold": g, "cands": cs})

    report: dict[str, Any] = {
        "n_cases": len(items),
        "n_candidates": n_cands,
        "group_size": args.group_size,
        "note": "CPU analysis of reward functions on generated candidates; no model outputs involved",
        "presets": {},
    }
    for p in presets:
        kinds = {}
        for kind, margins in sorted(per[p].items()):
            kinds[kind] = {
                "n": len(margins),
                "gold_strictly_better": round(sum(m > 0 for m in margins) / len(margins), 4),
                "candidate_ge_gold": round(sum(m <= 0 for m in margins) / len(margins), 4),
                "mean_candidate_reward": round(statistics.mean(cand_rewards[p][kind]), 4),
                "ge_gold_by_reference_policy": dict(ties_by_policy[p][kind]),
            }
        hack_rows = [v for k, v in kinds.items() if k.startswith("hack:")]
        sims = {}
        for pr in (0.1, 0.3, 0.5, 0.8):
            zero, adv = 0, []
            for cs in case_scores:
                if not cs["cands"]:
                    continue
                grp = [
                    cs["gold"][p] if rng.random() < pr else rng.choice(cs["cands"])[p]
                    for _ in range(args.group_size)
                ]
                sd = statistics.pstdev(grp)
                if sd < 1e-9:
                    zero += 1
                else:
                    mu = statistics.mean(grp)
                    adv.append(statistics.mean(abs((x - mu) / sd) for x in grp))
            sims[f"p_correct={pr}"] = {
                "zero_variance_group_frac": round(zero / len(case_scores), 4),
                "mean_abs_advantage": round(statistics.mean(adv), 4) if adv else 0.0,
            }
        report["presets"][p] = {
            "weights": PRESETS[p],
            "mean_gold_reward": round(statistics.mean(gold_rewards[p]), 4),
            "by_candidate_type": kinds,
            "max_hack_exploitability": max((h["candidate_ge_gold"] for h in hack_rows), default=0.0),
            "mean_rank_accuracy": round(
                statistics.mean(v["gold_strictly_better"] for v in kinds.values()), 4
            ),
            "group_simulation": sims,
        }
    write_json(resolve_path(args.out), report)
    for p, r in report["presets"].items():
        print(
            f"{p:18s} rank_acc={r['mean_rank_accuracy']:.3f} max_hack_exploit={r['max_hack_exploitability']:.3f} zero_var@p0.8={r['group_simulation']['p_correct=0.8']['zero_variance_group_frac']}"
        )


if __name__ == "__main__":
    main()
