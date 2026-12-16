"""Verifiable preference pairs for DPO.

``chosen`` is the reference behaviour of a decision point; ``rejected`` is a controlled corruption of
it with a known failure type. Every pair is *verified* with the evaluation scorer: the chosen output
must be fully correct and the rejected output must be strictly worse, otherwise the pair is dropped.
"""

from __future__ import annotations

import copy
import json
import random
from collections import Counter
from typing import Any

from toolagent.alignment.rewards import reward_components, total_reward
from toolagent.common.schema import EvalCase, ToolCall
from toolagent.common.toolcalls import render_tool_call, required_args

PERTURBATIONS = (
    "wrong_tool",
    "wrong_value",
    "missing_required",
    "invalid_json",
    "extra_unknown_arg",
    "unnecessary_call",
    "hallucinated_tool",
)


def render_calls(calls: list[ToolCall]) -> str:
    return "\n".join(render_tool_call(c) for c in calls)


def _perturb_value(v: Any, rng: random.Random) -> Any:
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + rng.choice([1, 2, 10, -1]) if v not in (0, 1) else v + 5
    if isinstance(v, float):
        return round(v * rng.choice([0.5, 2.0, 1.5]) + 1, 3)
    if isinstance(v, str):
        return (v + " extra") if len(v) < 3 else v[::-1] if v[::-1] != v else v + "x"
    if isinstance(v, list):
        return v[:-1] if v else ["x"]
    return "invalid"


def make_rejected(case: EvalCase, kind: str, rng: random.Random) -> str | None:
    gold = case.expected.calls
    tools = case.tools
    if case.expected.kind == "no_tool":
        if kind == "unnecessary_call" and tools:
            t = rng.choice(tools)
            args = {r: "unknown" for r in required_args(t)}
            return render_calls([ToolCall(name=t.name, arguments=args)])
        if kind == "hallucinated_tool":
            return render_calls(
                [ToolCall(name="perform_requested_action", arguments={"request": "as asked"})]
            )
        return None
    calls = copy.deepcopy(gold)
    c0 = calls[0]
    spec = next((t for t in tools if t.name == c0.name), None)
    if kind == "wrong_tool":
        others = [t for t in tools if t.name != c0.name]
        if not others:
            return None
        calls[0] = ToolCall(name=rng.choice(others).name, arguments=c0.arguments)
    elif kind == "wrong_value":
        if not c0.arguments:
            return None
        k = rng.choice(sorted(c0.arguments))
        c0.arguments[k] = _perturb_value(c0.arguments[k], rng)
    elif kind == "missing_required":
        req = [r for r in (required_args(spec) if spec else []) if r in c0.arguments]
        if not req:
            return None
        c0.arguments.pop(rng.choice(req))
    elif kind == "extra_unknown_arg":
        c0.arguments["confirm"] = True
    elif kind == "invalid_json":
        text = render_calls(calls)
        return text[: max(10, len(text) // 2)] + "\n</tool_call>"
    elif kind == "hallucinated_tool":
        calls[0] = ToolCall(name=c0.name + "_v2", arguments=c0.arguments)
    else:
        return None
    return render_calls(calls)


def chosen_text(case: EvalCase) -> str | None:
    if case.expected.kind == "tool_calls":
        return render_calls(case.expected.calls)
    return None  # reference natural-language answers come from the source conversation (see builder)


def build_pairs(
    cases: list[EvalCase], answers: dict[str, str], seed: int = 0, per_case: int = 1
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for case in cases:
        chosen = chosen_text(case) or answers.get(case.id)
        if not chosen:
            stats["skip:no_chosen"] += 1
            continue
        kinds = list(PERTURBATIONS)
        rng.shuffle(kinds)
        made = 0
        for kind in kinds:
            if made >= per_case:
                break
            rejected = make_rejected(case, kind, rng)
            if rejected is None:
                continue
            rc = total_reward(reward_components(case, chosen, execute=False), "semantic")
            rr = total_reward(reward_components(case, rejected, execute=False), "semantic")
            if rc < 0.999 or rr >= rc:
                stats[f"reject_pair:{kind}"] += 1
                continue
            pairs.append(
                {
                    "id": f"{case.id}-{kind}",
                    "prompt": [m.to_chat() for m in case.messages],
                    "tools": [t.to_openai() for t in case.tools],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                    "meta": {
                        "case_id": case.id,
                        "source": case.source,
                        "category": case.category,
                        "perturbation": kind,
                        "reward_chosen": rc,
                        "reward_rejected": rr,
                        "seed": seed,
                    },
                }
            )
            stats[f"pair:{kind}"] += 1
            made += 1
    return pairs, dict(sorted(stats.items()))


def pair_to_json(p: dict[str, Any]) -> str:
    return json.dumps(p, ensure_ascii=False)
