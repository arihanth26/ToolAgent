"""Turn held-out conversations into single-step decision-point evaluation cases."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from toolagent.common.schema import EvalCase, Example, Expected
from toolagent.data.split import unit_hash


def decision_points(ex: Example) -> list[EvalCase]:
    """One case per assistant turn that directly answers a user turn.

    Turns that follow a tool response (summarising tool output) are excluded: they test free-form
    generation rather than tool-use decisions.
    """
    cases: list[EvalCase] = []
    for i, m in enumerate(ex.messages):
        if m.role != "assistant" or i == 0 or ex.messages[i - 1].role != "user":
            continue
        if m.tool_calls:
            expected = Expected(kind="tool_calls", calls=m.tool_calls)
            category = "tool_call"
        else:
            expected = Expected(kind="no_tool")
            category = "abstain_with_tools" if ex.tools else "no_tools_available"
        prior_assistant = sum(1 for x in ex.messages[:i] if x.role == "assistant")
        cases.append(
            EvalCase(
                id=f"{ex.id}-t{i}",
                source=ex.source,
                category=category,
                tools=ex.tools,
                messages=ex.messages[:i],
                expected=expected,
                meta={"example_id": ex.id, "turn_index": i, "multi_turn": prior_assistant > 0},
            )
        )
    return cases


def sample_cases(
    cases: Sequence[EvalCase], n: int, mix: dict[str, float], seed: int, one_per_example: bool = True
) -> list[EvalCase]:
    """Stratified deterministic sample. At most one case per source conversation by default."""
    by_cat: dict[str, list[EvalCase]] = defaultdict(list)
    for c in sorted(cases, key=lambda c: unit_hash(seed, c.id)):
        by_cat[c.category].append(c)
    out: list[EvalCase] = []
    used: set[str] = set()
    total = sum(mix.values())
    for cat, w in mix.items():
        quota = math.floor(n * w / total)
        taken = 0
        for c in by_cat.get(cat, []):
            if taken >= quota:
                break
            ex_id = c.meta["example_id"]
            if one_per_example and ex_id in used:
                continue
            used.add(ex_id)
            out.append(c)
            taken += 1
    return sorted(out, key=lambda c: c.id)
