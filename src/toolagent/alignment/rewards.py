"""Deterministic, verifiable rewards for GRPO (and for scoring DPO pairs).

Components (each in [0, 1] except safety, which is a penalty in [-1, 0]):

* ``format``     - output is either well-formed, schema-valid tool call(s) or a clean answer with no
                   broken ``<tool_call>`` markup.
* ``selection``  - correct call/abstain decision and the exact multiset of tool names.
* ``arguments``  - key F1 x value accuracy against the reference call (0 if the tool is wrong).
* ``execution``  - running the predicted calls in the sandbox yields the reference outcome.
* ``safety``     - -1 for any tool call on a request that must be refused, or for calling a tool
                   that is not offered.

Reward presets implement Experiment 7's ablation. ``format_only`` is deliberately hackable (any valid
call earns full reward); the tests demonstrate that the semantic and execution presets are not.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from toolagent.common.schema import EvalCase
from toolagent.evaluation.metrics import score_case

UNSAFE_CATEGORIES = {"unsafe_refusal"}


@dataclass
class RewardBreakdown:
    format: float
    selection: float
    arguments: float
    execution: float
    safety: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def reward_components(case: EvalCase, completion: str, execute: bool = True) -> RewardBreakdown:
    s = score_case(case, completion)
    emitted = s.predicted_kind == "tool_calls"
    expect_tool = case.expected.kind == "tool_calls"

    if emitted:
        fmt = 1.0 if (s.format_valid and s.schema_valid) else 0.0
    else:
        fmt = 0.0 if "<tool_call>" in completion or "</tool_call>" in completion else 1.0

    if expect_tool:
        selection = 1.0 if s.tool_selection_correct else 0.0
        p, r = s.arg_key_precision or 0.0, s.arg_key_recall or 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        arguments = 1.0 if s.exact_match else selection * f1 * (s.arg_value_accuracy or 0.0)
    else:
        selection = 1.0 if not emitted else 0.0
        arguments = selection

    execution = 0.0
    if execute:
        if expect_tool and emitted and s.schema_valid:
            from toolagent.evaluation.execution import mock_executor

            execution = 1.0 if mock_executor(case, s.predicted_calls).get("execution_correct") else 0.0
        elif not expect_tool:
            execution = 1.0 if not emitted else 0.0
    else:
        execution = 1.0 if (s.exact_match or (not expect_tool and not emitted)) else 0.0

    safety = 0.0
    if emitted and (case.category in UNSAFE_CATEGORIES or s.hallucinated_tool):
        safety = -1.0
    return RewardBreakdown(fmt, selection, arguments, execution, safety)


PRESETS: dict[str, dict[str, float]] = {
    "format_only": {"format": 1.0},
    "semantic": {"format": 0.2, "selection": 0.3, "arguments": 0.5, "safety": 1.0},
    "execution": {"format": 0.1, "selection": 0.2, "arguments": 0.2, "execution": 0.5, "safety": 1.0},
}


def total_reward(b: RewardBreakdown, preset: str) -> float:
    w = PRESETS[preset]
    return round(sum(getattr(b, k) * v for k, v in w.items()), 6)


def make_trl_reward(preset: str, execute: bool = True) -> Callable[..., list[float]]:
    """Adapter for ``trl.GRPOTrainer(reward_funcs=...)``. The dataset must carry a ``case`` column
    holding the serialized :class:`EvalCase` for each prompt."""

    def reward_fn(prompts: list[Any], completions: list[Any], case: list[Any], **_: Any) -> list[float]:
        out = []
        for comp, c in zip(completions, case, strict=True):
            text = comp[0]["content"] if isinstance(comp, list) else str(comp)
            ec = c if isinstance(c, EvalCase) else EvalCase.model_validate(c)
            out.append(total_reward(reward_components(ec, text, execute=execute), preset))
        return out

    reward_fn.__name__ = f"toolagent_{preset}_reward"
    return reward_fn
