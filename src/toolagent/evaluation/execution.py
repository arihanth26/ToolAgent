"""Execution-based scoring in the sandbox: does running the predicted calls produce the same outcome
as running the reference calls? This credits semantically equivalent arguments (e.g. a different
but equivalent SQL query, or an explicit default ``limit``) that strict exact match would reject.
"""

from __future__ import annotations

import json
from typing import Any

from toolagent.common.schema import EvalCase, ToolCall
from toolagent.tools.engineering import build_registry

_REGISTRY = None


def _registry() -> Any:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = build_registry("fixture")
    return _REGISTRY


def _canonical(data: Any) -> Any:
    """Order-insensitive canonical form; SQL results compare as sorted row multisets (aliases ignored)."""
    if isinstance(data, dict) and "rows" in data and "columns" in data:
        return sorted(json.dumps(r, default=str) for r in data["rows"])
    return json.loads(json.dumps(data, sort_keys=True, default=str))


def outcome(calls: list[ToolCall]) -> tuple[bool, list[Any]]:
    reg = _registry()
    results = [reg.execute(c) for c in calls]
    return all(r.ok for r in results), sorted(
        json.dumps(_canonical(r.data), sort_keys=True) for r in results if r.ok
    )


def mock_executor(case: EvalCase, predicted: list[dict[str, Any]]) -> dict[str, Any]:
    pred_calls = [ToolCall(**p) for p in predicted]
    expect_tool = case.expected.kind == "tool_calls"
    if not pred_calls:
        return {
            "execution_success": None,
            "execution_correct": False if expect_tool else None,
            "task_success": not expect_tool,
        }
    ok, pred_out = outcome(pred_calls)
    if not expect_tool:
        return {"execution_success": ok, "execution_correct": None, "task_success": False}
    golds = [case.expected.calls, *case.expected.alternatives]
    correct = ok and any(pred_out == outcome(g)[1] for g in golds)
    return {"execution_success": ok, "execution_correct": correct, "task_success": correct}
