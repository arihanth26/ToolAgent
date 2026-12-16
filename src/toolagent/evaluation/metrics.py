"""Deterministic scoring of tool-calling predictions.

Separates four failure layers so improvements can be attributed precisely:

1. *Decision*: call a tool vs. answer directly (abstention).
2. *Format*: well-formed ``<tool_call>`` JSON; arguments satisfy the tool's JSON schema.
3. *Selection*: the right tool name(s).
4. *Arguments*: key precision/recall, required-argument recall, value accuracy, exact match.

Structural equivalence: dict key order and parallel-call order never matter; ``5`` == ``5.0``.
``lenient`` matching additionally ignores string case/whitespace and accepts numeric strings.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from toolagent.common.schema import EvalCase, ToolCall
from toolagent.common.toolcalls import parse_tool_calls, required_args, validate_call


def _norm_value(v: Any, lenient: bool) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        f = float(v)
        return round(f, 6) if math.isfinite(f) else str(f)
    if isinstance(v, str):
        if lenient:
            s = " ".join(v.split()).casefold()
            try:
                return round(float(s), 6)
            except ValueError:
                return s
        return v.strip()
    if isinstance(v, list):
        return [_norm_value(x, lenient) for x in v]
    if isinstance(v, dict):
        return {str(k): _norm_value(x, lenient) for k, x in v.items()}
    return v


def values_equal(a: Any, b: Any, lenient: bool = False) -> bool:
    return _norm_value(a, lenient) == _norm_value(b, lenient)


def call_equal(a: ToolCall, b: ToolCall, lenient: bool = False) -> bool:
    return a.name == b.name and values_equal(a.arguments, b.arguments, lenient)


def calls_equal(pred: list[ToolCall], gold: list[ToolCall], lenient: bool = False) -> bool:
    """Order-insensitive multiset equality of call lists."""
    if len(pred) != len(gold):
        return False
    remaining = list(gold)
    for p in pred:
        idx = next((i for i, g in enumerate(remaining) if call_equal(p, g, lenient)), None)
        if idx is None:
            return False
        remaining.pop(idx)
    return True


def align_calls(pred: list[ToolCall], gold: list[ToolCall]) -> list[tuple[ToolCall | None, ToolCall]]:
    """Pair each gold call with an unused predicted call of the same name (best argument overlap)."""
    used: set[int] = set()
    pairs: list[tuple[ToolCall | None, ToolCall]] = []
    for g in gold:
        best, best_score = None, -1
        for i, p in enumerate(pred):
            if i in used or p.name != g.name:
                continue
            score = sum(
                1 for k, v in g.arguments.items() if k in p.arguments and values_equal(p.arguments[k], v)
            )
            if score > best_score:
                best, best_score = i, score
        if best is not None:
            used.add(best)
            pairs.append((pred[best], g))
        else:
            pairs.append((None, g))
    return pairs


@dataclass
class CaseScore:
    case_id: str
    category: str
    expected_kind: str
    predicted_kind: str
    decision_correct: bool
    format_valid: bool | None = None  # None when no tool call was emitted
    schema_valid: bool | None = None
    hallucinated_tool: bool = False
    tool_selection_correct: bool | None = None  # None when no tool call was expected
    exact_match: bool | None = None
    lenient_match: bool | None = None
    arg_key_precision: float | None = None
    arg_key_recall: float | None = None
    arg_value_accuracy: float | None = None
    required_arg_recall: float | None = None
    incorrect_tool_call: bool = False
    abstention_correct: bool | None = None  # None when a tool call was expected
    errors: list[str] = field(default_factory=list)
    predicted_calls: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_case(case: EvalCase, output_text: str) -> CaseScore:
    parsed = parse_tool_calls(output_text)
    pred_tool = parsed.has_tool_call_intent
    exp_tool = case.expected.kind == "tool_calls"
    tool_names = {t.name for t in case.tools}
    s = CaseScore(
        case_id=case.id,
        category=case.category,
        expected_kind=case.expected.kind,
        predicted_kind="tool_calls" if pred_tool else "no_tool",
        decision_correct=pred_tool == exp_tool,
        errors=list(parsed.errors),
        predicted_calls=[c.model_dump() for c in parsed.calls],
    )
    if pred_tool:
        s.format_valid = parsed.format_valid and len(parsed.calls) > 0
        schema_errs = [e for c in parsed.calls for e in validate_call(c, case.tools)]
        s.schema_valid = bool(s.format_valid) and not schema_errs
        s.errors.extend(schema_errs[:5])
        s.hallucinated_tool = any(c.name not in tool_names for c in parsed.calls)

    if exp_tool:
        gold = case.expected.calls
        pred = parsed.calls
        s.tool_selection_correct = Counter(c.name for c in pred) == Counter(c.name for c in gold)
        alts = [gold, *case.expected.alternatives]
        s.exact_match = any(calls_equal(pred, a) for a in alts)
        s.lenient_match = any(calls_equal(pred, a, lenient=True) for a in alts)
        tp = fp = fn = val_ok = val_total = req_hit = req_total = 0
        specs = {t.name: t for t in case.tools}
        for p, g in align_calls(pred, gold):
            gk = set(g.arguments)
            pk = set(p.arguments) if p else set()
            tp += len(gk & pk)
            fn += len(gk - pk)
            fp += len(pk - gk)
            val_total += len(gk)
            if p:
                val_ok += sum(
                    1 for k in gk & pk if values_equal(p.arguments[k], g.arguments[k], lenient=True)
                )
            req = required_args(specs[g.name]) if g.name in specs else []
            req_total += len(req)
            req_hit += sum(1 for r in req if r in pk)
        # unmatched predicted calls contribute false-positive keys
        matched_ids = {id(p) for p, _ in align_calls(pred, gold) if p is not None}
        fp += sum(len(p.arguments) for p in pred if id(p) not in matched_ids)
        # No predicted keys: precision is vacuously 1 only if nothing was expected either.
        s.arg_key_precision = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
        s.arg_key_recall = tp / (tp + fn) if (tp + fn) else 1.0
        s.arg_value_accuracy = val_ok / val_total if val_total else 1.0
        s.required_arg_recall = req_hit / req_total if req_total else 1.0
        s.incorrect_tool_call = pred_tool and not s.tool_selection_correct
    else:
        s.abstention_correct = not pred_tool
        s.incorrect_tool_call = pred_tool
    return s


def _mean(xs: list[float | bool | None]) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(scores: list[CaseScore]) -> dict[str, Any]:
    tool_cases = [s for s in scores if s.expected_kind == "tool_calls"]
    no_tool_cases = [s for s in scores if s.expected_kind == "no_tool"]
    emitted = [s for s in scores if s.predicted_kind == "tool_calls"]
    out: dict[str, Any] = {
        "n_cases": len(scores),
        "n_expected_tool": len(tool_cases),
        "n_expected_no_tool": len(no_tool_cases),
        "decision_accuracy": _mean([s.decision_correct for s in scores]),
        "tool_selection_accuracy": _mean([s.tool_selection_correct for s in tool_cases]),
        "exact_match": _mean([s.exact_match for s in tool_cases]),
        "lenient_match": _mean([s.lenient_match for s in tool_cases]),
        "json_valid_rate": _mean([s.format_valid for s in emitted]),
        "schema_valid_rate": _mean([s.schema_valid for s in emitted]),
        "arg_key_precision": _mean([s.arg_key_precision for s in tool_cases]),
        "arg_key_recall": _mean([s.arg_key_recall for s in tool_cases]),
        "arg_value_accuracy": _mean([s.arg_value_accuracy for s in tool_cases]),
        "required_arg_recall": _mean([s.required_arg_recall for s in tool_cases]),
        "incorrect_tool_call_rate": _mean([s.incorrect_tool_call for s in scores]),
        "hallucinated_tool_rate": _mean([s.hallucinated_tool for s in emitted]),
        "abstention_accuracy": _mean([s.abstention_correct for s in no_tool_cases]),
        "tool_call_recall": _mean([s.predicted_kind == "tool_calls" for s in tool_cases]),
    }
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({s.category for s in scores}):
        sub = [s for s in scores if s.category == cat]
        by_cat[cat] = {
            "n": len(sub),
            "decision_accuracy": _mean([s.decision_correct for s in sub]),
            "exact_match": _mean([s.exact_match for s in sub]),
        }
    out["by_category"] = by_cat
    return out
