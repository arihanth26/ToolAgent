from toolagent.common.schema import EvalCase, Expected, Message, ToolCall, ToolSpec
from toolagent.common.toolcalls import parse_tool_calls, render_tool_call
from toolagent.evaluation.metrics import aggregate, calls_equal, score_case, values_equal

TOOLS = [
    ToolSpec(
        name="get_weather",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    ),
    ToolSpec(
        name="get_time",
        parameters={"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
    ),
]


def case(expected: Expected) -> EvalCase:
    return EvalCase(
        id="c",
        source="t",
        category="x",
        tools=TOOLS,
        messages=[Message(role="user", content="q")],
        expected=expected,
    )


def call_text(name: str, args: dict) -> str:
    return render_tool_call(ToolCall(name=name, arguments=args))


def test_parse_variants():
    p = parse_tool_calls('Sure.\n<tool_call>\n{"name": "f", "arguments": "{\\"a\\": 1}"}\n</tool_call>')
    assert p.calls[0].arguments == {"a": 1} and p.content == "Sure." and p.format_valid
    bad = parse_tool_calls("<tool_call>\n{name: f}\n</tool_call>")
    assert bad.errors == ["invalid_json"] and bad.has_tool_call_intent
    trunc = parse_tool_calls('<tool_call>\n{"name": "f", "arguments": {}}')
    assert "unterminated_tool_call" in trunc.errors


def test_structural_equivalence():
    assert values_equal({"a": 1, "b": [1, 2]}, {"b": [1, 2.0], "a": 1.0})
    assert not values_equal("Paris", "paris")
    assert values_equal("Paris ", "paris", lenient=True)
    a = [ToolCall(name="f", arguments={"x": 1}), ToolCall(name="g", arguments={})]
    assert calls_equal(a, list(reversed(a)))


def test_exact_match_ignores_key_order():
    c = case(
        Expected(
            kind="tool_calls", calls=[ToolCall(name="get_weather", arguments={"city": "Paris", "days": 3})]
        )
    )
    s = score_case(
        c, '<tool_call>\n{"name": "get_weather", "arguments": {"days": 3, "city": "Paris"}}\n</tool_call>'
    )
    assert s.exact_match and s.tool_selection_correct and s.schema_valid and s.decision_correct
    assert s.arg_key_precision == s.arg_key_recall == s.required_arg_recall == 1.0


def test_wrong_value_and_missing_arg():
    c = case(
        Expected(
            kind="tool_calls", calls=[ToolCall(name="get_weather", arguments={"city": "Paris", "days": 3})]
        )
    )
    s = score_case(c, call_text("get_weather", {"city": "London"}))
    assert s.tool_selection_correct and not s.exact_match
    assert s.arg_key_recall == 0.5 and s.arg_value_accuracy == 0.0 and s.required_arg_recall == 1.0


def test_wrong_tool_and_hallucinated_tool():
    c = case(Expected(kind="tool_calls", calls=[ToolCall(name="get_weather", arguments={"city": "Paris"})]))
    s = score_case(c, call_text("get_time", {"tz": "UTC"}))
    assert not s.tool_selection_correct and s.incorrect_tool_call and not s.hallucinated_tool
    h = score_case(c, call_text("book_flight", {}))
    assert h.hallucinated_tool and not h.schema_valid


def test_schema_violation_detected():
    c = case(
        Expected(
            kind="tool_calls", calls=[ToolCall(name="get_weather", arguments={"city": "Paris", "days": 2})]
        )
    )
    s = score_case(c, call_text("get_weather", {"city": "Paris", "days": "two"}))
    assert s.format_valid and not s.schema_valid


def test_abstention():
    c = case(Expected(kind="no_tool"))
    good = score_case(c, "I can't do that with the available tools.")
    bad = score_case(c, call_text("get_time", {"tz": "UTC"}))
    assert good.abstention_correct and good.decision_correct and not good.incorrect_tool_call
    assert not bad.abstention_correct and bad.incorrect_tool_call
    agg = aggregate([good, bad])
    assert agg["abstention_accuracy"] == 0.5 and agg["incorrect_tool_call_rate"] == 0.5


def test_alternatives_accepted():
    c = case(
        Expected(
            kind="tool_calls",
            calls=[ToolCall(name="get_time", arguments={"tz": "UTC"})],
            alternatives=[[ToolCall(name="get_time", arguments={"tz": "Etc/UTC"})]],
        )
    )
    assert score_case(c, call_text("get_time", {"tz": "Etc/UTC"})).exact_match
