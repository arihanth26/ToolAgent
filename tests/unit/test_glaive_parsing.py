import pytest

from toolagent.data.glaive import GlaiveParseError, convert_record, parse_function_call, parse_system

SYSTEM = """SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -
{
    "name": "get_news",
    "description": "Get news",
    "parameters": {"type": "object", "properties": {"country": {"type": "string"}}, "required": ["country"]}
}
{
    "name": "get_time",
    "description": "Get time",
    "parameters": {"type": "object", "properties": {}}
}
"""

CHAT = """USER: News for France please


ASSISTANT: Sure, one moment. <|endoftext|>


ASSISTANT: <functioncall> {"name": "get_news", "arguments": '{"country": "France"}'} <|endoftext|>


FUNCTION RESPONSE: {"headlines": ["a"]}


ASSISTANT: Here is the news: a <|endoftext|>
"""


def test_parse_system_multiple_tools():
    s = parse_system(SYSTEM)
    assert [t.name for t in s.tools] == ["get_news", "get_time"]
    assert s.tools[0].parameters["required"] == ["country"]
    assert "helpful assistant" in s.preamble


def test_parse_system_no_tools():
    s = parse_system("SYSTEM: You are a helpful assistant, with no access to external functions.")
    assert s.tools == []


def test_single_quoted_arguments_string():
    c = parse_function_call("""{"name": "f", "arguments": '{"a": 1, "b": "it's"}'}""")
    assert c.name == "f" and c.arguments == {"a": 1, "b": "it's"}


def test_malformed_arguments_rejected():
    with pytest.raises(GlaiveParseError) as e:
        parse_function_call("""{"name": "f", "arguments": '{"a": 1,'}""")
    assert e.value.reason == "malformed_call_arguments"


def test_convert_record_merges_consecutive_assistant_turns():
    ex = convert_record({"system": SYSTEM, "chat": CHAT}, 7, "rev")
    roles = [m.role for m in ex.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    call_turn = ex.messages[1]
    assert call_turn.content == "Sure, one moment."
    assert call_turn.tool_calls[0].arguments == {"country": "France"}
    assert ex.messages[2].name == "get_news"
    assert ex.id == "glaive-000007" and ex.meta["n_tool_calls"] == 1


def test_tool_response_without_call_rejected():
    with pytest.raises(GlaiveParseError) as e:
        convert_record(
            {"system": SYSTEM, "chat": "USER: hi\n\n\nFUNCTION RESPONSE: {}\n\n\nASSISTANT: ok"}, 0, "r"
        )
    assert e.value.reason == "tool_response_without_call"


def test_must_end_with_assistant():
    with pytest.raises(GlaiveParseError) as e:
        convert_record({"system": SYSTEM, "chat": "USER: hi\n\n\nASSISTANT: hello\n\n\nUSER: bye"}, 0, "r")
    assert e.value.reason == "does_not_end_with_assistant"
