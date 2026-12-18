"""vLLM rejects tool messages without tool_call_id (HTTP 400): the wire format must carry the ids."""

from toolagent.agents.policies import to_wire_messages


def test_tool_call_ids_are_paired_and_input_untouched():
    chat = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "a", "arguments": {"x": 1}}},
                {"type": "function", "function": {"name": "b", "arguments": {}}},
            ],
        },
        {"role": "tool", "content": "{}", "name": "b"},
        {"role": "tool", "content": "{}", "name": "a"},
    ]
    wire = to_wire_messages(chat)
    calls = wire[1]["tool_calls"]
    assert [c["id"] for c in calls] == ["call_1", "call_2"]
    assert wire[2]["tool_call_id"] == "call_2" and wire[3]["tool_call_id"] == "call_1"
    assert calls[0]["function"]["arguments"] == '{"x": 1}'
    assert chat[1]["tool_calls"][0]["function"]["arguments"] == {"x": 1}  # not mutated
    assert "tool_call_id" not in chat[2]


def test_every_benchmark_conversation_is_valid_on_the_wire():
    from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, with_system
    from toolagent.evaluation.runner import load_cases

    for suite in ("test", "dev", "safety", "workflow", "ood"):
        for c in load_cases(f"data/benchmark/{suite}.jsonl"):
            wire = to_wire_messages(with_system(c.messages, DEFAULT_SYSTEM_PROMPT))
            ids = {t["id"] for m in wire for t in m.get("tool_calls") or []}
            for m in wire:
                if m["role"] == "tool":
                    assert m["tool_call_id"] in ids, c.id
