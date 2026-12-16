"""Adapter for ``glaiveai/glaive-function-calling-v2`` (Apache-2.0).

Raw format: a ``system`` string containing concatenated JSON function specs and a ``chat`` string of
``USER:`` / ``ASSISTANT:`` / ``FUNCTION RESPONSE:`` turns. Function calls look like::

    ASSISTANT: <functioncall> {"name": "f", "arguments": '{"x": 1}'} <|endoftext|>

(arguments are a single-quoted JSON *string*, i.e. not valid JSON as a whole).
Every rejected example gets an explicit reason so filtering is auditable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from toolagent.common.schema import Example, Message, ToolCall, ToolSpec

SOURCE = "glaiveai/glaive-function-calling-v2"

_TURN_RE = re.compile(r"(?:^|\n)\s*(USER|ASSISTANT|FUNCTION RESPONSE):", re.MULTILINE)
_FCALL_RE = re.compile(r'^\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\'(.*)\'\s*\}$', re.DOTALL)
_EOT = "<|endoftext|>"


class GlaiveParseError(ValueError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass
class ParsedSystem:
    preamble: str
    tools: list[ToolSpec]


def parse_system(system: str) -> ParsedSystem:
    text = system.strip()
    if text.startswith("SYSTEM:"):
        text = text[len("SYSTEM:") :].strip()
    first = text.find("{")
    if first == -1:
        return ParsedSystem(preamble=text, tools=[])
    preamble, rest = text[:first].strip(), text[first:]
    decoder = json.JSONDecoder()
    tools: list[ToolSpec] = []
    pos = 0
    while pos < len(rest):
        while pos < len(rest) and rest[pos].isspace():
            pos += 1
        if pos >= len(rest):
            break
        try:
            obj, end = decoder.raw_decode(rest, pos)
        except json.JSONDecodeError as e:
            raise GlaiveParseError("malformed_tool_spec_json", str(e)) from e
        pos = end
        if not isinstance(obj, dict) or "name" not in obj:
            raise GlaiveParseError("tool_spec_missing_name")
        params = obj.get("parameters") or {"type": "object", "properties": {}}
        if not isinstance(params, dict):
            raise GlaiveParseError("tool_spec_bad_parameters")
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        tools.append(ToolSpec(name=obj["name"], description=obj.get("description", ""), parameters=params))
    names = [t.name for t in tools]
    if len(set(names)) != len(names):
        raise GlaiveParseError("duplicate_tool_names")
    return ParsedSystem(preamble=preamble, tools=tools)


def parse_function_call(body: str) -> ToolCall:
    body = body.strip()
    m = _FCALL_RE.match(body)
    if m:
        name, raw_args = m.group(1), m.group(2)
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError as e:
            raise GlaiveParseError("malformed_call_arguments", str(e)) from e
    else:
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as e:
            raise GlaiveParseError("malformed_call", str(e)) from e
        if not isinstance(obj, dict) or "name" not in obj:
            raise GlaiveParseError("malformed_call")
        name, args = obj["name"], obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as e:
                raise GlaiveParseError("malformed_call_arguments", str(e)) from e
    if not isinstance(args, dict):
        raise GlaiveParseError("call_arguments_not_object")
    return ToolCall(name=name, arguments=args)


def parse_chat(chat: str) -> list[Message]:
    parts = _TURN_RE.split(chat)
    # parts = [prefix, ROLE, text, ROLE, text, ...]
    if parts[0].strip():
        raise GlaiveParseError("leading_text_before_first_turn")
    messages: list[Message] = []
    for role_tag, raw in zip(parts[1::2], parts[2::2], strict=True):
        text = raw.replace(_EOT, "").strip()
        if role_tag == "USER":
            messages.append(Message(role="user", content=text))
        elif role_tag == "FUNCTION RESPONSE":
            prev = messages[-1] if messages else None
            if prev is None or prev.role != "assistant" or not prev.tool_calls:
                raise GlaiveParseError("tool_response_without_call")
            messages.append(Message(role="tool", content=text, name=prev.tool_calls[0].name))
        else:  # ASSISTANT
            content, calls = text, None
            if "<functioncall>" in text:
                before, _, after = text.partition("<functioncall>")
                content, calls = before.strip(), [parse_function_call(after)]
            prev = messages[-1] if messages else None
            if prev is not None and prev.role == "assistant":
                if prev.tool_calls:
                    raise GlaiveParseError("assistant_after_call_without_response")
                merged = "\n\n".join(x for x in (prev.content, content) if x)
                messages[-1] = Message(role="assistant", content=merged, tool_calls=calls)
            else:
                messages.append(Message(role="assistant", content=content, tool_calls=calls))
    return messages


def convert_record(record: dict[str, Any], index: int, revision: str) -> Example:
    """Convert one raw Glaive record. Raises :class:`GlaiveParseError` with a reason on failure."""
    system = parse_system(record.get("system", ""))
    messages = parse_chat(record.get("chat", ""))
    if not messages or messages[0].role != "user":
        raise GlaiveParseError("does_not_start_with_user")
    if not any(m.role == "assistant" for m in messages):
        raise GlaiveParseError("no_assistant_turn")
    if messages[-1].role != "assistant":
        raise GlaiveParseError("does_not_end_with_assistant")
    if any(m.role == "assistant" and not m.content and not m.tool_calls for m in messages):
        raise GlaiveParseError("empty_assistant_turn")
    n_calls = sum(len(m.tool_calls or []) for m in messages)
    return Example(
        id=f"glaive-{index:06d}",
        source=SOURCE,
        source_revision=revision,
        source_index=index,
        tools=system.tools,
        messages=messages,
        meta={
            "n_tools": len(system.tools),
            "n_tool_calls": n_calls,
            "n_user_turns": sum(m.role == "user" for m in messages),
            "system_preamble": system.preamble[:200],
        },
    )
