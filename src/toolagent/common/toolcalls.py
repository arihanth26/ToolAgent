"""Parsing model outputs into tool calls and validating arguments against JSON Schema.

The wire format is the Hermes/Qwen convention emitted by Qwen2.5/Qwen3 chat templates::

    <tool_call>
    {"name": "fn", "arguments": {"x": 1}}
    </tool_call>

Parsing is strict by design: anything that is not a well-formed call is reported as an error so that
evaluation can separate *format* failures from *selection* and *argument* failures.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from toolagent.common.schema import ToolCall, ToolSpec

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(</tool_call>|$)", re.DOTALL)


@dataclass
class ParsedOutput:
    content: str
    calls: list[ToolCall] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    n_tool_call_blocks: int = 0

    @property
    def has_tool_call_intent(self) -> bool:
        return self.n_tool_call_blocks > 0

    @property
    def format_valid(self) -> bool:
        return not self.errors


def parse_tool_calls(text: str) -> ParsedOutput:
    """Extract ``<tool_call>`` blocks. Text outside blocks is returned as ``content``."""
    calls: list[ToolCall] = []
    errors: list[str] = []
    blocks = list(TOOL_CALL_RE.finditer(text))
    for m in blocks:
        body, closer = m.group(1).strip(), m.group(2)
        if not closer:
            errors.append("unterminated_tool_call")
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            errors.append("invalid_json")
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            errors.append("missing_name")
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):  # some models emit arguments as a JSON string
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                errors.append("invalid_arguments_json")
                continue
        if not isinstance(args, dict):
            errors.append("arguments_not_object")
            continue
        calls.append(ToolCall(name=obj["name"], arguments=args))
    content = TOOL_CALL_RE.sub("", text).strip()
    return ParsedOutput(content=content, calls=calls, errors=errors, n_tool_call_blocks=len(blocks))


def render_tool_call(call: ToolCall) -> str:
    """Inverse of :func:`parse_tool_calls` for a single call (Qwen template layout)."""
    return (
        "<tool_call>\n"
        + json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False)
        + "\n</tool_call>"
    )


@lru_cache(maxsize=4096)
def _validator(schema_json: str) -> Draft202012Validator:
    schema = json.loads(schema_json)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def schema_is_valid(parameters: dict[str, Any]) -> bool:
    try:
        _validator(json.dumps(parameters, sort_keys=True))
        return True
    except (SchemaError, TypeError, ValueError):
        return False


def validate_call(call: ToolCall, tools: list[ToolSpec]) -> list[str]:
    """Return a list of validation errors (empty == valid) for a call against the available tools."""
    spec = next((t for t in tools if t.name == call.name), None)
    if spec is None:
        return [f"unknown_tool:{call.name}"]
    try:
        v = _validator(json.dumps(spec.parameters, sort_keys=True))
    except (SchemaError, TypeError, ValueError):
        return ["invalid_tool_schema"]
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in v.iter_errors(call.arguments)]


def required_args(spec: ToolSpec) -> list[str]:
    req = spec.parameters.get("required", [])
    return [r for r in req if isinstance(r, str)]
