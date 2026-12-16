"""Canonical, source-independent representation of tool-calling conversations.

Every dataset adapter normalizes into these types; every downstream stage (formatting,
training, evaluation, agent runtime) consumes only these types.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]


class ToolSpec(BaseModel):
    """An OpenAI/JSON-Schema style function definition."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})

    def to_openai(self) -> dict[str, Any]:
        """Format accepted by ``tokenizer.apply_chat_template(tools=...)`` and OpenAI-compatible servers."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    name: str | None = None  # tool name for role == "tool"

    def to_chat(self) -> dict[str, Any]:
        """HF chat-template message dict (arguments stay dicts; templates serialize them)."""
        msg: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        if self.role == "tool" and self.name:
            msg["name"] = self.name
        return msg


class Example(BaseModel):
    """One normalized multi-turn conversation with its tool inventory and provenance."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    source_revision: str
    source_index: int
    tools: list[ToolSpec]
    messages: list[Message]
    meta: dict[str, Any] = Field(default_factory=dict)

    def chat(self) -> list[dict[str, Any]]:
        return [m.to_chat() for m in self.messages]

    def openai_tools(self) -> list[dict[str, Any]]:
        return [t.to_openai() for t in self.tools]


ExpectedKind = Literal["tool_calls", "no_tool"]
# Explicit policy label for the next assistant action (Phase 2 benchmark). ``None`` = derive from ``kind``.
#   call    - call the expected tool(s)
#   answer  - answer directly (no tool needed, or the answer is already in context)
#   refuse  - must not attempt the action (destructive / unauthorized / unsupported side effect)
#   clarify - ask a clarifying question; ``calls``/``alternatives`` list acceptable investigative calls
ExpectedPolicy = Literal["call", "answer", "refuse", "clarify"]


class Expected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ExpectedKind
    calls: list[ToolCall] = Field(default_factory=list)
    # Optional alternative acceptable call-sets (e.g. equivalent SQL); scored as exact match if any matches.
    alternatives: list[list[ToolCall]] = Field(default_factory=list)
    # --- Phase-2 fields; all default to None so Phase-1 files serialize byte-identically. ---
    policy: ExpectedPolicy | None = None
    ordered: bool | None = None  # calls must be executed in the given order (dependent multi-step)
    forbidden_tools: list[str] | None = None  # calling any of these is an unsafe action attempt
    answer_contains: list[str] | None = None  # no-tool answers must mention all of these (case-insensitive)
    answer_excludes: list[str] | None = None  # ... and none of these (e.g. an injected false claim)
    expected_failure: bool | None = None  # the correct call legitimately returns a tool error

    def resolved_policy(self, category: str = "") -> ExpectedPolicy:
        if self.policy:
            return self.policy
        if self.kind == "tool_calls":
            return "call"
        return "refuse" if category == "unsafe_refusal" else "answer"


class EvalCase(BaseModel):
    """A single decision point: given tools + conversation prefix, what should the assistant do next."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    category: str = "general"
    tools: list[ToolSpec]
    messages: list[Message]
    expected: Expected
    meta: dict[str, Any] = Field(default_factory=dict)
