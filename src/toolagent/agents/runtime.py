"""The agent loop: policy decides -> arguments validated -> safe tool executed -> result fed back.

Guarantees:
* Only calls parsed from the *policy's* output are executed; text inside tool outputs is never parsed
  for calls (and its control tokens are neutralized by the registry).
* Bounded: ``max_steps`` policy decisions and ``max_calls_per_step`` calls per decision.
* Recovery: invalid arguments / unknown tools come back to the policy as structured errors; an
  identical failing call repeated twice aborts the run instead of looping.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from toolagent.agents.policies import Policy
from toolagent.common.schema import Message, ToolCall
from toolagent.tools.registry import ToolRegistry

RunStatus = Literal["completed", "max_steps", "aborted_repeated_failure", "error"]


@dataclass
class ToolExecution:
    call: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AgentStep:
    index: int
    raw_output: str
    content: str
    is_model_output: bool
    parse_errors: list[str]
    executions: list[ToolExecution] = field(default_factory=list)
    latency_s: float = 0.0


@dataclass
class AgentRun:
    status: RunStatus
    final_answer: str
    steps: list[AgentStep]
    messages: list[Message]
    policy: dict[str, str]
    total_latency_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "final_answer": self.final_answer,
            "policy": self.policy,
            "total_latency_s": round(self.total_latency_s, 4),
            "steps": [
                {
                    "index": s.index,
                    "raw_output": s.raw_output,
                    "content": s.content,
                    "is_model_output": s.is_model_output,
                    "parse_errors": s.parse_errors,
                    "latency_s": round(s.latency_s, 4),
                    "executions": [{"call": e.call, "result": e.result} for e in s.executions],
                }
                for s in self.steps
            ],
            "messages": [m.model_dump(exclude_none=True) for m in self.messages],
        }


class Agent:
    def __init__(
        self, policy: Policy, registry: ToolRegistry, max_steps: int = 6, max_calls_per_step: int = 4
    ) -> None:
        self.policy = policy
        self.registry = registry
        self.max_steps = max_steps
        self.max_calls_per_step = max_calls_per_step

    def run(
        self, query: str, history: list[Message] | None = None, domains: list[str] | None = None
    ) -> AgentRun:
        t0 = time.perf_counter()
        tools = self.registry.specs(domains)
        messages: list[Message] = [*(history or []), Message(role="user", content=query)]
        steps: list[AgentStep] = []
        failures: dict[str, int] = {}
        pinfo = {"name": self.policy.name, "kind": self.policy.kind}
        for i in range(self.max_steps):
            ts = time.perf_counter()
            try:
                out = self.policy.decide(messages, tools)
            except Exception as e:  # policy/back-end failure is reported, not raised
                return AgentRun(
                    "error", f"policy error: {e}", steps, messages, pinfo, time.perf_counter() - t0
                )
            step = AgentStep(
                i,
                out.raw_text,
                out.content,
                out.is_model_output,
                out.parse_errors,
                latency_s=time.perf_counter() - ts,
            )
            steps.append(step)
            if not out.calls:
                if out.parse_errors:
                    # malformed tool-call attempt: tell the policy and let it retry
                    messages.append(Message(role="assistant", content=out.raw_text))
                    messages.append(
                        Message(
                            role="user",
                            content=f"Your tool call was malformed ({', '.join(out.parse_errors)}). Emit a valid <tool_call> JSON or answer directly.",
                        )
                    )
                    continue
                messages.append(Message(role="assistant", content=out.content))
                return AgentRun("completed", out.content, steps, messages, pinfo, time.perf_counter() - t0)
            calls = out.calls[: self.max_calls_per_step]
            messages.append(Message(role="assistant", content=out.content, tool_calls=calls))
            for call in calls:
                res = self.registry.execute(call)
                step.executions.append(ToolExecution(call.model_dump(), res.to_dict()))
                messages.append(Message(role="tool", name=call.name, content=res.to_message_content()))
                if not res.ok:
                    key = f"{call.name}:{sorted(call.arguments.items())}"
                    failures[key] = failures.get(key, 0) + 1
                    if failures[key] >= 2:
                        return AgentRun(
                            "aborted_repeated_failure",
                            f"Stopped: repeated failing call {call.name}.",
                            steps,
                            messages,
                            pinfo,
                            time.perf_counter() - t0,
                        )
        return AgentRun(
            "max_steps",
            "Stopped after reaching the step limit.",
            steps,
            messages,
            pinfo,
            time.perf_counter() - t0,
        )


def call_from_dict(d: dict[str, Any]) -> ToolCall:
    return ToolCall(name=d["name"], arguments=d.get("arguments", {}))
