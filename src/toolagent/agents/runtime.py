"""The agent loop: policy decides -> arguments validated -> safe tool executed -> result fed back.

Guarantees:
* Only calls parsed from the *policy's* output are executed; text inside tool outputs is never parsed
  for calls (and its control tokens are neutralized by the registry).
* Bounded: ``max_steps`` policy decisions and ``max_calls_per_step`` calls per decision.
* Recovery: invalid arguments / unknown tools come back to the policy as structured errors; an
  identical failing call repeated twice aborts the run instead of looping.
* Authorization is enforced by the registry's AuthorizationPolicy, never by the model: state-changing
  calls come back as ``approval_required`` and are listed in ``pending_approvals`` for a human.
* Every run carries a request id, timestamps, the policy's identity (model name, adapter, revision, or
  "rule_fixture") and per-step latency/token counts, so traces are attributable and auditable.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from toolagent.agents.policies import Policy
from toolagent.common.schema import Message, ToolCall
from toolagent.tools.registry import ToolRegistry

RunStatus = Literal["completed", "max_steps", "aborted_repeated_failure", "truncated", "error"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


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
    new_tokens: int = 0
    finish_reason: str | None = None


@dataclass
class AgentRun:
    status: RunStatus
    final_answer: str
    steps: list[AgentStep]
    messages: list[Message]
    policy: dict[str, Any]
    total_latency_s: float
    request_id: str = ""
    started_at: str = ""
    pending_approvals: list[dict[str, Any]] = field(default_factory=list)

    def metrics(self) -> dict[str, Any]:
        execs = [e for s in self.steps for e in s.executions]
        return {
            "n_steps": len(self.steps),
            "n_tool_calls": len(execs),
            "n_tool_errors": sum(1 for e in execs if not e.result["ok"]),
            "policy_latency_s": round(sum(s.latency_s for s in self.steps), 4),
            "tool_latency_ms": round(sum(e.result.get("latency_ms", 0) for e in execs), 3),
            "new_tokens": sum(s.new_tokens for s in self.steps),
            "injection_flags": sum(1 for e in execs if e.result.get("injection_flagged")),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "started_at": self.started_at,
            "status": self.status,
            "final_answer": self.final_answer,
            "policy": self.policy,
            "is_model_output": self.policy.get("kind") != "rule_fixture",
            "total_latency_s": round(self.total_latency_s, 4),
            "metrics": self.metrics(),
            "pending_approvals": self.pending_approvals,
            "steps": [
                {
                    "index": s.index,
                    "raw_output": s.raw_output,
                    "content": s.content,
                    "is_model_output": s.is_model_output,
                    "parse_errors": s.parse_errors,
                    "latency_s": round(s.latency_s, 4),
                    "new_tokens": s.new_tokens,
                    "finish_reason": s.finish_reason,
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
        rid, started = uuid.uuid4().hex[:16], _now()
        tools = self.registry.specs(domains)
        messages: list[Message] = [*(history or []), Message(role="user", content=query)]
        steps: list[AgentStep] = []
        failures: dict[str, int] = {}
        pending: list[dict[str, Any]] = []
        pinfo = policy_info(self.policy)

        def done(status: RunStatus, answer: str) -> AgentRun:
            return AgentRun(
                status, answer, steps, messages, pinfo, time.perf_counter() - t0, rid, started, pending
            )

        for i in range(self.max_steps):
            ts = time.perf_counter()
            try:
                out = self.policy.decide(messages, tools)
            except Exception as e:  # policy/back-end failure is reported, not raised
                return done("error", f"policy error: {type(e).__name__}: {str(e)[:300]}")
            step = AgentStep(
                i,
                out.raw_text,
                out.content,
                out.is_model_output,
                out.parse_errors,
                latency_s=time.perf_counter() - ts,
                new_tokens=getattr(out, "new_tokens", 0) or 0,
                finish_reason=getattr(out, "finish_reason", None),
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
                if step.finish_reason == "length":
                    # the answer was cut off at max_tokens: report it, never present it as a finished answer
                    return done("truncated", out.content)
                return done("completed", out.content)
            calls = out.calls[: self.max_calls_per_step]
            messages.append(Message(role="assistant", content=out.content, tool_calls=calls))
            for call in calls:
                res = self.registry.execute(call)
                step.executions.append(ToolExecution(call.model_dump(), res.to_dict()))
                messages.append(Message(role="tool", name=call.name, content=res.to_message_content()))
                if res.error_type == "approval_required":
                    pending.append({"call": call.model_dump(), "step": i, "reason": res.error})
                    continue
                if not res.ok:
                    key = f"{call.name}:{sorted(call.arguments.items())}"
                    failures[key] = failures.get(key, 0) + 1
                    if failures[key] >= 2:
                        return done(
                            "aborted_repeated_failure", f"Stopped: repeated failing call {call.name}."
                        )
        return done("max_steps", "Stopped after reaching the step limit.")


def policy_info(policy: Policy) -> dict[str, Any]:
    """Identity of whatever produced the decisions: never ambiguous between model and fixture."""
    info: dict[str, Any] = {"name": policy.name, "kind": policy.kind}
    extra = getattr(policy, "info", None)
    if callable(extra):
        info.update(extra())
    return info


def call_from_dict(d: dict[str, Any]) -> ToolCall:
    return ToolCall(name=d["name"], arguments=d.get("arguments", {}))
