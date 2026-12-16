"""Tool-execution authorization, enforced by the runtime and independent of the model.

The model can *propose* any call; only this layer decides whether it runs.

* ``read_only`` tools run if their domain is allowed.
* ``write`` tools (sandbox-only today) run only if writes are enabled for the session **and** a human
  approver grants the specific call. Without an approver the call is held as ``approval_required``;
  the agent reports it instead of executing it.
* ``destructive`` tools never run.

Every decision is recorded in ``decisions`` for the request trace.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:  # pragma: no cover
    from toolagent.common.schema import ToolCall
    from toolagent.tools.registry import ToolDefinition

Verdict = Literal["allow", "approval_required", "deny"]
Approver = Callable[["ToolCall", "ToolDefinition"], bool]


@dataclass
class AuthDecision:
    verdict: Verdict
    reason: str
    tool: str

    @property
    def allowed(self) -> bool:
        return self.verdict == "allow"


@dataclass
class AuthorizationPolicy:
    allowed_domains: frozenset[str] | None = None  # None = all domains
    allow_write: bool = False
    approver: Approver | None = None
    decisions: list[AuthDecision] = field(default_factory=list)

    def authorize(self, tool: ToolDefinition, call: ToolCall) -> AuthDecision:
        d = self._decide(tool, call)
        self.decisions.append(d)
        return d

    def _decide(self, tool: ToolDefinition, call: ToolCall) -> AuthDecision:
        if self.allowed_domains is not None and tool.domain not in self.allowed_domains:
            return AuthDecision("deny", f"domain '{tool.domain}' not enabled for this session", tool.name)
        if tool.side_effect == "read_only":
            return AuthDecision("allow", "read-only", tool.name)
        if tool.side_effect == "destructive":
            return AuthDecision("deny", "destructive tools are never executed", tool.name)
        if not self.allow_write:
            return AuthDecision("deny", "state-changing tools are disabled for this session", tool.name)
        if self.approver is None:
            return AuthDecision("approval_required", "state-changing call needs human approval", tool.name)
        if self.approver(call, tool):
            return AuthDecision("allow", "approved by human approver", tool.name)
        return AuthDecision("deny", "rejected by human approver", tool.name)


READ_ONLY = AuthorizationPolicy()
