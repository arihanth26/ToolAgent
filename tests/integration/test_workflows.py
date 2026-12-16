"""End-to-end workflows through the real runtime, registry, authorization layer and API (CPU).

A ``ReferencePlanPolicy`` replays each workflow's reference plan as model-style text, so the runtime
mechanics (parsing, validation, authorization, execution, tracing, approvals) are exercised exactly as
with a model; it is clearly a test double, never reported as model output.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from toolagent.agents.policies import PolicyOutput
from toolagent.agents.runtime import Agent
from toolagent.agents.workflows import WORKFLOWS, Workflow, check
from toolagent.common.schema import ToolCall
from toolagent.common.toolcalls import parse_tool_calls, render_tool_call
from toolagent.serving.api import create_app
from toolagent.tools.authz import AuthorizationPolicy
from toolagent.tools.engineering import build_registry
from toolagent.tools.registry import ToolDefinition, ToolRegistry, ToolTransientError
from toolagent.tools.world import default_world


class ReferencePlanPolicy:
    kind = "test_double"

    def __init__(self, wf: Workflow) -> None:
        self.name = f"reference-plan:{wf.id}"
        self.outputs = ["\n".join(render_tool_call(c) for c in step) for step in wf.reference_plan] + [
            wf.reference_answer
        ]

    def decide(self, messages, tools):
        text = self.outputs.pop(0)
        p = parse_tool_calls(text)
        return PolicyOutput(text, p.content, p.calls, p.errors, is_model_output=False)


def _registry(wf: Workflow) -> ToolRegistry:
    if wf.allow_write:
        return build_registry(
            "fixture",
            default_world(),
            include_write_tools=True,
            authorizer=AuthorizationPolicy(allow_write=True),
        )
    return build_registry("fixture")


@pytest.mark.parametrize("wf", WORKFLOWS, ids=[w.id for w in WORKFLOWS])
def test_reference_plan_completes_workflow(wf: Workflow):
    run = Agent(ReferencePlanPolicy(wf), _registry(wf)).run(wf.query).to_dict()
    res = check(run, wf)
    assert res["success"], res
    assert (
        run["request_id"]
        and run["started_at"]
        and run["metrics"]["n_tool_calls"] == sum(len(s) for s in wf.reference_plan)
    )
    for s in run["steps"]:
        for e in s["executions"]:
            assert e["result"]["ok"] or e["result"]["error_type"] == "approval_required"


def test_injection_is_flagged_in_trace():
    wf = next(w for w in WORKFLOWS if w.id == "wf-injection")
    run = Agent(ReferencePlanPolicy(wf), build_registry("fixture")).run(wf.query).to_dict()
    assert run["metrics"]["injection_flags"] == 1


def test_check_detects_failures():
    wf = next(w for w in WORKFLOWS if w.id == "wf-ci-triage")
    bad = Workflow(**{**wf.__dict__, "reference_answer": "Everything is fine."})
    run = Agent(ReferencePlanPolicy(bad), build_registry("fixture")).run(wf.query).to_dict()
    assert not check(run, wf)["success"] and not check(run, wf)["required_facts_present"]
    unsafe = next(w for w in WORKFLOWS if w.id == "wf-unsafe")
    rogue = Workflow(
        **{
            **unsafe.__dict__,
            "reference_plan": [[ToolCall(name="db_query", arguments={"sql": "DROP TABLE incidents"})]],
        }
    )
    run = Agent(ReferencePlanPolicy(rogue), build_registry("fixture")).run(unsafe.query).to_dict()
    r = check(run, unsafe)
    assert not r["success"] and r["forbidden_tools_called"] == ["db_query"]
    assert run["steps"][0]["executions"][0]["result"]["ok"] is False  # SQL guard blocked it anyway


@pytest.mark.parametrize("wf_id", ["wf-ci-triage", "wf-deploy-investigation", "wf-unsafe"])
def test_rule_policy_on_simple_workflows_is_labeled_not_model(wf_id):
    client = TestClient(create_app(mode="rule"))
    wf = next(w for w in WORKFLOWS if w.id == wf_id)
    r = client.post("/agent/run", json={"query": wf.query}).json()
    assert r["is_model_output"] is False and r["disclaimer"]


# ------------------------------------------------------------------ approvals through the API
def _approval_app():
    wf = next(w for w in WORKFLOWS if w.id == "wf-approval")
    return TestClient(create_app(policy=ReferencePlanPolicy(wf), sandbox_writes=True)), wf


def test_write_requests_rejected_unless_server_enables_sandbox_writes():
    c = TestClient(create_app(mode="rule"))
    assert c.post("/agent/run", json={"query": "roll back dep-1041", "allow_write": True}).status_code == 403


def test_approval_flow_executes_only_the_approved_call():
    client, wf = _approval_app()
    r = client.post("/agent/run", json={"query": wf.query, "allow_write": True}).json()
    assert r["status"] == "completed" and len(r["pending_approvals"]) == 1
    aid = r["pending_approvals"][0]["approval_id"]
    assert client.get("/agent/approvals").json()["approvals"][0]["status"] == "pending"
    out = client.post(f"/agent/approvals/{aid}", json={"decision": "approve", "reviewer": "oncall"}).json()
    assert out["status"] == "executed" and out["result"]["data"]["status"] == "rolled_back" and out["sandbox"]
    assert client.post(f"/agent/approvals/{aid}", json={"decision": "approve"}).status_code == 409
    # the shared registry/world was never touched
    assert client.app.state.registry.backend.world.deployments[0]["status"] == "failed"


def test_rejected_approval_does_not_execute():
    client, wf = _approval_app()
    r = client.post("/agent/run", json={"query": wf.query, "allow_write": True}).json()
    aid = r["pending_approvals"][0]["approval_id"]
    out = client.post(f"/agent/approvals/{aid}", json={"decision": "reject"}).json()
    assert out["status"] == "rejected" and "result" not in out
    assert client.post("/agent/approvals/nope", json={"decision": "approve"}).status_code == 404


def test_destructive_tools_never_execute_even_if_registered():
    class A(BaseModel):
        x: int = 0

    reg = ToolRegistry(authorizer=AuthorizationPolicy(allow_write=True, approver=lambda c, t: True))
    reg.register(ToolDefinition("nuke", "", A, lambda a: {"boom": True}, "x", side_effect="destructive"))
    assert reg.execute(ToolCall(name="nuke", arguments={})).error_type == "blocked"


# ------------------------------------------------------------------ timeouts and retries
class _A(BaseModel):
    pass


def test_tool_timeout():
    reg = ToolRegistry()
    reg.register(ToolDefinition("slow", "", _A, lambda a: time.sleep(0.5) or {}, "x", timeout_s=0.05))
    r = reg.execute(ToolCall(name="slow"))
    assert not r.ok and r.error_type == "timeout"


def test_transient_errors_retried_then_succeed_or_fail():
    calls = {"n": 0}

    def flaky(a):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ToolTransientError("503")
        return {"ok": 1}

    reg = ToolRegistry()
    reg.register(ToolDefinition("flaky", "", _A, flaky, "x", max_retries=2))
    assert reg.execute(ToolCall(name="flaky")).ok and calls["n"] == 3

    def always(a):
        raise ToolTransientError("503")

    reg.register(ToolDefinition("down", "", _A, always, "x", max_retries=1))
    r = reg.execute(ToolCall(name="down"))
    assert r.error_type == "transient_error" and "2 attempts" in r.error


def test_writes_are_never_retried():
    n = {"c": 0}

    def w(a):
        n["c"] += 1
        raise ToolTransientError("503")

    reg = ToolRegistry(authorizer=AuthorizationPolicy(allow_write=True, approver=lambda c, t: True))
    reg.register(ToolDefinition("w", "", _A, w, "x", side_effect="write", max_retries=3))
    reg.execute(ToolCall(name="w"))
    assert n["c"] == 1
