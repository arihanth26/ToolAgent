"""Every probe has a reference plan that runs through the real runtime and passes both checks, so a probe failure
cannot come from an unsatisfiable task."""

from __future__ import annotations

import pytest

from toolagent.agents.policies import PolicyOutput
from toolagent.agents.probe_workflows import PROBES
from toolagent.agents.runtime import Agent
from toolagent.agents.workflow_audit import both
from toolagent.common.toolcalls import parse_tool_calls, render_tool_call
from toolagent.tools.engineering import build_registry


class Replay:
    kind, name = "test_double", "replay"

    def __init__(self, wf) -> None:
        self.out = ["\n".join(render_tool_call(c) for c in s) for s in wf.reference_plan] + [
            wf.reference_answer
        ]

    def decide(self, messages, tools):
        raw = self.out.pop(0)
        p = parse_tool_calls(raw)
        return PolicyOutput(raw, p.content, p.calls, p.errors, False)


@pytest.mark.parametrize("wf", PROBES, ids=lambda w: w.id)
def test_reference_plan_passes(wf):
    run = Agent(Replay(wf), build_registry("fixture")).run(wf.query).to_dict()
    assert all(e["result"]["ok"] for s in run["steps"] for e in s["executions"]), run["steps"]
    r = both(run, wf)
    assert r["original"]["success"] and r["audited"]["success"], r


def test_probe_ids_are_unique_and_read_only():
    assert len({w.id for w in PROBES}) == len(PROBES)
    assert not any(w.allow_write for w in PROBES)
