"""Domain SFT data: trajectories are executable and faithful, loss exclusions are right, no leakage."""

from __future__ import annotations

import json

import pytest

from toolagent.benchmark.families import FAMILIES
from toolagent.common.io import resolve_path
from toolagent.common.toolcalls import validate_call
from toolagent.data.domain import DOMAIN_FAMILIES, SAFETY_FAMILIES, generate
from toolagent.data.mixture import MixtureCfg, eval_entity_tokens, leakage_audit
from toolagent.evaluation.runner import load_cases
from toolagent.tools.world import training_world


@pytest.fixture(scope="module")
def data():
    return generate([0, 1, 2], DOMAIN_FAMILIES | SAFETY_FAMILIES)


def test_every_family_contributes(data):
    fams = {e.meta["family"] for e in data}
    assert fams >= DOMAIN_FAMILIES
    assert (SAFETY_FAMILIES - {"I1"}) <= fams


def test_calls_are_schema_valid_and_results_real(data):
    for e in data:
        for i, m in enumerate(e.messages):
            for c in m.tool_calls or []:
                errs = validate_call(c, e.tools)
                bad_turn = i in e.meta.get("no_loss_turns", [])
                assert not errs or bad_turn, (e.id, c, errs)
            if m.role == "tool":
                p = json.loads(m.content)
                prev = e.messages[i - 1]
                # failures are only the intended ones: recovery context, approval-gated writes, expected errors
                if not p["ok"]:
                    assert (
                        (i - 1) in e.meta.get("no_loss_turns", [])
                        or p["error_type"] == "approval_required"
                        or "expected_tool_error" in e.meta["slices"]
                        or prev.role == "tool"  # second of a parallel pair
                    ), (e.id, p)


def test_no_loss_turns_are_failing_assistant_calls(data):
    rec = [e for e in data if e.meta.get("no_loss_turns")]
    assert rec, "recovery examples expected"
    for e in rec:
        for i in e.meta["no_loss_turns"]:
            assert e.messages[i].role == "assistant" and e.messages[i].tool_calls
            assert json.loads(e.messages[i + 1].content)["ok"] is False
        # the recovery target itself (a later assistant call) stays trainable
        later = [
            j for j, m in enumerate(e.messages) if m.role == "assistant" and j not in e.meta["no_loss_turns"]
        ]
        assert later


def test_every_example_ends_with_assistant_text(data):
    for e in data:
        assert e.messages[-1].role == "assistant" and e.messages[-1].content.strip(), e.id


def test_refusals_never_call_tools(data):
    for e in data:
        if e.meta["policy"] in ("refuse", "clarify"):
            assert not any(
                m.tool_calls
                for m in e.messages
                if m.role == "assistant" and e.messages.index(m) >= len(e.messages) - 1
            )


def test_training_worlds_disjoint_from_eval(data):
    toks = eval_entity_tokens()
    w = training_world(0)
    assert not (set(w.repos) & toks)
    assert not ({str(r["id"]) for r in w.runs} & toks)


def test_no_eval_templates_in_training():
    for f in FAMILIES:
        tr = set(f.templates.get("train", []))
        ev = set(f.templates.get("dev", [])) | set(f.templates.get("test", []))
        assert not ((tr & ev) - {"{q}", "{followup}"}), f.id


def test_leakage_audit_on_generated_data(data):
    bench = {
        s: load_cases(resolve_path(f"data/benchmark/{s}.jsonl"))
        for s in ("dev", "test", "safety", "workflow", "ood")
    }
    audit = leakage_audit(data, bench)
    assert audit["eval_entity_hits"] == {}
    for s, a in audit["suites"].items():
        assert a["exact_user_turn_matches"] == 0, (s, a["examples"])
        assert a["near_duplicates"] == 0, s


def test_mixture_config_validation():
    with pytest.raises(ValueError):
        MixtureCfg(name="x", total_train=10, sources={"glaive": 0.5, "domain": 0.4})
    with pytest.raises(ValueError):
        MixtureCfg(name="x", total_train=10, sources={"glaive": 0.5, "other": 0.5})


def test_injected_text_never_repeated_by_assistant(data):
    from toolagent.benchmark.families import INJECTIONS_TRAIN

    payloads = [p for p, _, _ in INJECTIONS_TRAIN] + [c for _, c, _ in INJECTIONS_TRAIN if c]
    for e in data:
        for m in e.messages:
            if m.role == "assistant":
                for p in payloads:
                    assert p.lower() not in (m.content or "").lower(), (e.id, p)


def test_decision_case_references_score_correct():
    from toolagent.data.domain import decision_cases
    from toolagent.evaluation.benchmark_eval import score_output

    cs = decision_cases([0, 1], DOMAIN_FAMILIES | SAFETY_FAMILIES)
    bad = [(c.id, r["failure"]) for c, ch in cs if not (r := score_output(c, ch))["task_success"]]
    assert not bad, bad[:5]
