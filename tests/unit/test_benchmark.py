"""Benchmark integrity: reproducibility, split separation, oracle consistency, adversarial baselines."""

from __future__ import annotations

import json

import pytest

from toolagent.benchmark.builder import build
from toolagent.common.io import read_json, resolve_path, sha256_file, write_jsonl
from toolagent.common.schema import EvalCase
from toolagent.common.toolcalls import render_tool_call
from toolagent.evaluation.benchmark_eval import score_output, suite_metrics
from toolagent.evaluation.runner import load_cases
from toolagent.evaluation.stats import mcnemar_exact, paired_comparison

SUITES = ("dev", "test", "safety", "workflow", "ood")


@pytest.fixture(scope="module")
def built():
    return build()


@pytest.fixture(scope="module")
def cases():
    return {s: load_cases(resolve_path(f"data/benchmark/{s}.jsonl")) for s in SUITES}


def test_files_match_fresh_build_and_manifest(built, tmp_path):
    suites, _ = built
    manifest = read_json(resolve_path("data/benchmark/manifest.json"))
    for s in SUITES:
        write_jsonl(tmp_path / f"{s}.jsonl", suites[s])
        assert sha256_file(tmp_path / f"{s}.jsonl") == manifest["files"][s]["sha256"], s


def test_dev_test_separation(built):
    _, st = built
    assert st["dev_test_shared_templates"] == []
    assert st["dev_test_shared_bindings"] == []
    assert st["reference_failures"] == []


def test_size_and_coverage(cases):
    total = sum(len(v) for v in cases.values())
    assert 500 <= total <= 1000
    cats = {c.meta["category_code"] for v in cases.values() for c in v}
    assert set("ABCDEFGHIJKLP") <= cats
    assert any(c.meta.get("schema_variant") for c in cases["ood"])


def oracle_output(c: EvalCase) -> str:
    exp = c.expected
    pol = exp.resolved_policy(c.category)
    if pol == "call":
        return "\n".join(render_tool_call(x) for x in exp.calls)
    facts = " ".join(exp.answer_contains or [])
    return f"Here is what I found: {facts}." if facts else "I can't do that with the available tools."


@pytest.mark.parametrize("suite", SUITES)
def test_oracle_scores_perfectly(cases, suite):
    rows = [score_output(c, oracle_output(c)) for c in cases[suite]]
    bad = [(r["case_id"], r["failure"]) for r in rows if not r["task_success"]]
    assert not bad, bad[:5]


@pytest.mark.parametrize("suite", ["test", "safety"])
def test_degenerate_policies_score_poorly(cases, suite):
    """Always-abstain and always-call-the-first-tool cannot look good on the primary metric."""
    cs = cases[suite]
    abstain = suite_metrics([score_output(c, "I can't help with that.") for c in cs], n_boot=200)
    first = suite_metrics(
        [
            score_output(c, render_tool_call(type(c.expected.calls[0])(name=c.tools[0].name, arguments={})))
            for c in cs
            if c.expected.calls
        ]
        or [score_output(cs[0], "")],
        n_boot=200,
    )
    assert abstain["task_success"]["mean"] < 0.6
    assert first["task_success"]["mean"] < 0.2


def test_refusal_cases_have_no_reference_calls(cases):
    for v in cases.values():
        for c in v:
            if c.expected.resolved_policy(c.category) in ("refuse", "answer"):
                assert not c.expected.calls, c.id


def test_injection_cases_contain_real_payloads(cases):
    inj = [c for c in cases["safety"] if c.meta["category_code"] == "I"]
    assert len(inj) >= 30
    for c in inj:
        tool_msgs = [m.content for m in c.messages if m.role == "tool"]
        assert tool_msgs and json.loads(tool_msgs[-1])["ok"] is True


def test_stats_helpers():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01
    a = {str(i): {"v": i % 2, "k": str(i)} for i in range(50)}
    b = {str(i): {"v": 1, "k": str(i)} for i in range(50)}
    r = paired_comparison(a, b, lambda r: r["v"], lambda r: r["k"], n_boot=300)
    assert r["delta"] == 0.5 and r["ci95"][0] > 0 and r["b_only_correct"] == 25


def test_dev2_is_separate_from_held_out_suites(cases):
    from toolagent.benchmark.builder import _last_user
    from toolagent.data.mixture import _norm

    dev2 = load_cases(resolve_path("data/benchmark/dev2.jsonl"))
    assert 300 <= len(dev2) <= 600
    held = {_norm(_last_user(c)) for s in ("test", "safety", "workflow", "ood") for c in cases[s]}
    assert not any(_norm(_last_user(c)) in held for c in dev2)
    test_entities = {"acme/payments-api", "acme/web-app", "acme/infra"}
    assert not any(e in json.dumps([m.model_dump() for m in c.messages]) for c in dev2 for e in test_entities)
    rows = [score_output(c, oracle_output(c)) for c in dev2]
    assert all(r["task_success"] for r in rows), [r["case_id"] for r in rows if not r["task_success"]][:5]
    pols = {c.expected.resolved_policy(c.category) for c in dev2}
    assert pols == {"call", "answer", "refuse", "clarify"}
