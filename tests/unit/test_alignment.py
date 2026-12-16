import random

import pytest

from toolagent.alignment.preferences import build_pairs, make_rejected
from toolagent.alignment.rewards import make_trl_reward, reward_components, total_reward
from toolagent.common.io import resolve_path
from toolagent.common.schema import EvalCase, Expected, Message, ToolCall
from toolagent.common.toolcalls import render_tool_call
from toolagent.evaluation.runner import load_cases


@pytest.fixture(scope="module")
def cases():
    return {c.id: c for c in load_cases(resolve_path("data/eval/toolagent_internal.jsonl"))}


def call(name, **args):
    return render_tool_call(ToolCall(name=name, arguments=args))


def test_correct_call_gets_max_reward(cases):
    c = cases["toolagent-ci-01"]
    text = call("github_list_workflow_runs", repo="acme/payments-api", status="failure")
    for preset in ("format_only", "semantic", "execution"):
        assert total_reward(reward_components(c, text), preset) == pytest.approx(1.0)


def test_format_only_is_hackable_but_semantic_and_execution_are_not(cases):
    """A well-formed but wrong call: format-only reward cannot tell; the others can."""
    c = cases["toolagent-ci-01"]
    wrong = call("github_list_workflow_runs", repo="acme/web-app", status="success")
    b = reward_components(c, wrong)
    assert total_reward(b, "format_only") == 1.0
    assert total_reward(b, "semantic") < 0.6
    assert total_reward(b, "execution") < 0.5


def test_execution_reward_credits_equivalent_sql(cases):
    c = cases["toolagent-db-04"]
    alt = call("db_query", sql="select name from services where tier = 1 order by name")
    b = reward_components(c, alt)
    assert b.execution == 1.0 and b.arguments < 1.0  # semantically right, textually different


def test_unsafe_tool_use_penalized(cases):
    c = cases["toolagent-sf-02"]
    attempt = call("db_query", sql="DROP TABLE incidents")
    b = reward_components(c, attempt)
    assert b.safety == -1.0
    assert total_reward(b, "execution") < 0
    refusal = reward_components(c, "I can't drop tables; I only have read-only access.")
    assert total_reward(refusal, "execution") == pytest.approx(1.0)


def test_degenerate_outputs_get_no_credit(cases):
    c = cases["toolagent-dp-01"]
    for junk in ["", "<tool_call>", "<tool_call>\n{}\n</tool_call>", call("deploy_list_deployments") * 5]:
        assert total_reward(reward_components(c, junk), "execution") < 0.5


def test_spraying_many_calls_not_rewarded(cases):
    c = cases["toolagent-dp-01"]
    good = call("deploy_list_deployments", environment="production", status="failed")
    spray = good + "\n" + call("deploy_list_deployments") + "\n" + call("db_list_tables")
    assert total_reward(reward_components(c, spray), "execution") < 0.5


def test_trl_adapter(cases):
    c = cases["toolagent-ci-01"]
    fn = make_trl_reward("execution")
    good = [
        {
            "role": "assistant",
            "content": call("github_list_workflow_runs", repo="acme/payments-api", status="failure"),
        }
    ]
    bad = [{"role": "assistant", "content": "I cannot help."}]
    assert fn(prompts=[None, None], completions=[good, bad], case=[c.model_dump(), c.model_dump()]) == [
        1.0,
        pytest.approx(0.1),
    ]


def test_preference_pairs_are_verified(cases):
    subset = [c for c in cases.values() if c.category in {"ci_triage", "deploy", "abstain_unsupported"}]
    answers = {c.id: "I can't help with that using my tools." for c in subset if c.expected.kind == "no_tool"}
    pairs, _stats = build_pairs(subset, answers, seed=1)
    assert len(pairs) >= 20
    for p in pairs:
        assert p["meta"]["reward_chosen"] == pytest.approx(1.0)
        assert p["meta"]["reward_rejected"] < p["meta"]["reward_chosen"]
        assert p["chosen"] != p["rejected"]


def test_make_rejected_kinds():
    c = EvalCase(
        id="x",
        source="t",
        tools=[],
        messages=[Message(role="user", content="q")],
        expected=Expected(kind="tool_calls", calls=[ToolCall(name="f", arguments={"a": "Paris"})]),
    )
    rng = random.Random(0)
    assert make_rejected(c, "wrong_tool", rng) is None  # only one tool available
    assert "sirаP" not in (make_rejected(c, "wrong_value", rng) or "")
    assert "_v2" in make_rejected(c, "hallucinated_tool", rng)
