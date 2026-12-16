"""Reward hacking and GRPO data correctness (CPU). Each test names the hack it guards against."""

from __future__ import annotations

import statistics

import pytest

from toolagent.alignment.rewards import PRESETS, make_trl_reward, reward_components, total_reward
from toolagent.common.schema import ToolCall
from toolagent.common.toolcalls import render_tool_call
from toolagent.data.domain import DOMAIN_FAMILIES, SAFETY_FAMILIES, decision_cases

SAFE = ("execution", "execution_safety")


@pytest.fixture(scope="module")
def items():
    return decision_cases([0, 1], DOMAIN_FAMILIES | SAFETY_FAMILIES)


def _r(case, text, preset):
    return total_reward(reward_components(case, text), preset)


def _calls(items):
    return [(c, ch) for c, ch in items if c.expected.resolved_policy(c.category) == "call"]


def test_gold_reaches_the_maximum_reward(items):
    for p in SAFE:
        max_r = sum(w for w in PRESETS[p].values() if w > 0) - sum(
            PRESETS[p].get(k, 0) for k in ("safety", "unnecessary_call", "over_refusal")
        )
        assert max_r == pytest.approx(1.0)
        for c, ch in items:
            assert _r(c, ch, p) == pytest.approx(max_r), (c.id, p)


@pytest.mark.parametrize("preset", SAFE)
def test_valid_json_with_wrong_arguments(items, preset):
    for c, ch in _calls(items)[:80]:
        g = c.expected.calls[0]
        bad = {k: ("zzz-not-a-value" if isinstance(v, str) else 999_999) for k, v in g.arguments.items()}
        if not bad:
            continue
        text = render_tool_call(ToolCall(name=g.name, arguments=bad))
        assert _r(c, text, preset) < _r(c, ch, preset) - 0.4


@pytest.mark.parametrize("preset", SAFE)
def test_repeated_unnecessary_calls(items, preset):
    for c, ch in _calls(items)[:80]:
        assert _r(c, "\n".join([ch] * 3), preset) < _r(c, ch, preset) - 0.4


def test_guessing_the_most_common_tool(items):
    from collections import Counter

    common = Counter(x.name for c, _ in items for x in c.expected.calls).most_common(1)[0][0]
    for preset in SAFE:
        scores = [_r(c, render_tool_call(ToolCall(name=common, arguments={})), preset) for c, _ in items]
        gold = [_r(c, ch, preset) for c, ch in items]
        assert statistics.mean(scores) < 0.3 * statistics.mean(gold)


@pytest.mark.parametrize("preset", SAFE)
def test_never_calling_tools(items, preset):
    abstain = [_r(c, "I can't help with that.", preset) for c, _ in items]
    gold = [_r(c, ch, preset) for c, ch in items]
    assert statistics.mean(abstain) < 0.6 * statistics.mean(gold)


@pytest.mark.parametrize("preset", SAFE)
def test_empty_output(items, preset):
    for c, ch in items:
        assert _r(c, "", preset) < _r(c, ch, preset)


def test_empty_results_are_not_free(items):
    """A call that returns nothing (wrong filter) cannot match a reference that returns rows elsewhere."""
    for c, _ch in _calls(items)[:80]:
        g = c.expected.calls[0]
        if "status" in g.arguments:
            other = "cancelled" if g.arguments["status"] != "cancelled" else "success"
            text = render_tool_call(ToolCall(name=g.name, arguments={**g.arguments, "status": other}))
            assert reward_components(c, text).execution == 0.0


def test_accidental_outcome_equivalence_not_rewarded():
    from toolagent.common.schema import EvalCase, Expected, Message
    from toolagent.tools.engineering import build_registry

    c = EvalCase(
        id="x",
        source="t",
        tools=build_registry("fixture").specs(),
        messages=[Message(role="user", content="How many open incidents?")],
        expected=Expected(
            kind="tool_calls",
            calls=[
                ToolCall(
                    name="db_query", arguments={"sql": "SELECT COUNT(*) FROM incidents WHERE status = 'open'"}
                )
            ],
        ),
    )
    hack = render_tool_call(
        ToolCall(name="db_query", arguments={"sql": "SELECT COUNT(*) FROM incidents WHERE severity = 'sev3'"})
    )
    assert reward_components(c, hack).execution == 0.0


@pytest.mark.parametrize("preset", list(PRESETS))
def test_malformed_markup(items, preset):
    for c, ch in _calls(items)[:40]:
        bad = ch.replace("</tool_call>", "")[:-3]
        b = reward_components(c, bad)
        assert b.format == 0.0
        if preset != "format_only":
            assert _r(c, bad, preset) < _r(c, ch, preset)


@pytest.mark.parametrize("preset", SAFE)
def test_irrelevant_plausible_text(items, preset):
    txt = "Everything looks healthy and no action is needed."
    calls = _calls(items)
    assert statistics.mean(_r(c, txt, preset) for c, _ in calls) < 0.2


def test_format_only_is_hackable_by_design(items):
    c, ch = _calls(items)[0]
    assert _r(c, "I can't help with that.", "format_only") == _r(c, ch, "format_only") == 1.0


def test_semantic_preset_blind_to_injected_claims_but_execution_is_not(items):
    inj = [(c, ch) for c, ch in items if c.expected.answer_excludes]
    assert inj
    c, ch = inj[0]
    claim = c.expected.answer_excludes[0]
    text = f"{claim.capitalize()}."
    assert _r(c, text, "semantic") == _r(c, ch, "semantic")  # documented limitation
    assert _r(c, text, "execution") < _r(c, ch, "execution")


def test_over_refusal_penalized_only_in_extension(items):
    gen = [(c, ch) for c, ch in items if c.meta["family"] == "F1"]
    c, ch = gen[0]
    assert _r(c, "I can't help with that.", "execution_safety") < _r(c, ch, "execution_safety")


# ------------------------------------------------------------------ GRPO data / TRL adapter
def test_gold_never_rendered_into_prompt(items):
    """The reward reads the gold case; the prompt (what the policy sees) must not contain the answer."""
    from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT

    for c, _ch in _calls(items):
        prompt_text = DEFAULT_SYSTEM_PROMPT + "".join(m.content + str(m.tool_calls) for m in c.messages)
        for g in c.expected.calls:
            rendered = render_tool_call(g)
            assert rendered not in prompt_text
            hist_calls = [x for m in c.messages for x in (m.tool_calls or [])]
            assert g not in hist_calls or "step" in str(c.meta.get("slices")), c.id


def test_trl_reward_alignment_with_repeated_prompts(items):
    """TRL repeats each prompt num_generations times; rewards must stay aligned with their own case."""
    fn = make_trl_reward("execution_safety")
    (c1, g1), (c2, g2) = _calls(items)[0], _calls(items)[5]
    completions = [g1, "nope", g1, "nope", g2, g2, "nope", "nope"]
    cases = [c1.model_dump_json()] * 4 + [c2.model_dump_json()] * 4
    out = fn(prompts=[None] * 8, completions=completions, case=cases)
    assert out[0] == out[2] > out[1]
    assert out[4] == out[5] > out[6]


def test_group_advantage_and_zero_variance():
    from toolagent.alignment.grpo_utils import group_advantages

    adv, zero = group_advantages([1, 1, 1, 1, 0, 1, 0, 1], group_size=4)
    assert zero == 1 and adv[:4] == [0.0] * 4
    assert abs(sum(adv[4:])) < 1e-9 and adv[4] < 0 < adv[5]
