"""A model answer cut off at max_tokens must be reported as truncated, not as a completed run; the system prompt is
only overridden when a variant is chosen explicitly."""

from __future__ import annotations

import httpx

from toolagent.agents.policies import OpenAICompatiblePolicy
from toolagent.agents.runtime import Agent
from toolagent.data.formatting import (
    CONTINUATION_SYSTEM_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    SYSTEM_PROMPT_VARIANTS,
)
from toolagent.tools.engineering import build_registry


def policy_with(handler, **kw) -> OpenAICompatiblePolicy:
    pol = OpenAICompatiblePolicy("http://x", "m", **kw)
    pol.client = httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler))
    return pol


def reply(content: str, finish: str):
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]}
        return httpx.Response(200, json=body | {"usage": {"completion_tokens": 9}})

    return handler


def test_length_finish_marks_the_run_truncated():
    run = Agent(policy_with(reply("The failing runs are", "length")), build_registry("fixture")).run("hi")
    assert run.status == "truncated" and run.to_dict()["steps"][0]["finish_reason"] == "length"


def test_normal_stop_is_completed():
    run = Agent(policy_with(reply("done", "stop")), build_registry("fixture")).run("hi")
    assert run.status == "completed"


def test_system_prompt_default_and_variant():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen.append(json.loads(request.content)["messages"][0]["content"])
        return reply("ok", "stop")(request)

    Agent(policy_with(handler), build_registry("fixture")).run("hi")
    Agent(
        policy_with(handler, system_prompt=SYSTEM_PROMPT_VARIANTS["continuation"]), build_registry("fixture")
    ).run("hi")
    assert seen == [DEFAULT_SYSTEM_PROMPT, CONTINUATION_SYSTEM_PROMPT]
    assert CONTINUATION_SYSTEM_PROMPT.startswith(DEFAULT_SYSTEM_PROMPT)
