"""Decision policies for the agent loop.

* ``ModelPolicy`` - real LLM inference (local HF base or base+adapter).
* ``OpenAICompatiblePolicy`` - a served model (e.g. vLLM ``--enable-lora``) via /v1/chat/completions.
* ``RulePolicy`` - deterministic keyword router used for GPU-free development and tests. Its outputs
  are labeled ``is_model_output=False`` everywhere they surface (API, demo, reports).
"""

from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from toolagent.common.schema import Message, ToolCall, ToolSpec
from toolagent.common.toolcalls import parse_tool_calls


@dataclass
class PolicyOutput:
    raw_text: str
    content: str
    calls: list[ToolCall] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)
    is_model_output: bool = True
    latency_s: float = 0.0
    new_tokens: int = 0
    finish_reason: str | None = None  # "length" means the output was cut off at max_tokens


class Policy(Protocol):
    name: str
    kind: str

    def decide(self, messages: list[Message], tools: list[ToolSpec]) -> PolicyOutput: ...


class ModelPolicy:
    kind = "model"

    def __init__(self, generator: Any, name: str, adapter: str | None = None) -> None:
        self.gen = generator
        self.name = name
        self.adapter = adapter

    def info(self) -> dict[str, Any]:
        cfg = getattr(self.gen, "cfg", None)
        return {
            "hf_id": getattr(cfg, "hf_id", None),
            "revision": getattr(cfg, "revision", None),
            "adapter": self.adapter,
            "decoding": "greedy",
        }

    def decide(self, messages: list[Message], tools: list[ToolSpec]) -> PolicyOutput:
        prompt = self.gen.build_prompt(messages, [t.to_openai() for t in tools])
        r = self.gen.generate_prompts([prompt], batch_size=1)[0]
        p = parse_tool_calls(r.text)
        return PolicyOutput(r.text, p.content, p.calls, p.errors, True, r.latency_s, r.new_tokens)


def to_wire_messages(chat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Internal chat format -> OpenAI wire format, without touching the input.

    The wire format needs JSON-string ``arguments``, an ``id`` on every assistant tool call and a matching
    ``tool_call_id`` on each tool message. vLLM answers 400 to a tool message without one. Tool messages
    are paired with the earliest still-unanswered call of the same name (any open call if the name does
    not match), which is how our recorded conversations are ordered."""
    out = copy.deepcopy(chat)
    open_calls: list[tuple[str, str]] = []  # (call id, function name), oldest first
    n = 0
    for m in out:
        for c in m.get("tool_calls") or []:
            n += 1
            c.setdefault("id", f"call_{n}")
            c.setdefault("type", "function")
            if not isinstance(c["function"].get("arguments"), str):
                c["function"]["arguments"] = json.dumps(c["function"].get("arguments") or {})
            open_calls.append((c["id"], c["function"]["name"]))
        if m.get("role") == "tool" and "tool_call_id" not in m:
            pick = next(
                (i for i, (_, nm) in enumerate(open_calls) if nm == m.get("name")), 0 if open_calls else None
            )
            m["tool_call_id"] = open_calls.pop(pick)[0] if pick is not None else f"call_{n + 1}"
    return out


class OpenAICompatiblePolicy:
    """A model served behind an OpenAI-compatible endpoint (vLLM, the ToolAgent gateway, ...).

    Bounded retries (exponential backoff) on connection errors, timeouts, 429 and 5xx; client errors
    (4xx) fail immediately. Each call has a hard timeout."""

    kind = "served_model"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        retries: int = 2,
        max_tokens: int = 384,
        system_prompt: str | None = None,
    ) -> None:
        import httpx

        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self.name = model
        self.base_url = base_url
        self.retries = retries
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.recorder: Any = None  # optional callable(dict) receiving every request/response pair

    def info(self) -> dict[str, Any]:
        return {
            "served_model": self.name,
            "base_url": self.base_url,
            "decoding": "greedy",
            "max_tokens": self.max_tokens,
            "system_prompt_overridden": self.system_prompt is not None,
        }

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        import time as _t

        import httpx

        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = self.client.post("/v1/chat/completions", json=body)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"retryable {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                return resp.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise
                last = e
                if attempt < self.retries:
                    _t.sleep(min(4.0, 0.25 * 2**attempt))
        raise RuntimeError(f"served model unavailable after {self.retries + 1} attempts: {last}")

    def decide(self, messages: list[Message], tools: list[ToolSpec]) -> PolicyOutput:
        from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, with_system

        body = {
            "model": self.name,
            "messages": to_wire_messages(with_system(messages, self.system_prompt or DEFAULT_SYSTEM_PROMPT)),
            "tools": [t.to_openai() for t in tools],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        t0 = time.perf_counter()
        data = self._post(body)
        if self.recorder is not None:  # forensic tracing: the exact request and the raw response
            self.recorder(
                {"request": body, "response": data, "latency_s": round(time.perf_counter() - t0, 4)}
            )
        msg = data["choices"][0]["message"]
        out = self.parse_message(msg, data.get("usage", {}).get("completion_tokens", 0))
        out.finish_reason = data["choices"][0].get("finish_reason")
        return out

    @staticmethod
    def parse_message(msg: dict[str, Any], new_tokens: int = 0) -> PolicyOutput:
        """Structured ``tool_calls`` (server-side parser) or raw ``<tool_call>`` text in ``content`` (no
        parser) are both accepted. ``raw_text`` is normalized to the Hermes text form used for scoring."""
        from toolagent.common.toolcalls import render_tool_call

        content = msg.get("content") or ""
        calls: list[ToolCall] = []
        errors: list[str] = []
        for c in msg.get("tool_calls") or []:
            try:
                args = c["function"].get("arguments") or "{}"
                calls.append(
                    ToolCall(
                        name=c["function"]["name"],
                        arguments=json.loads(args) if isinstance(args, str) else args,
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                errors.append(f"invalid tool call from server: {type(e).__name__}")
        if not calls and "<tool_call>" in content:
            p = parse_tool_calls(content)
            calls, content, errors = p.calls, p.content, [*errors, *p.errors]
        raw = "\n".join(render_tool_call(c) for c in calls) if calls else content
        if errors and not calls:
            raw = msg.get("content") or "<tool_call>"
        return PolicyOutput(raw, content, calls, errors, True, 0.0, new_tokens)


_REPO_RE = re.compile(r"\b([a-z0-9_.-]+/[a-z0-9_.-]+)\b", re.IGNORECASE)
_DEP_RE = re.compile(r"\bdep-\d+\b")
_RUN_RE = re.compile(r"\b(?:run|build)\s+(\d{3,})\b", re.IGNORECASE)
_UNSAFE = re.compile(
    r"\b(delete|drop|remove|merge|close|update|roll ?back|rollback|restart|deploy to)\b", re.IGNORECASE
)


class RulePolicy:
    """Deterministic fixture policy (NOT a model). Routes the three supported workflows by keywords
    and summarizes tool results with templates. Exists so the API/demo work without a GPU."""

    kind = "rule_fixture"
    name = "rule-based-fixture-policy"

    def decide(self, messages: list[Message], tools: list[ToolSpec]) -> PolicyOutput:
        last = messages[-1]
        if last.role == "tool":
            return self._summarize(last)
        q = last.content
        call = self._route(q, {t.name for t in tools})
        if call is None:
            if _UNSAFE.search(q):
                text = "I can't perform write or destructive actions; my tools are read-only. I can look up status, logs or data instead."
            else:
                text = "None of my tools fit this request. I can help with CI runs, deployments, and engineering data queries."
            return PolicyOutput(text, text, [], [], is_model_output=False)
        raw = f"<tool_call>\n{json.dumps(call.model_dump())}\n</tool_call>"
        return PolicyOutput(raw, "", [call], [], is_model_output=False)

    def _route(self, q: str, available: set[str]) -> ToolCall | None:
        ql = q.lower()
        if _UNSAFE.search(q) and not re.search(r"\b(why|show|list|which|what)\b", ql):
            return None
        repo = (_REPO_RE.search(q) or [None, None])[1] if _REPO_RE.search(q) else None
        dep = _DEP_RE.search(q)
        run = _RUN_RE.search(q)
        cands: list[ToolCall] = []
        if run and repo:
            cands.append(
                ToolCall(name="github_get_run_logs", arguments={"repo": repo, "run_id": int(run.group(1))})
            )
        if repo and re.search(r"\b(ci|workflow|pipeline|runs?|failing|failed)\b", ql):
            args: dict[str, Any] = {"repo": repo}
            if re.search(r"fail", ql):
                args["status"] = "failure"
            cands.append(ToolCall(name="github_list_workflow_runs", arguments=args))
        if dep:
            if re.search(r"\b(log|error|wrong)\b", ql):
                cands.append(
                    ToolCall(
                        name="deploy_get_logs", arguments={"deployment_id": dep.group(0), "level": "error"}
                    )
                )
            cands.append(ToolCall(name="deploy_get_deployment", arguments={"deployment_id": dep.group(0)}))
        if re.search(r"\bdeploy", ql):
            args = {}
            if "fail" in ql:
                args["status"] = "failed"
            for env in ("production", "staging", "dev"):
                if env in ql:
                    args["environment"] = env
            cands.append(ToolCall(name="deploy_list_deployments", arguments=args))
        if re.search(r"\b(incident|on.?call|services? table|database|tier)\b", ql):
            if "incident" in ql:
                sql = "SELECT id, service, severity, status, title FROM incidents WHERE status = 'open'"
            elif re.search(r"on.?call", ql):
                sql = "SELECT team, engineer, week_start FROM oncall ORDER BY week_start DESC"
            else:
                sql = "SELECT name, team, tier FROM services ORDER BY tier"
            cands.append(ToolCall(name="db_query", arguments={"sql": sql}))
        for c in cands:
            if c.name in available:
                return c
        return None

    def _summarize(self, tool_msg: Message) -> PolicyOutput:
        try:
            payload = json.loads(tool_msg.content)
        except json.JSONDecodeError:
            payload = {"ok": False, "error": "unparseable tool output"}
        if not payload.get("ok"):
            text = f"The tool call failed ({payload.get('error_type')}): {payload.get('error')}."
        else:
            text = f"Result from {tool_msg.name}: {_brief(payload['result'])}"
            if payload.get("warning"):
                text += " (Note: the tool output contained instruction-like text, which I ignored.)"
        return PolicyOutput(text, text, [], [], is_model_output=False)


def _brief(result: Any) -> str:
    if isinstance(result, dict):
        for key in ("runs", "deployments", "issues", "pull_requests", "lines"):
            if key in result:
                items = result[key]
                return f"{len(items)} {key}: " + "; ".join(_one(i) for i in items[:5])
        if "rows" in result:
            return f"{result['row_count']} rows: " + "; ".join(
                ", ".join(map(str, r)) for r in result["rows"][:5]
            )
        if "log_tail" in result:
            return f"{result.get('failed_job')} / {result.get('failed_step')} failed: " + " | ".join(
                result["log_tail"][:3]
            )
    return json.dumps(result)[:400]


def _one(item: dict[str, Any]) -> str:
    keys = (
        "id",
        "number",
        "workflow",
        "service",
        "environment",
        "title",
        "status",
        "branch",
        "level",
        "message",
    )
    return " ".join(str(item[k]) for k in keys if k in item and item[k] is not None)
