"""Forensic traces for end-to-end agent workflows against a running vLLM server.

Three modes, all writing one JSON object per attempt (``x`` open mode: an existing file is never overwritten):

``inproc``    The real ``Agent`` loop in this process (no HTTP API in between), all 8 workflows, with the exact
              request body and raw response of every model call recorded.
``stepwise``  Teacher-forced: the reference plan is executed with the real tools to build a *correct* history, and the
              model is asked for each next decision from that history. It separates "the model cannot make this
              decision" from "the model went wrong earlier in its own run". Both gradings are recorded.
``meta``      Provenance: adapter file hashes, chat template hash, system prompt, tool schema hash, versions, hardware.

    python scripts/benchmark/agent_forensics.py inproc --url http://localhost:8001 --model sft --repeats 2 --out OUT/inproc-sft.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from toolagent.agents.policies import OpenAICompatiblePolicy
from toolagent.agents.probe_workflows import PROBES
from toolagent.agents.runtime import Agent
from toolagent.agents.workflow_audit import _has, both, classify
from toolagent.agents.workflows import WORKFLOWS, Workflow
from toolagent.common.schema import Message, ToolCall
from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, SYSTEM_PROMPT_VARIANTS
from toolagent.tools.authz import AuthorizationPolicy
from toolagent.tools.engineering import build_registry
from toolagent.tools.world import default_world


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def registry_for(wf: Workflow):
    if wf.allow_write:
        return build_registry(
            "fixture",
            default_world(),
            include_write_tools=True,
            authorizer=AuthorizationPolicy(allow_write=True),
        )
    return build_registry("fixture")


def make_policy(
    url: str, model: str, max_tokens: int, variant: str = "default"
) -> tuple[OpenAICompatiblePolicy, list[dict[str, Any]]]:
    pol = OpenAICompatiblePolicy(
        url, model, max_tokens=max_tokens, system_prompt=SYSTEM_PROMPT_VARIANTS[variant]
    )
    calls: list[dict[str, Any]] = []
    pol.recorder = calls.append
    return pol, calls


def compact_exchange(ex: dict[str, Any]) -> dict[str, Any]:
    """Keep the full request (messages, tools hash, generation params) and the response choice and usage."""
    req, resp = ex["request"], ex["response"]
    choice = resp["choices"][0]
    return {
        "request_messages": req["messages"],
        "tools_sha": sha(req["tools"]),
        "n_tools": len(req["tools"]),
        "params": {k: v for k, v in req.items() if k not in ("messages", "tools")},
        "response_message": choice["message"],
        "finish_reason": choice.get("finish_reason"),
        "usage": resp.get("usage"),
        "latency_s": ex["latency_s"],
    }


def suite_of(a: argparse.Namespace) -> list[Workflow]:
    return PROBES if getattr(a, "suite", "workflows") == "probes" else WORKFLOWS


def inproc(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        for rep in range(a.repeats):
            for wf in suite_of(a):
                pol, ex = make_policy(a.url, a.model, a.max_tokens, a.variant)
                run = Agent(pol, registry_for(wf), max_steps=6).run(wf.query).to_dict()
                rec = {
                    "attempt_id": f"inproc|{a.model}|{a.variant}|{wf.id}|r{rep}",
                    "path": "inproc",
                    "model": a.model,
                    "variant": a.variant,
                    "max_tokens": a.max_tokens,
                    "workflow": wf.id,
                    "repeat": rep,
                    "query": wf.query,
                    "exchanges": [compact_exchange(e) for e in ex],
                    "run": run,
                    "grading": both(run, wf),
                    "findings": classify(run, wf),
                }
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                print(
                    rec["attempt_id"],
                    rec["grading"]["original"]["success"],
                    rec["grading"]["audited"]["success"],
                    flush=True,
                )


def _same_call(a: ToolCall, b: ToolCall) -> bool:
    return a.name == b.name and a.arguments == b.arguments


def stepwise(a: argparse.Namespace) -> None:
    """Ask the model for each decision of the reference plan, with the correct history (real tool results)."""
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        for wf in WORKFLOWS:
            reg = registry_for(wf)
            tools = reg.specs()
            history: list[Message] = [Message(role="user", content=wf.query)]
            plan = [*wf.reference_plan, None]  # None = the final answer
            for k, step in enumerate(plan):
                pol, ex = make_policy(a.url, a.model, a.max_tokens, a.variant)
                err = None
                try:
                    o = pol.decide(history, tools)
                except Exception as e:  # recorded, not hidden
                    o, err = None, f"{type(e).__name__}: {str(e)[:300]}"
                rec: dict[str, Any] = {
                    "attempt_id": f"stepwise|{a.model}|{a.variant}|{wf.id}|k{k}",
                    "path": "stepwise",
                    "model": a.model,
                    "variant": a.variant,
                    "workflow": wf.id,
                    "decision_index": k,
                    "expected": "final_answer" if step is None else [c.model_dump() for c in step],
                    "exchanges": [compact_exchange(e) for e in ex],
                    "error": err,
                }
                if o is not None:
                    got = o.calls
                    rec["raw_output"] = o.raw_text
                    rec["got_calls"] = [c.model_dump() for c in got]
                    rec["parse_errors"] = o.parse_errors
                    if step is None:
                        facts_ok = all(_has(o.content, x) for x in wf.required_facts)
                        rec["outcome"] = (
                            ("final_answer_ok" if (not got and facts_ok) else "final_answer_missing_facts")
                            if not got
                            else "called_tool_instead_of_answering"
                        )
                    elif not got:
                        rec["outcome"] = "answered_early"
                    elif [c.name for c in got] == [c.name for c in step]:
                        rec["outcome"] = (
                            "exact_match"
                            if all(_same_call(x, y) for x, y in zip(got, step, strict=True))
                            else "right_tool_other_args"
                        )
                    else:
                        rec["outcome"] = "other_tool"
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                print(rec["attempt_id"], rec.get("outcome", rec["error"]), flush=True)
                # advance with the REFERENCE step (teacher forcing), executing the real tools
                if step is None:
                    break
                history.append(Message(role="assistant", tool_calls=step))
                for c in step:
                    res = reg.execute(c)
                    history.append(Message(role="tool", name=c.name, content=res.to_message_content()))


def meta(a: argparse.Namespace) -> None:
    import importlib.metadata as md

    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "system_prompt_sha": sha(DEFAULT_SYSTEM_PROMPT),
        "tool_specs_sha": sha([t.to_openai() for t in build_registry("fixture").specs()]),
        "n_tools": len(build_registry("fixture").specs()),
        "workflows_sha": sha([w.query for w in WORKFLOWS]),
        "generation": {"temperature": 0, "max_tokens": a.max_tokens, "max_steps": 6, "max_calls_per_step": 4},
        "http_timeout_s": 60.0,
        "versions": {},
        "adapters": {},
    }
    for pkg in ("vllm", "torch", "transformers", "peft", "httpx", "fastapi", "pydantic"):
        with contextlib.suppress(md.PackageNotFoundError):
            info["versions"][pkg] = md.version(pkg)
    try:
        info["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = None
    for spec in a.adapter or []:
        name, _, path = spec.partition("=")
        files = {}
        for p in sorted(Path(path).glob("*")):
            if p.suffix in (".safetensors", ".json", ".jinja"):
                files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        info["adapters"][name] = {"path": path, "files": files}
    if a.url:
        import httpx

        try:
            info["served_models"] = httpx.get(a.url.rstrip("/") + "/v1/models", timeout=20).json()
        except Exception as e:
            info["served_models_error"] = str(e)[:200]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(a.out).open("x") as f:
        json.dump(info, f, indent=2, default=str)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inproc", "stepwise", "meta"])
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--model", default="base")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--suite", default="workflows", choices=["workflows", "probes"])
    ap.add_argument("--variant", default="default", choices=sorted(SYSTEM_PROMPT_VARIANTS))
    ap.add_argument("--adapter", action="append", help="name=path (meta mode)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"inproc": inproc, "stepwise": stepwise, "meta": meta}[a.mode](a)


if __name__ == "__main__":
    main()
