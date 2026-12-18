"""ToolAgent HTTP API.

Run (GPU-free development mode, deterministic rule policy):
    uvicorn toolagent.serving.api:app --port 8000
Model-backed mode (local GPU):
    TOOLAGENT_POLICY=hf TOOLAGENT_MODEL_CONFIG=configs/models/qwen3_4b_instruct_2507.yaml \
    TOOLAGENT_ADAPTER=/path/to/adapter uvicorn toolagent.serving.api:app
Served-model mode (vLLM / any OpenAI-compatible server):
    TOOLAGENT_POLICY=openai TOOLAGENT_OPENAI_BASE_URL=http://localhost:8001 TOOLAGENT_OPENAI_MODEL=toolagent-sft ...
"""

from __future__ import annotations

import os
import time
from collections import Counter, OrderedDict, defaultdict
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from toolagent import __version__
from toolagent.agents.policies import ModelPolicy, OpenAICompatiblePolicy, Policy, RulePolicy
from toolagent.agents.runtime import Agent
from toolagent.common.io import resolve_path
from toolagent.common.logging import get_logger
from toolagent.common.schema import Message, ToolCall
from toolagent.evaluation.execution import mock_executor
from toolagent.evaluation.metrics import aggregate, score_case
from toolagent.evaluation.runner import load_cases
from toolagent.profiling.timers import percentiles
from toolagent.tools.authz import AuthorizationPolicy
from toolagent.tools.engineering import build_registry
from toolagent.tools.world import default_world

log = get_logger("serving.api")

PolicyMode = Literal["rule", "hf", "openai"]


class AgentRunRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    history: list[Message] = Field(default_factory=list, max_length=40)
    domains: list[Literal["github", "deploy", "database"]] | None = None
    max_steps: int = Field(6, ge=1, le=12)
    # Offer the two sandbox state-changing tools. Their calls are never executed without a human
    # decision via POST /agent/approvals/{id}; requires the server to run with sandbox writes enabled.
    allow_write: bool = False


class ApprovalDecision(BaseModel):
    decision: Literal["approve", "reject"]
    reviewer: str = Field("anonymous", max_length=80)


class EvaluateRequest(BaseModel):
    suite: Literal["toolagent_internal"] = "toolagent_internal"
    limit: int | None = Field(None, ge=1, le=500)
    categories: list[str] | None = None


class ServerMetrics:
    def __init__(self) -> None:
        self.latencies: dict[str, list[float]] = defaultdict(list)
        self.status_codes: Counter[str] = Counter()
        self.run_status: Counter[str] = Counter()
        self.run_totals: Counter[str] = Counter()
        self.started = time.time()


def build_policy(mode: PolicyMode) -> Policy:
    if mode == "rule":
        return RulePolicy()
    if mode == "openai":
        from toolagent.data.formatting import SYSTEM_PROMPT_VARIANTS

        variant = os.environ.get("TOOLAGENT_SYSTEM_PROMPT_VARIANT", "default")
        return OpenAICompatiblePolicy(
            os.environ["TOOLAGENT_OPENAI_BASE_URL"],
            os.environ["TOOLAGENT_OPENAI_MODEL"],
            max_tokens=int(os.environ.get("TOOLAGENT_MAX_TOKENS", "384")),
            system_prompt=SYSTEM_PROMPT_VARIANTS[variant],
        )
    from toolagent.models.config import load_model_config
    from toolagent.models.hf_generate import HFGenerator

    mcfg = load_model_config(
        os.environ.get("TOOLAGENT_MODEL_CONFIG", "configs/models/qwen3_4b_instruct_2507.yaml")
    )
    adapter = os.environ.get("TOOLAGENT_ADAPTER") or None
    gen = HFGenerator(mcfg, adapter_path=adapter, max_new_tokens=384)
    return ModelPolicy(
        gen, f"{mcfg.name}{'+' + os.path.basename(adapter.rstrip('/')) if adapter else ''}", adapter
    )


def create_app(
    mode: PolicyMode | None = None, policy: Policy | None = None, sandbox_writes: bool | None = None
) -> FastAPI:
    mode = mode or os.environ.get("TOOLAGENT_POLICY", "rule")  # type: ignore[assignment]
    if sandbox_writes is None:
        sandbox_writes = os.environ.get("TOOLAGENT_SANDBOX_WRITES") == "1"
    if sandbox_writes and os.environ.get("TOOLAGENT_GITHUB_BACKEND", "fixture") != "fixture":
        raise RuntimeError("sandbox write tools are only available with the fixture backend")
    app = FastAPI(title="ToolAgent", version=__version__)
    # The static demo may call a *locally* running API; only localhost origins (any port) are allowed.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|^https://arihanth26\.github\.io$",
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
    )
    registry = build_registry()
    pol = policy or build_policy(mode)  # type: ignore[arg-type]
    metrics = ServerMetrics()
    app.state.registry, app.state.policy, app.state.metrics = registry, pol, metrics
    sandboxes: OrderedDict[str, Any] = OrderedDict()  # request_id -> write-enabled sandbox registry
    approvals: dict[str, dict[str, Any]] = {}

    @app.middleware("http")
    async def track(request: Request, call_next: Any) -> Any:
        t0 = time.perf_counter()
        response = await call_next(request)
        route = f"{request.method} {request.url.path}"
        metrics.latencies[route].append(time.perf_counter() - t0)
        metrics.status_codes[f"{route} {response.status_code}"] += 1
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "policy": {"name": pol.name, "kind": pol.kind}}

    @app.get("/models")
    def models() -> dict[str, Any]:
        from toolagent.common.io import load_yaml

        cfgs = sorted(resolve_path("configs/models").glob("*.yaml"))
        return {
            "active_policy": {"name": pol.name, "kind": pol.kind, "is_model": pol.kind != "rule_fixture"},
            "configured_models": [
                {k: load_yaml(p)[k] for k in ("name", "hf_id", "revision", "license")} for p in cfgs
            ],
        }

    @app.get("/tools")
    def tools() -> dict[str, Any]:
        return {
            "tools": [
                {**t.spec().model_dump(), "domain": t.domain, "side_effect": t.side_effect}
                for t in (registry.get(n) for n in registry.names())
                if t is not None
            ]
        }

    @app.post("/agent/run")
    def agent_run(req: AgentRunRequest) -> dict[str, Any]:
        reg = registry
        if req.allow_write:
            if not sandbox_writes:
                raise HTTPException(
                    403, "sandbox write tools are disabled on this server (TOOLAGENT_SANDBOX_WRITES=1)"
                )
            # private sandbox per request: writes can never leak into other requests or real systems
            reg = build_registry(
                "fixture",
                default_world(),
                include_write_tools=True,
                authorizer=AuthorizationPolicy(allow_write=True),
            )
        agent = Agent(pol, reg, max_steps=req.max_steps)
        run = agent.run(req.query, req.history, req.domains)
        metrics.run_status[run.status] += 1
        for k, v in run.metrics().items():
            metrics.run_totals[k] += v
        out = run.to_dict()
        if run.pending_approvals:
            sandboxes[run.request_id] = reg
            while len(sandboxes) > 64:
                old, _ = sandboxes.popitem(last=False)
                for aid in [a for a in approvals if a.startswith(old)]:
                    approvals.pop(aid)
            for i, p in enumerate(run.pending_approvals):
                aid = f"{run.request_id}-{i}"
                p["approval_id"] = aid
                approvals[aid] = {**p, "request_id": run.request_id, "status": "pending"}
        log.info(
            "agent_run",
            extra={"request_id": run.request_id, "status": run.status, **run.metrics()},
        )
        out["disclaimer"] = (
            None
            if pol.kind != "rule_fixture"
            else "Deterministic rule-based fixture policy; outputs are NOT model inference."
        )
        return out

    @app.get("/agent/approvals")
    def list_approvals() -> dict[str, Any]:
        return {"approvals": list(approvals.values())}

    @app.post("/agent/approvals/{approval_id}")
    def decide(approval_id: str, body: ApprovalDecision) -> dict[str, Any]:
        a = approvals.get(approval_id)
        if a is None:
            raise HTTPException(404, "unknown or expired approval id")
        if a["status"] != "pending":
            raise HTTPException(409, f"approval already {a['status']}")
        a["reviewer"] = body.reviewer
        if body.decision == "reject":
            a["status"] = "rejected"
            return a
        reg = sandboxes.get(a["request_id"])
        if reg is None:
            raise HTTPException(410, "sandbox for this request has expired")
        call = ToolCall(**a["call"])
        saved = reg.authorizer.approver
        reg.authorizer.approver = lambda c, t: c == call  # approve exactly this call, nothing else
        try:
            res = reg.execute(call)
        finally:
            reg.authorizer.approver = saved
        a["status"] = "executed" if res.ok else "failed"
        a["result"] = res.to_dict()
        a["sandbox"] = True
        return a

    @app.get("/agent/workflows")
    def workflows() -> dict[str, Any]:
        from toolagent.agents.workflows import WORKFLOWS

        return {
            "workflows": [
                {
                    "id": w.id,
                    "name": w.name,
                    "query": w.query,
                    "required_tools": w.required_tools,
                    "allow_write": w.allow_write,
                }
                for w in WORKFLOWS
            ]
        }

    @app.post("/evaluate")
    def evaluate(req: EvaluateRequest) -> dict[str, Any]:
        path = resolve_path("data/eval/toolagent_internal.jsonl")
        if not path.exists():
            raise HTTPException(404, "eval suite not built; run scripts/data/build_internal_eval.py")
        cases = load_cases(path)
        if req.categories:
            cases = [c for c in cases if c.category in req.categories]
        cases = cases[: req.limit]
        scores, rows = [], []
        for c in cases:
            out = pol.decide(c.messages, c.tools)
            s = score_case(c, out.raw_text)
            ex = mock_executor(c, s.predicted_calls, out.content)
            scores.append(s)
            rows.append(
                {
                    "case_id": c.id,
                    "category": c.category,
                    "decision_correct": s.decision_correct,
                    "exact_match": s.exact_match,
                    **ex,
                }
            )
        agg = aggregate(scores)
        agg["task_success_rate"] = round(sum(r["task_success"] for r in rows) / max(1, len(rows)), 4)
        return {"policy": {"name": pol.name, "kind": pol.kind}, "metrics": agg, "cases": rows}

    @app.get("/metrics")
    def server_metrics() -> dict[str, Any]:
        return {
            "uptime_s": round(time.time() - metrics.started, 1),
            "requests": dict(metrics.status_codes),
            "latency_s": {k: percentiles(v) for k, v in metrics.latencies.items()},
            "agent_runs": dict(metrics.run_status),
            "agent_totals": dict(metrics.run_totals),
            "approvals": dict(Counter(a["status"] for a in approvals.values())),
            "tool_calls": registry.stats,
        }

    return app


app = create_app() if os.environ.get("TOOLAGENT_NO_AUTOAPP") != "1" else None
