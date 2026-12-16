"""OpenAI-compatible serving gateway in front of one or more inference backends (e.g. vLLM servers).

* Routing: ``model`` in the request selects a backend; the gateway learns which models (base and LoRA
  adapters) each backend actually serves from its ``/v1/models`` and only exposes those.
* Health: ``/health`` probes every backend; unhealthy backends are skipped until they recover.
* Validation: request bodies are validated (bounded messages, max_tokens, temperature); unknown models
  return 404 with the list of available ones.
* Timeouts and errors: per-request timeout -> 504; backend connection error -> 502; backend 4xx is passed
  through. Streaming (SSE) responses are proxied chunk by chunk.
* Observability: structured JSON log line per request (request id, model, backend, status, latency) and
  ``/metrics`` with per-model counters and latency percentiles.

    TOOLAGENT_BACKENDS=http://gpu-node:8001 uvicorn toolagent.serving.gateway:app --port 8080
"""

from __future__ import annotations

import os
import time
import uuid
from collections import Counter, defaultdict
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from toolagent.common.logging import get_logger
from toolagent.profiling.timers import percentiles

log = get_logger("serving.gateway")


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1, max_length=200)
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=64)
    tools: list[dict[str, Any]] | None = Field(None, max_length=64)
    max_tokens: int = Field(384, ge=1, le=4096)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    stream: bool = False


class Backend:
    def __init__(self, url: str, client: httpx.AsyncClient) -> None:
        self.url = url.rstrip("/")
        self.client = client
        self.models: set[str] = set()
        self.healthy = False
        self.last_check = 0.0
        self.last_error: str | None = None

    async def refresh(self) -> None:
        try:
            r = await self.client.get(f"{self.url}/v1/models", timeout=5.0)
            r.raise_for_status()
            self.models = {m["id"] for m in r.json().get("data", [])}
            self.healthy, self.last_error = True, None
        except Exception as e:
            self.healthy, self.last_error = False, f"{type(e).__name__}: {str(e)[:200]}"
        self.last_check = time.time()


def create_gateway(
    backends: list[str], timeout_s: float = 120.0, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    app = FastAPI(title="ToolAgent gateway")
    client = httpx.AsyncClient(transport=transport, timeout=timeout_s)
    pool = [Backend(u, client) for u in backends]
    lat: dict[str, list[float]] = defaultdict(list)
    counts: Counter[str] = Counter()

    async def ensure_fresh(max_age: float = 15.0) -> None:
        for b in pool:
            if time.time() - b.last_check > max_age:
                await b.refresh()

    def route(model: str) -> Backend | None:
        return next((b for b in pool if b.healthy and model in b.models), None)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        await ensure_fresh(max_age=0)
        status = "ok" if any(b.healthy for b in pool) else "unavailable"
        return {
            "status": status,
            "backends": [
                {"url": b.url, "healthy": b.healthy, "models": sorted(b.models), "error": b.last_error}
                for b in pool
            ],
        }

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        await ensure_fresh()
        ids = sorted({m for b in pool if b.healthy for m in b.models})
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in ids]}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, request: Request) -> Any:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        await ensure_fresh()
        b = route(req.model)
        if b is None:
            available = sorted({m for x in pool if x.healthy for m in x.models})
            raise HTTPException(404, {"error": f"model '{req.model}' is not served", "available": available})
        body = req.model_dump(exclude_none=True)
        t0 = time.perf_counter()
        try:
            if req.stream:
                upstream = client.build_request(
                    "POST", f"{b.url}/v1/chat/completions", json=body, headers={"x-request-id": rid}
                )
                resp = await client.send(upstream, stream=True)
                if resp.status_code >= 400:
                    await resp.aread()
                    return JSONResponse(resp.json(), status_code=resp.status_code)

                async def relay() -> Any:
                    try:
                        async for chunk in resp.aiter_raw():
                            yield chunk
                    finally:
                        await resp.aclose()
                        _log(rid, req.model, b.url, 200, time.perf_counter() - t0, stream=True)

                counts[f"{req.model} 200"] += 1
                return StreamingResponse(
                    relay(), media_type="text/event-stream", headers={"x-request-id": rid}
                )
            resp = await client.post(f"{b.url}/v1/chat/completions", json=body, headers={"x-request-id": rid})
        except httpx.TimeoutException as e:
            counts[f"{req.model} 504"] += 1
            _log(rid, req.model, b.url, 504, time.perf_counter() - t0)
            raise HTTPException(504, f"backend timed out after {timeout_s}s") from e
        except httpx.TransportError as e:
            b.healthy = False
            counts[f"{req.model} 502"] += 1
            _log(rid, req.model, b.url, 502, time.perf_counter() - t0)
            raise HTTPException(502, f"backend unreachable: {type(e).__name__}") from e
        dt = time.perf_counter() - t0
        lat[req.model].append(dt)
        counts[f"{req.model} {resp.status_code}"] += 1
        _log(rid, req.model, b.url, resp.status_code, dt)
        return JSONResponse(resp.json(), status_code=resp.status_code, headers={"x-request-id": rid})

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return {"requests": dict(counts), "latency_s": {m: percentiles(v) for m, v in lat.items()}}

    app.state.pool = pool
    return app


def _log(rid: str, model: str, backend: str, status: int, seconds: float, stream: bool = False) -> None:
    log.info(
        "gateway_request",
        extra={
            "request_id": rid,
            "model": model,
            "backend": backend,
            "status": status,
            "latency_s": round(seconds, 4),
            "stream": stream,
        },
    )


_urls = [u for u in os.environ.get("TOOLAGENT_BACKENDS", "").split(",") if u]
app = create_gateway(_urls) if _urls else None
