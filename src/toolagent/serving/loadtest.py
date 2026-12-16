"""Streaming load test for OpenAI-compatible servers (vLLM, the gateway) - Experiment 6.

For each concurrency level, a closed-loop client keeps ``concurrency`` requests in flight over a fixed
prompt set (application benchmark prompts with their tool schemas) and a fixed output budget
(``max_tokens`` with ``min_tokens`` = ``max_tokens`` and ``ignore_eos`` where the server supports it, so
every configuration decodes the same number of tokens). Per request we record:

* TTFT - time to the first streamed token (content or tool-call delta): dominated by queueing + prefill;
* ITL  - gaps between subsequent streamed chunks: the decode rate seen by a user;
* end-to-end latency, output tokens (server-reported usage when available).

Summary per level: P50/P95/P99 of each, requests/s, output tokens/s, error count. ``adapters`` lets a
run spread requests round-robin over several LoRA adapters (adapter-switching overhead is measured by
comparing a single-adapter run with a mixed-adapter run at the same concurrency).
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from toolagent.profiling.timers import percentiles


@dataclass
class RequestResult:
    ok: bool
    model: str
    concurrency: int
    ttft_s: float | None
    e2e_s: float
    itl_s: list[float] = field(default_factory=list)
    output_tokens: int = 0
    prompt_tokens: int = 0
    error: str | None = None

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["itl_mean_s"] = sum(self.itl_s) / len(self.itl_s) if self.itl_s else None
        d.pop("itl_s")
        return d


async def one_request(
    client: httpx.AsyncClient, body: dict[str, Any], concurrency: int, timeout: float
) -> RequestResult:
    t0 = time.perf_counter()
    first: float | None = None
    last = t0
    itl: list[float] = []
    usage: dict[str, Any] = {}
    chunks = 0
    try:
        async with client.stream("POST", "/v1/chat/completions", json=body, timeout=timeout) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                return RequestResult(
                    False,
                    body["model"],
                    concurrency,
                    None,
                    time.perf_counter() - t0,
                    error=f"HTTP {resp.status_code}",
                )
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                delta = (obj.get("choices") or [{}])[0].get("delta", {}) if obj.get("choices") else {}
                if delta.get("content") or delta.get("tool_calls"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    else:
                        itl.append(now - last)
                    last = now
                    chunks += 1
    except (httpx.TimeoutException, httpx.TransportError) as e:
        return RequestResult(
            False, body["model"], concurrency, None, time.perf_counter() - t0, error=type(e).__name__
        )
    return RequestResult(
        True,
        body["model"],
        concurrency,
        (first - t0) if first else None,
        time.perf_counter() - t0,
        itl,
        int(usage.get("completion_tokens", chunks)),
        int(usage.get("prompt_tokens", 0)),
    )


async def run_level(
    client: httpx.AsyncClient,
    prompts: list[dict[str, Any]],
    models: list[str],
    concurrency: int,
    n_requests: int,
    max_tokens: int,
    timeout: float,
    fixed_length: bool = True,
) -> tuple[list[RequestResult], float]:
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(n_requests):
        queue.put_nowait(i)
    results: list[RequestResult] = []

    async def worker() -> None:
        while True:
            try:
                i = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            p = prompts[i % len(prompts)]
            body = {
                "model": models[i % len(models)],
                "messages": p["messages"],
                "tools": p.get("tools"),
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if fixed_length:
                body.update(min_tokens=max_tokens, ignore_eos=True)
            results.append(await one_request(client, body, concurrency, timeout))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, time.perf_counter() - t0


def summarize(results: list[RequestResult], wall_s: float) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    itl = [x for r in ok for x in r.itl_s]
    out_tok = sum(r.output_tokens for r in ok)
    return {
        "n": len(results),
        "errors": len(results) - len(ok),
        "wall_s": round(wall_s, 3),
        "requests_per_s": round(len(ok) / wall_s, 3) if wall_s else None,
        "output_tokens_per_s": round(out_tok / wall_s, 1) if wall_s else None,
        "mean_output_tokens": round(out_tok / len(ok), 1) if ok else None,
        "ttft_s": percentiles([r.ttft_s for r in ok if r.ttft_s is not None]),
        "itl_s": percentiles(itl),
        "e2e_s": percentiles([r.e2e_s for r in ok]),
    }


async def sweep(
    base_url: str,
    prompts: list[dict[str, Any]],
    models: list[str],
    levels: list[int],
    requests_per_level: int,
    max_tokens: int,
    timeout: float = 300.0,
    transport: httpx.AsyncBaseTransport | None = None,
    fixed_length: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {"levels": {}, "rows": []}
    limits = httpx.Limits(max_connections=max(levels) + 4)
    async with httpx.AsyncClient(base_url=base_url, transport=transport, limits=limits) as client:
        await run_level(
            client, prompts, models, 1, min(2, len(prompts)), max_tokens, timeout, fixed_length
        )  # warmup
        for c in levels:
            res, wall = await run_level(
                client, prompts, models, c, max(requests_per_level, c), max_tokens, timeout, fixed_length
            )
            out["levels"][str(c)] = summarize(res, wall)
            out["rows"] += [r.to_row() for r in res]
    return out
