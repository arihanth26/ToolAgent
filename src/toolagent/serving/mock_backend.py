"""A deterministic, *synthetic* OpenAI-compatible backend for tests and local demos.

It imitates the parts of vLLM's API the gateway and load tester use (``/v1/models``, streaming and
non-streaming ``/v1/chat/completions`` with usage) and simulates latency with a fixed prefill delay and
per-token decode delay. Every response carries ``"synthetic": true``; numbers produced against it are
for testing parsers and report code only and must never be reported as model or GPU performance.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse


def create_mock_backend(models: list[str], prefill_s: float = 0.002, per_token_s: float = 0.0005) -> FastAPI:
    app = FastAPI(title="synthetic mock backend")

    @app.get("/v1/models")
    async def m() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": x, "object": "model"} for x in models]}

    @app.post("/v1/chat/completions")
    async def chat(body: dict[str, Any]) -> Any:
        if body.get("model") not in models:
            return JSONResponse({"error": "unknown model"}, status_code=404)
        n = int(body.get("min_tokens") or min(8, body.get("max_tokens", 8)))
        n = min(n, int(body.get("max_tokens", n)))
        text_tokens = [f"tok{i} " for i in range(n)]
        if not body.get("stream"):
            await asyncio.sleep(prefill_s + n * per_token_s)
            return {
                "id": "mock",
                "synthetic": True,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text_tokens)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": n},
            }

        async def gen() -> Any:
            await asyncio.sleep(prefill_s)
            for t in text_tokens:
                yield (
                    "data: "
                    + json.dumps({"synthetic": True, "choices": [{"index": 0, "delta": {"content": t}}]})
                    + "\n\n"
                )
                await asyncio.sleep(per_token_s)
            yield (
                "data: "
                + json.dumps(
                    {"synthetic": True, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": n}}
                )
                + "\n\n"
            )
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    app.state.started = time.time()
    return app
