"""Serving layer on CPU against a SYNTHETIC mock backend: gateway routing/health/errors, streaming
load test parsing and statistics, vLLM command construction and report generation.
Numbers produced here are synthetic and only test code paths."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from toolagent.serving.gateway import create_gateway
from toolagent.serving.loadtest import sweep
from toolagent.serving.mock_backend import create_mock_backend
from toolagent.serving.vllm_server import build_command, discover_adapters

PROMPTS = [{"messages": [{"role": "user", "content": "hi"}], "tools": None}] * 4


def test_loadtest_against_mock_backend():
    backend = create_mock_backend(["base", "sft"], prefill_s=0.005, per_token_s=0.001)
    res = asyncio.run(
        sweep(
            "http://mock",
            PROMPTS,
            ["base", "sft"],
            [1, 4],
            8,
            max_tokens=6,
            transport=httpx.ASGITransport(app=backend),
        )
    )
    lv = res["levels"]["4"]
    assert lv["errors"] == 0 and lv["n"] == 8 and lv["mean_output_tokens"] == 6
    assert lv["ttft_s"]["p50"] >= 0.004  # (in-process ASGI transport buffers the stream; see next test)
    assert all(r["ttft_s"] <= r["e2e_s"] for r in res["rows"])
    assert {r["model"] for r in res["rows"]} == {"base", "sft"}


def test_loadtest_measures_streaming_over_real_http():
    """Real socket + uvicorn: chunks arrive incrementally, so ITL reflects the per-token delay."""
    import socket
    import threading
    import time

    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            create_mock_backend(["base"], prefill_s=0.02, per_token_s=0.01),
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
    )
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        res = asyncio.run(sweep(f"http://127.0.0.1:{port}", PROMPTS, ["base"], [2], 4, max_tokens=5))
    finally:
        server.should_exit = True
        th.join(timeout=5)
    lv = res["levels"]["2"]
    assert lv["errors"] == 0
    assert lv["ttft_s"]["p50"] >= 0.015
    assert 0.005 <= lv["itl_s"]["p50"] <= 0.1
    assert lv["e2e_s"]["p50"] >= 0.015 + 4 * 0.008


def test_loadtest_counts_errors_for_unknown_model():
    backend = create_mock_backend(["base"])
    res = asyncio.run(
        sweep("http://mock", PROMPTS, ["nope"], [2], 4, 4, transport=httpx.ASGITransport(app=backend))
    )
    assert res["levels"]["2"]["errors"] == 4


class _Route(httpx.AsyncBaseTransport):
    """Route gateway->backend traffic in-process; 'down' backends raise connection errors."""

    def __init__(self, apps: dict[str, object]) -> None:
        self.t = {h: httpx.ASGITransport(app=a) for h, a in apps.items() if a is not None}
        self.down = {h for h, a in apps.items() if a is None}

    async def handle_async_request(self, request):
        if request.url.host in self.down:
            raise httpx.ConnectError("down", request=request)
        return await self.t[request.url.host].handle_async_request(request)


@pytest.fixture()
def gateway():
    tr = _Route({"b1": create_mock_backend(["base", "sft-generic"]), "b2": None})
    return TestClient(create_gateway(["http://b1", "http://b2"], transport=tr))


def test_gateway_health_and_models(gateway):
    h = gateway.get("/health").json()
    assert h["status"] == "ok"
    assert [b["healthy"] for b in h["backends"]] == [True, False]
    assert [m["id"] for m in gateway.get("/v1/models").json()["data"]] == ["base", "sft-generic"]


def test_gateway_routes_and_validates(gateway):
    r = gateway.post(
        "/v1/chat/completions",
        json={"model": "sft-generic", "messages": [{"role": "user", "content": "x"}], "max_tokens": 3},
    )
    assert r.status_code == 200 and r.json()["synthetic"] and r.headers["x-request-id"]
    r = gateway.post(
        "/v1/chat/completions", json={"model": "grpo", "messages": [{"role": "user", "content": "x"}]}
    )
    assert r.status_code == 404 and r.json()["detail"]["available"] == ["base", "sft-generic"]
    assert gateway.post("/v1/chat/completions", json={"model": "base", "messages": []}).status_code == 422
    assert (
        gateway.post(
            "/v1/chat/completions",
            json={"model": "base", "messages": [{"role": "user", "content": "x"}], "max_tokens": 10**6},
        ).status_code
        == 422
    )


def test_gateway_streams(gateway):
    with gateway.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "base",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 4,
            "min_tokens": 4,
            "stream": True,
        },
    ) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]" and len(lines) == 4 + 2
    assert gateway.get("/metrics").json()["requests"]["base 200"] >= 1


def test_vllm_command_only_exposes_completed_adapters(tmp_path: Path, monkeypatch):
    done = tmp_path / "runs/sft/a/adapter"
    done.mkdir(parents=True)
    (done / "adapter_config.json").write_text(json.dumps({"r": 16}))
    (done.parent / "summary.json").write_text(json.dumps({"status": "completed"}))
    partial = tmp_path / "runs/sft/b/adapter"
    partial.mkdir(parents=True)
    (partial / "adapter_config.json").write_text(json.dumps({"r": 32}))
    (partial.parent / "summary.json").write_text(json.dumps({"status": "stopped_early"}))
    monkeypatch.setenv("TA_ROOT", str(tmp_path))
    cfg = {
        "base_model": "configs/models/qwen3_4b_instruct_2507.yaml",
        "adapters": [
            {"name": "sft", "path": "${TA_ROOT}/runs/sft/a/adapter"},
            {"name": "partial", "path": "${TA_ROOT}/runs/sft/b/adapter"},
            {"name": "missing", "path": "${TA_ROOT}/runs/sft/c/adapter"},
        ],
        "vllm": {
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.85,
            "max_lora_rank": 16,
            "max_loras": 4,
            "enable_prefix_caching": True,
            "tool_call_parser": "hermes",
            "port": 8001,
        },
    }
    avail, unavail = discover_adapters(cfg)
    assert [a["name"] for a in avail] == ["sft"]
    assert {u["name"]: u["reason"] for u in unavail} == {
        "partial": "training status 'stopped_early'",
        "missing": "adapter directory not found",
    }
    cmd = build_command(cfg, "fp8", avail)
    assert "--enable-lora" in cmd and f"sft={done}" in cmd and "--enable-prefix-caching" in cmd
    assert (
        cmd[cmd.index("--quantization") + 1] == "fp8"
        and cmd[cmd.index("--revision") + 1] == "cdbee75f17c01a7cc42f958dc650907174af0554"
    )
    with pytest.raises(ValueError):
        build_command(cfg, "awq", avail)


def test_report_refuses_synthetic_without_flag(tmp_path: Path):
    import subprocess
    import sys

    backend = create_mock_backend(["base", "a", "b"])
    res = asyncio.run(
        sweep("http://m", PROMPTS, ["a"], [1, 2], 4, 4, transport=httpx.ASGITransport(app=backend))
    )
    mixed = asyncio.run(
        sweep("http://m", PROMPTS, ["a", "b"], [1, 2], 4, 4, transport=httpx.ASGITransport(app=backend))
    )
    summ = {
        "label": "mock",
        "synthetic": True,
        "max_tokens": 4,
        "results": {"a": {"levels": res["levels"]}, "a,b": {"levels": mixed["levels"]}},
    }
    p = tmp_path / "summary.json"
    p.write_text(json.dumps(summ))
    script = Path(__file__).resolve().parents[2] / "scripts/benchmark/report_serving.py"
    r = subprocess.run(
        [sys.executable, str(script), "--inputs", str(p), "--out", str(tmp_path / "rep")],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0 and "synthetic" in r.stderr
    r = subprocess.run(
        [
            sys.executable,
            str(script),
            "--inputs",
            str(p),
            "--out",
            str(tmp_path / "rep"),
            "--allow-synthetic",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    md = (tmp_path / "rep/SERVING_SYNTHETIC.md").read_text()
    assert "SYNTHETIC" in md and "Adapter switching" in md
