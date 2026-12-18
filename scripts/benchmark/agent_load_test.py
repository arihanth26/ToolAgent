"""End-to-end agent load test: whole workflows (model calls plus tool calls) through the HTTP API.

Start a model server and the API first, for example:
    vllm serve ...                                             # OpenAI-compatible server on :8001
    TOOLAGENT_POLICY=openai TOOLAGENT_OPENAI_BASE_URL=http://localhost:8001 \
        TOOLAGENT_OPENAI_MODEL=toolagent-sft uvicorn toolagent.serving.api:app --port 8000
Then:
    python scripts/benchmark/agent_load_test.py --api http://localhost:8000 --out reports/serving/agent_load.json

A closed-loop client keeps ``concurrency`` workflows in flight. Latency is what a user would wait for one whole
workflow. Success is decided by the same check the agent workflow evaluation uses. Against the rule policy
(no model) the numbers only exercise the harness, and the report says so.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from toolagent.agents.workflow_audit import both, classify
from toolagent.agents.workflows import WORKFLOWS, check
from toolagent.profiling.timers import percentiles


async def run_level(
    client: httpx.AsyncClient,
    concurrency: int,
    repeats: int,
    timeout: float,
    model: str = "",
    traces: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    # state-changing workflows are excluded: they need a server with sandbox writes and a human decision
    todo = [(w, r) for r in range(repeats) for w in WORKFLOWS if not w.allow_write]
    queue: asyncio.Queue = asyncio.Queue()
    for item in todo:
        queue.put_nowait(item)
    rows: list[dict[str, Any]] = []

    async def worker() -> None:
        while not queue.empty():
            w, rep = queue.get_nowait()
            t0 = time.perf_counter()
            attempt = f"api|{model}|c{concurrency}|{w.id}|r{rep}"  # deterministic id, one per attempt
            try:
                resp = await client.post("/agent/run", json={"query": w.query}, timeout=timeout)
                status = resp.status_code
                resp.raise_for_status()
                run = resp.json()
            except (httpx.HTTPError, json.JSONDecodeError) as e:
                rows.append({"workflow": w.id, "ok": False, "error": type(e).__name__})
                if traces is not None:
                    traces.append(
                        {
                            "attempt_id": attempt,
                            "path": "api",
                            "model": model,
                            "workflow": w.id,
                            "repeat": rep,
                            "concurrency": concurrency,
                            "query": w.query,
                            "http_error": f"{type(e).__name__}: {str(e)[:300]}",
                            "elapsed_s": round(time.perf_counter() - t0, 4),
                        }
                    )
                continue
            rows.append(
                {
                    "workflow": w.id,
                    "ok": True,
                    "latency_s": time.perf_counter() - t0,
                    "success": check(run, w)["success"],
                    "model_s": run["metrics"]["policy_latency_s"],
                    "steps": run["metrics"]["n_steps"],
                    "tool_calls": run["metrics"]["n_tool_calls"],
                }
            )
            if traces is not None:
                traces.append(
                    {
                        "attempt_id": attempt,
                        "path": "api",
                        "model": model,
                        "workflow": w.id,
                        "repeat": rep,
                        "concurrency": concurrency,
                        "query": w.query,
                        "http_status": status,
                        "elapsed_s": round(time.perf_counter() - t0, 4),
                        "run": run,
                        "grading": both(run, w),
                        "findings": classify(run, w),
                    }
                )

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    done = [r for r in rows if r["ok"]]
    good = sum(r["success"] for r in done)
    return {
        "concurrency": concurrency,
        "n": len(rows),
        "errors": len(rows) - len(done),
        "successful": good,
        "wall_s": round(wall, 3),
        "successful_workflows_per_s": round(good / wall, 3) if wall else None,
        "latency_s": percentiles([r["latency_s"] for r in done]),
        "model_time_s": percentiles([r["model_s"] for r in done]),
        "mean_steps": round(sum(r["steps"] for r in done) / len(done), 2) if done else None,
        "rows": rows,
    }


async def run(
    api: str,
    levels: list[int],
    repeats: int,
    timeout: float = 600.0,
    transport: httpx.AsyncBaseTransport | None = None,
    traces: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    async with httpx.AsyncClient(base_url=api, transport=transport) as client:
        health = (await client.get("/health")).json()
        model = health["policy"]["name"]
        return {
            "policy": health["policy"],
            "is_model_measurement": health["policy"]["kind"] != "rule_fixture",
            "levels": [await run_level(client, c, repeats, timeout, model, traces) for c in levels],
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--concurrency", default="1,4,16")
    ap.add_argument("--repeats", type=int, default=5, help="times each workflow runs per concurrency level")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--traces", default=None, help="write one full JSONL trace per attempt (never overwrites)"
    )
    a = ap.parse_args()
    traces: list[dict[str, Any]] | None = [] if a.traces else None
    report = asyncio.run(run(a.api, [int(x) for x in a.concurrency.split(",")], a.repeats, traces=traces))
    if a.traces and traces is not None:
        tp = Path(a.traces)
        tp.parent.mkdir(parents=True, exist_ok=True)
        traces.sort(key=lambda r: r["attempt_id"])
        with tp.open("x") as f:
            for r in traces:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    if not report["is_model_measurement"]:
        print("NOTE: rule policy, no model was called. These are not performance results.")
    for lv in report["levels"]:
        print(
            f"concurrency {lv['concurrency']}: {lv['successful']}/{lv['n']} successful, "
            f"{lv['errors']} errors, latency {lv['latency_s']}"
        )


if __name__ == "__main__":
    main()
