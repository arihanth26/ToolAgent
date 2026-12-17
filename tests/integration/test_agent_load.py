"""The agent load test harness, run in-process against the rule policy (no model)."""

import asyncio
import sys

import httpx

from toolagent.common.io import REPO_ROOT
from toolagent.serving.api import create_app

sys.path.insert(0, str(REPO_ROOT / "scripts/benchmark"))
from agent_load_test import run


def test_load_test_counts_workflows():
    transport = httpx.ASGITransport(app=create_app("rule"))
    report = asyncio.run(run("http://test", [1, 3], repeats=2, transport=transport))
    assert report["is_model_measurement"] is False
    for level in report["levels"]:
        assert level["n"] == 14  # 7 read-only workflows, twice
        assert level["errors"] == 0
        assert 0 < level["successful"] <= level["n"]
    assert report["levels"][0]["successful"] == report["levels"][1]["successful"]
