"""heldout_eval.py end to end against a local OpenAI-compatible stub that replays gold decisions."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from toolagent.data import continuation as C

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("cont")
    seen: set[str] = set()
    scs = []
    for s in C.generate(
        "holdout"
    ):  # the stub keys on the query text, so keep one scenario per distinct query
        if s.traj.query not in seen:
            seen.add(s.traj.query)
            scs.append(s)
    scs = scs[:80]
    (d / "holdout.jsonl").write_text(
        "".join(s.example().model_dump_json(exclude_none=True) + "\n" for s in scs)
    )
    (d / "eval_holdout.jsonl").write_text(
        "".join(json.dumps(s.eval_record(), sort_keys=True) + "\n" for s in scs)
    )
    return d, scs


def _server(recs, mode):
    by_query = {r["query"]: r for r in recs}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msgs = [m for m in body["messages"] if m["role"] != "system"]
            rec = by_query[next(m["content"] for m in msgs if m["role"] == "user")]
            n_asst = sum(1 for m in msgs if m["role"] == "assistant")
            decs = rec["decisions"]
            msg = {"role": "assistant", "content": rec["reference_answer"]}
            if (
                n_asst < len(decs)
                and decs[n_asst]["kind"] == "call"
                and not (mode == "early_stop" and n_asst >= 1)
            ):
                msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                        }
                        for c in decs[n_asst]["calls"]
                    ],
                }
            elif mode == "early_stop" and n_asst >= 1:
                msg = {"role": "assistant", "content": "I found some results."}
            out = json.dumps(
                {"choices": [{"message": msg, "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _run(mode, port, d, out):
    r = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark/heldout_eval.py",
            mode,
            "--url",
            f"http://127.0.0.1:{port}",
            "--model",
            "m",
            "--data",
            str(d),
            "--out",
            str(out),
            "--concurrency",
            "4",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_agent_and_decision_modes_score_gold_replay_perfectly(data_dir, tmp_path):
    d, scs = data_dir
    recs = [s.eval_record() for s in scs]
    srv = _server(recs, "reference")
    try:
        port = srv.server_address[1]
        rows = _run("agent", port, d, tmp_path / "agent.jsonl")
        assert len(rows) == len(scs) and all(r["grade"]["success"] for r in rows), [
            r["id"] for r in rows if not r["grade"]["success"]
        ][:3]
        dec = _run("decisions", port, d, tmp_path / "dec.jsonl")
        assert dec and all(r["correct"] for r in dec), [r for r in dec if not r["correct"]][:2]
        assert {r["category"] for r in dec} >= {
            "first_call",
            "continue_after_result",
            "stop_after_several_results",
        }
    finally:
        srv.shutdown()


def test_early_stopping_model_is_detected(data_dir, tmp_path):
    d, scs = data_dir
    recs = [s.eval_record() for s in scs]
    srv = _server(recs, "early_stop")
    try:
        rows = _run("agent", srv.server_address[1], d, tmp_path / "agent.jsonl")
        multi = [r for r, s in zip(rows, scs, strict=True) if len(s.traj.required_tools) >= 2]
        assert multi and all(not r["grade"]["success"] for r in multi)
        assert any("stopped_before_required_call" in r["failure_tags"] for r in multi)
        dec = _run("decisions", srv.server_address[1], d, tmp_path / "dec.jsonl")
        cont = [r for r in dec if r["category"] == "continue_after_result"]
        assert cont and all(r["stopped_instead"] and not r["correct"] for r in cont)
    finally:
        srv.shutdown()
