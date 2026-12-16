"""Run complete multi-step agent workflows with a *real model* policy (GPU) and save the traces.

The same loaded model is run with the LoRA adapter enabled (SFT) and disabled (base), so both policies
see identical prompts, tools and sandbox state.

    python scripts/evaluate/run_agent_workflows.py --model configs/models/qwen3_4b_instruct_2507.yaml \
        --adapter $TA_ROOT/runs/sft/<run>/adapter --out $TA_ROOT/runs/agent/<run>
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Any

from toolagent.agents.policies import ModelPolicy
from toolagent.agents.runtime import Agent
from toolagent.agents.workflows import WORKFLOWS, check
from toolagent.common.io import write_json
from toolagent.common.repro import run_metadata, seed_everything
from toolagent.models.config import load_model_config
from toolagent.tools.authz import AuthorizationPolicy
from toolagent.tools.engineering import build_registry
from toolagent.tools.world import default_world


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--labels", nargs="+", default=["base", "sft"], help="base = adapter disabled")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed_everything(0)

    from toolagent.models.hf_generate import HFGenerator

    gen = HFGenerator(load_model_config(args.model), adapter_path=args.adapter, max_new_tokens=384)
    results: dict[str, Any] = {
        "workflows": [w.__dict__ | {"reference_plan": None} for w in WORKFLOWS],
        "runs": {},
    }
    for label in args.labels:
        ctx = gen.model.disable_adapter() if label == "base" else contextlib.nullcontext()
        with ctx:
            for wf in WORKFLOWS:
                reg = (
                    build_registry(
                        "fixture",
                        default_world(),
                        include_write_tools=True,
                        authorizer=AuthorizationPolicy(allow_write=True),
                    )
                    if wf.allow_write
                    else build_registry("fixture")
                )
                agent = Agent(
                    ModelPolicy(gen, f"{label}", None if label == "base" else args.adapter), reg, max_steps=6
                )
                run = agent.run(wf.query).to_dict()
                run["summary"] = check(run, wf)
                results["runs"].setdefault(wf.id, {})[label] = run
                print(label, wf.id, run["summary"]["success"], run["summary"]["tools_called"])
    results["success_rate"] = {
        lab: sum(results["runs"][w.id][lab]["summary"]["success"] for w in WORKFLOWS) / len(WORKFLOWS)
        for lab in args.labels
    }
    results["metadata"] = run_metadata({"adapter": args.adapter, "decoding": "greedy"})
    out = Path(args.out)
    write_json(out / "agent_workflows.json", results)


if __name__ == "__main__":
    main()
