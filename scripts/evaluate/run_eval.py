"""Evaluate a base model or base+adapter on a fixed held-out case file (GPU).

Examples:
    python scripts/evaluate/run_eval.py --model configs/models/qwen3_4b_instruct_2507.yaml \
        --eval configs/evaluation/glaive_test.yaml --run-id baseline-qwen3-4b --out runs/eval
    python scripts/evaluate/run_eval.py ... --adapter runs/sft/<id>/adapter --run-id sft-...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from toolagent.common.io import load_yaml, resolve_path, write_json
from toolagent.common.repro import seed_everything
from toolagent.evaluation.runner import evaluate, load_cases
from toolagent.models.config import load_model_config
from toolagent.profiling.timers import CudaTimer, percentiles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", required=True, help="evaluation config YAML")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--allow-partial", action="store_true", help="evaluate an adapter whose training did not complete"
    )
    args = ap.parse_args()

    adapter_status = None
    if args.adapter:
        summary_path = Path(args.adapter).parent / "summary.json"
        adapter_status = (
            json.loads(summary_path.read_text())["status"] if summary_path.exists() else "unknown"
        )
        if adapter_status != "completed" and not args.allow_partial:
            raise SystemExit(
                f"refusing to evaluate adapter with training status '{adapter_status}' (use --allow-partial)"
            )

    seed_everything(0)
    ecfg = load_yaml(resolve_path(args.eval))
    mcfg = load_model_config(args.model)
    out_root = resolve_path(args.out)

    from toolagent.models.hf_generate import HFGenerator

    gen = HFGenerator(
        mcfg, adapter_path=args.adapter, load_in_4bit=args.load_in_4bit, max_new_tokens=ecfg["max_new_tokens"]
    )

    executor = None
    if ecfg.get("execute_with_mock_tools"):
        from toolagent.evaluation.execution import mock_executor

        executor = mock_executor

    for suite in ecfg["suites"]:
        cases_path = resolve_path(suite["cases"])
        cases = load_cases(cases_path)[: args.limit]
        out_dir = out_root / args.run_id / suite["name"]

        def gen_fn(cs, _gen=gen):
            prompts = [_gen.build_prompt(c.messages, [t.to_openai() for t in c.tools]) for c in cs]
            return _gen.generate_prompts(prompts, batch_size=ecfg["batch_size"])

        run_info = {
            "run_id": args.run_id,
            "suite": suite["name"],
            "model": mcfg.model_dump(),
            "adapter": args.adapter,
            "adapter_training_status": adapter_status,
            "load_in_4bit": args.load_in_4bit,
            "eval_config": ecfg,
            "decoding": {"strategy": "greedy", "max_new_tokens": ecfg["max_new_tokens"]},
            "model_load_seconds": gen.load_seconds,
        }
        metrics = evaluate(
            cases,
            gen_fn,
            out_dir,
            run_info,
            executor=executor if suite.get("execute") else None,
            cases_path=cases_path,
        )
        print(suite["name"], {k: v for k, v in metrics.items() if not isinstance(v, dict)})

    # Single-request latency benchmark (batch size 1): realistic interactive-agent latency.
    lb = ecfg.get("latency_benchmark")
    if lb:
        cases = load_cases(resolve_path(ecfg["suites"][0]["cases"]))[: lb["n"]]
        prompts = [gen.build_prompt(c.messages, [t.to_openai() for t in c.tools]) for c in cases]
        gen.generate_prompts(prompts[:2], batch_size=1)  # warmup
        lat, tps = [], []
        for p in prompts:
            with CudaTimer() as t:
                r = gen.generate_prompts([p], batch_size=1)[0]
            lat.append(t.elapsed)
            tps.append(r.new_tokens / t.elapsed)
        write_json(
            Path(out_root / args.run_id / "latency_bs1.json"),
            {"latency_s": percentiles(lat), "tokens_per_second": percentiles(tps)},
        )


if __name__ == "__main__":
    main()
