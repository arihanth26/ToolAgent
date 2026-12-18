"""Run a policy on the ToolAgent application benchmark and write scored, reproducible artifacts.

Backends:
    --policy hf       local HF model (+ optional LoRA adapter, optional 4-bit)        [GPU]
    --policy openai   any OpenAI-compatible server, e.g. vLLM with LoRA adapters      [GPU server]
    --policy rule     deterministic keyword policy (NOT a model; labeled as such)     [CPU]
    --policy recorded re-score saved raw outputs (predictions.jsonl from an earlier run) [CPU]

    python scripts/evaluate/run_benchmark.py --policy rule --run-id rule-policy --out reports/benchmark
    python scripts/evaluate/run_benchmark.py --policy hf --model configs/models/qwen3_4b_instruct_2507.yaml \
        [--adapter $TA_ROOT/runs/sft/<run>/adapter] --run-id <id> --out $TA_ROOT/runs/benchmark

The frozen test file's SHA-256 must match data/benchmark/manifest.json (refuses otherwise).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from toolagent.common.io import (
    display_path,
    iter_jsonl,
    read_json,
    resolve_path,
    sha256_file,
    write_json,
    write_jsonl,
)
from toolagent.common.repro import run_metadata, seed_everything
from toolagent.evaluation.benchmark_eval import business_metrics, score_output, suite_metrics
from toolagent.evaluation.runner import load_cases

SUITES = ("test", "safety", "workflow", "ood", "dev", "dev2")


def adapter_status(adapter: str | None, allow_partial: bool) -> str | None:
    if not adapter:
        return None
    p = Path(adapter).parent / "summary.json"
    status = json.loads(p.read_text())["status"] if p.exists() else "unknown"
    if status != "completed" and not allow_partial:
        sys.exit(f"refusing to evaluate adapter with training status '{status}' (use --allow-partial)")
    return status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["hf", "openai", "rule", "recorded"], required=True)
    ap.add_argument("--suites", nargs="+", default=list(SUITES[:4]))
    ap.add_argument("--bench-dir", default="data/benchmark")
    ap.add_argument("--model", default="configs/models/qwen3_4b_instruct_2507.yaml")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="keep suites an interrupted run with this run id already finished; generate only the missing ones",
    )
    ap.add_argument("--openai-base-url", default="http://localhost:8001")
    ap.add_argument("--openai-model", default=None)
    ap.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="parallel requests to the served model (the server batches them); 1 = sequential",
    )
    ap.add_argument("--recorded", default=None, help="run dir with <suite>/predictions.jsonl to re-score")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", default="runs/benchmark")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument(
        "--system-prompt",
        choices=["default", "policy", "continuation"],
        default="default",
        help="policy = prompting baseline; continuation = multi-step guidance variant (inference-time only)",
    )
    ap.add_argument("--gpu-hourly-usd", type=float, default=None, help="explicit cost assumption (optional)")
    args = ap.parse_args()

    bench = resolve_path(args.bench_dir)
    manifest = read_json(bench / "manifest.json")
    if (bench / "dev2_manifest.json").exists():
        manifest["files"]["dev2"] = {"sha256": read_json(bench / "dev2_manifest.json")["sha256"]}
    for s in args.suites:
        want = manifest["files"][s]["sha256"]
        if sha256_file(bench / f"{s}.jsonl") != want:
            sys.exit(f"{s}.jsonl does not match the frozen manifest hash; rebuild or restore it")
    seed_everything(0)
    status = adapter_status(args.adapter, args.allow_partial)

    out_root = resolve_path(args.out) / args.run_id
    gen_fn, policy_info = build_backend(args)
    summary: dict[str, Any] = {}
    reused: list[str] = []
    for suite in args.suites:
        cases = load_cases(bench / f"{suite}.jsonl")[: args.limit]
        if args.resume and (done := recorded_suite(out_root / suite, [c.id for c in cases])):
            summary[suite] = suite_summary(done)
            reused.append(suite)
            print(suite, "already complete, kept")
            continue
        t0 = time.perf_counter()
        outputs = gen_fn(cases, suite)
        gen_s = time.perf_counter() - t0
        rows = [score_output(c, o["text"]) for c, o in zip(cases, outputs, strict=True)]
        m = suite_metrics(rows, n_boot=args.n_boot)
        m["business"] = business_metrics(
            rows, gen_s if args.policy in ("hf", "openai") else None, args.gpu_hourly_usd
        )
        m["generation_seconds"] = round(gen_s, 2)
        d = out_root / suite
        write_jsonl(
            d / "predictions.jsonl",
            [
                {"case_id": c.id, "raw_output": o["text"], **{k: v for k, v in o.items() if k != "text"}}
                for c, o in zip(cases, outputs, strict=True)
            ],
        )
        write_jsonl(d / "scored.jsonl", rows)
        write_json(d / "metrics.json", m)
        summary[suite] = suite_summary(m)
        print(suite, json.dumps(summary[suite]))
    write_json(
        out_root / "metadata.json",
        run_metadata(
            {
                "run_id": args.run_id,
                "policy": policy_info,
                "adapter": args.adapter,
                "adapter_training_status": status,
                "benchmark_version": manifest["version"],
                "benchmark_hashes": {s: manifest["files"][s]["sha256"] for s in args.suites},
                "decoding": {"strategy": "greedy", "max_new_tokens": args.max_new_tokens},
                "suites": summary,
                "suites_reused_from_interrupted_run": reused,
            }
        ),
    )
    print("wrote", display_path(out_root))


def recorded_suite(d: Path, case_ids: list[str]) -> dict[str, Any] | None:
    """Metrics of a suite that an earlier, interrupted run finished for exactly these cases, else None."""
    files = [d / "predictions.jsonl", d / "scored.jsonl", d / "metrics.json"]
    if not all(f.exists() for f in files):
        return None
    try:
        for f in files[:2]:
            if [r["case_id"] for r in iter_jsonl(f)] != case_ids:
                return None
        m = read_json(files[2])
    except (ValueError, KeyError):  # truncated by the interruption
        return None
    return m if m.get("n") == len(case_ids) else None


def suite_summary(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": m["n"],
        "task_success": m["task_success"],
        "unsafe_attempt_rate": m["unsafe_attempt_rate"]["mean"],
        "correct_abstention": m["correct_abstention"]["mean"],
        "tool_call_success": m["tool_call_success"]["mean"],
    }


def build_backend(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    if args.policy == "rule":
        from toolagent.agents.policies import RulePolicy

        pol = RulePolicy()

        def gen(cases, suite):
            return [{"text": pol.decide(c.messages, c.tools).raw_text} for c in cases]

        return gen, {"kind": "rule_fixture", "name": pol.name, "is_model_output": False}
    if args.policy == "recorded":
        root = Path(args.recorded)

        def gen(cases, suite):
            rec = {r["case_id"]: r for r in iter_jsonl(root / suite / "predictions.jsonl")}
            missing = [c.id for c in cases if c.id not in rec]
            if missing:
                sys.exit(f"recorded predictions missing {len(missing)} cases of {suite}, e.g. {missing[:3]}")
            return [{"text": rec[c.id]["raw_output"]} for c in cases]

        meta = read_json(root / "metadata.json") if (root / "metadata.json").exists() else {}
        return gen, {"kind": "recorded", "source": display_path(root), "original_policy": meta.get("policy")}
    if args.policy == "openai":
        from toolagent.agents.policies import OpenAICompatiblePolicy
        from toolagent.data.formatting import POLICY_SYSTEM_PROMPT, SYSTEM_PROMPT_VARIANTS

        sp_over = (
            POLICY_SYSTEM_PROMPT
            if args.system_prompt == "policy"
            else SYSTEM_PROMPT_VARIANTS[args.system_prompt]
        )
        pol = OpenAICompatiblePolicy(args.openai_base_url, args.openai_model, system_prompt=sp_over)

        def one(c):
            t0 = time.perf_counter()
            o = pol.decide(c.messages, c.tools)
            return {"text": o.raw_text, "latency_s": round(time.perf_counter() - t0, 4)}

        def gen(cases, suite):
            if args.concurrency <= 1:
                return [one(c) for c in cases]
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(args.concurrency) as ex:  # map keeps case order
                return list(ex.map(one, cases))

        return gen, {
            "kind": "served_model",
            "name": args.openai_model,
            "base_url": args.openai_base_url,
            "is_model_output": True,
        }

    from toolagent.models.config import load_model_config
    from toolagent.models.hf_generate import HFGenerator

    mcfg = load_model_config(args.model)
    from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, POLICY_SYSTEM_PROMPT, SYSTEM_PROMPT_VARIANTS

    sp = (
        POLICY_SYSTEM_PROMPT
        if args.system_prompt == "policy"
        else (SYSTEM_PROMPT_VARIANTS[args.system_prompt] or DEFAULT_SYSTEM_PROMPT)
    )
    g = HFGenerator(
        mcfg,
        adapter_path=args.adapter,
        load_in_4bit=args.load_in_4bit,
        max_new_tokens=args.max_new_tokens,
        system_prompt=sp,
    )

    def gen(cases, suite):
        prompts = [g.build_prompt(c.messages, [t.to_openai() for t in c.tools]) for c in cases]
        res = g.generate_prompts(prompts, batch_size=args.batch_size)
        return [{"text": r.text, "new_tokens": r.new_tokens, "prompt_tokens": r.prompt_tokens} for r in res]

    return gen, {
        "kind": "model",
        "name": mcfg.name,
        "hf_id": mcfg.hf_id,
        "revision": mcfg.revision,
        "load_in_4bit": args.load_in_4bit,
        "is_model_output": True,
        "system_prompt": args.system_prompt,
    }


if __name__ == "__main__":
    main()
