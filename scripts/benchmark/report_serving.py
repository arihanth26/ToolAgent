"""Aggregate serving benchmark summaries (vLLM / HF) into a markdown report + a JSON for the dashboard.

    python scripts/benchmark/report_serving.py --inputs $TA_ROOT/runs/serving/*/summary.json \
        --hf $TA_ROOT/runs/serving/hf/hf_generation.json --out reports/serving

Inputs marked ``"synthetic": true`` are rejected unless --allow-synthetic is given (tests only), and the
output is then labeled SYNTHETIC in every table and file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from toolagent.common.io import read_json, write_json


def build_report(
    summaries: list[dict[str, Any]], hf: dict[str, Any] | None, synthetic: bool
) -> tuple[str, dict[str, Any]]:
    tag = " (SYNTHETIC - test data, not a measurement)" if synthetic else ""
    lines = [f"# Serving benchmark{tag}", ""]
    dash: dict[str, Any] = {"synthetic": synthetic, "configs": []}
    for s in summaries:
        for models, r in s["results"].items():
            label = f"{s['label']} / {models}"
            lines += [
                f"## {label}",
                "",
                "| concurrency | req/s | out tok/s | TTFT p50 | TTFT p95 | ITL p50 | ITL p95 | E2E p50 | E2E p99 | errors |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            rows = []
            for c, v in sorted(r["levels"].items(), key=lambda kv: int(kv[0])):
                t, i, e = v["ttft_s"], v["itl_s"], v["e2e_s"]
                lines.append(
                    f"| {c} | {v['requests_per_s']} | {v['output_tokens_per_s']} | {t.get('p50')} | {t.get('p95')} | {i.get('p50')} | {i.get('p95')} | {e.get('p50')} | {e.get('p99')} | {v['errors']} |"
                )
                rows.append(
                    {
                        "concurrency": int(c),
                        **{k: v[k] for k in ("requests_per_s", "output_tokens_per_s", "errors")},
                        "ttft_p50": t.get("p50"),
                        "ttft_p95": t.get("p95"),
                        "itl_p50": i.get("p50"),
                        "e2e_p50": e.get("p50"),
                        "e2e_p99": e.get("p99"),
                    }
                )
            gpu = r.get("gpu") or {}
            if gpu:
                lines += ["", f"GPU: {json.dumps(gpu)}"]
            lines.append("")
            dash["configs"].append(
                {"label": label, "rows": rows, "gpu": gpu, "max_tokens": s.get("max_tokens")}
            )
    if len(dash["configs"]) >= 2:
        single = [
            c
            for c in dash["configs"]
            if "," not in c["label"].split(" / ")[1] and "base" not in c["label"].split(" / ")[1]
        ]
        mixed = [c for c in dash["configs"] if "," in c["label"].split(" / ")[1]]
        if single and mixed:
            lines += [
                "## Adapter switching",
                "",
                "| concurrency | single-adapter tok/s | mixed-adapter tok/s | ratio |",
                "|---:|---:|---:|---:|",
            ]
            sm = {r["concurrency"]: r for r in single[0]["rows"]}
            for r in mixed[0]["rows"]:
                s0 = sm.get(r["concurrency"])
                if s0 and s0["output_tokens_per_s"]:
                    lines.append(
                        f"| {r['concurrency']} | {s0['output_tokens_per_s']} | {r['output_tokens_per_s']} | {round(r['output_tokens_per_s'] / s0['output_tokens_per_s'], 3)} |"
                    )
            lines.append("")
    if hf:
        lines += [
            "## Hugging Face generation (prefill vs decode)",
            "",
            "| variant | batch | prefill s | decode s/step | decode tok/s (total) |",
            "|---|---:|---:|---:|---:|",
        ]
        for var, r in hf["results"].items():
            for bs, v in r["by_batch_size"].items():
                lines.append(
                    f"| {var} | {bs} | {v['prefill_s']} | {v['decode_s_per_step']} | {v['decode_tokens_per_s_total']} |"
                )
        dash["hf"] = hf["results"]
        lines.append("")
    return "\n".join(lines), dash


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--hf", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-synthetic", action="store_true")
    args = ap.parse_args()
    sums = [read_json(p) for p in args.inputs]
    hf = read_json(args.hf) if args.hf else None
    synthetic = any(s.get("synthetic") for s in sums) or bool(hf and hf.get("synthetic"))
    if synthetic and not args.allow_synthetic:
        sys.exit("refusing to build a report from synthetic inputs (use --allow-synthetic in tests)")
    md, dash = build_report(sums, hf, synthetic)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("SERVING_SYNTHETIC.md" if synthetic else "SERVING.md")).write_text(md)
    write_json(out / ("serving_synthetic.json" if synthetic else "serving.json"), dash)


if __name__ == "__main__":
    main()
