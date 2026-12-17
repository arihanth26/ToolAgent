"""Bundle what the final analysis needs from the cluster: scores, metrics, manifests and integrity checks.

    python scripts/experiments/package_results.py --ta-root ~/scratch/toolagent --out results.tar.gz

Read-only with respect to the runs. Model replies to the synthetic benchmark are included so they can be re-scored.
No weights, prompts or checkpoints are included. Every adapter is checked on the spot: the safetensors file must be
exactly as long as its header says.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import struct
import subprocess
import tarfile
from pathlib import Path

KEEP = {
    "scored.jsonl",
    "predictions.jsonl",
    "metrics.json",
    "metadata.json",
    "summary.json",
    "run_meta.json",
    "manifest.json",
    "hf_generation.json",
    "serving.json",
}


def adapter_check(path: Path) -> dict:
    size = path.stat().st_size
    try:
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        tensors = [v for k, v in header.items() if k != "__metadata__"]
        ok = 8 + n + max(t["data_offsets"][1] for t in tensors) == size
        return {"ok": ok, "tensors": len(tensors), "bytes": size}
    except (ValueError, KeyError, struct.error) as e:
        return {"ok": False, "error": type(e).__name__, "bytes": size}


def collect(ta_root: Path) -> tuple[list[Path], dict]:
    files, adapters = [], {}
    for d, dirs, names in os.walk(ta_root / "runs"):
        dirs[:] = [x for x in dirs if not x.startswith("checkpoint")]
        for n in names:
            p = Path(d) / n
            if n in KEEP or p.parent.name in ("selection", "status"):
                files.append(p)
            elif n == "adapter_model.safetensors":
                adapters[str(p.parent.relative_to(ta_root))] = adapter_check(p)
    files += sorted(ta_root.glob("repo/data/processed/preferences/*/manifest.json"))
    return sorted(files), adapters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ta-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="2026-12-16", help="first day of the sacct job table")
    a = ap.parse_args()
    ta = Path(a.ta_root).expanduser()
    files, adapters = collect(ta)
    fmt = "JobID,JobName,State,ExitCode,Submit,Start,End,ElapsedRaw,TimelimitRaw,AllocTRES,MaxRSS"
    sacct = ""
    if shutil.which("sacct"):
        cmd = ["sacct", "-X", "-P", "-S", a.since, f"--format={fmt}"]
        sacct = subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
    extra = {"adapters.json": json.dumps(adapters, indent=1), "sacct.psv": sacct}
    with tarfile.open(a.out, "w:gz") as tar:
        for f in files:
            tar.add(f, arcname=str(f.relative_to(ta)))
        for name, text in extra.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    bad = [k for k, v in adapters.items() if not v["ok"]]
    print(f"{len(files)} files, {len(adapters)} adapters checked, {len(bad)} bad {bad}")
    print(f"{a.out}: {Path(a.out).stat().st_size / 2**20:.2f} MiB")


if __name__ == "__main__":
    main()
