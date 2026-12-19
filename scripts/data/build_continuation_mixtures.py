"""Build the two Phase-3B training mixtures from the existing SFT mixture and the continuation data.

    python scripts/data/build_continuation_mixtures.py

* ``cont_treat``: R existing gds_s35 training rows (replay) + all N continuation training rows.
* ``cont_ctrl`` : the SAME R replay rows + N *additional* gds_s35 training rows, so both arms see the same number of
  examples (the same number of optimizer steps), the same replay, the same hyperparameters and the same validation file.
  The only difference is whether the N extra examples are new continuation trajectories or more of the original mixture.
* Validation (identical for both arms): all continuation validation scenarios + K gds_s35 validation rows.

The replay selection is deterministic (sha256 of the example id), so a rebuild gives identical files. Token budgets are
NOT equal (continuation trajectories are longer); the builder reports character totals so that the difference is on record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from toolagent.common.io import iter_jsonl, resolve_path, sha256_file, write_json, write_jsonl
from toolagent.common.schema import Example
from toolagent.data.split import unit_hash

SEED = 11


def load(path: Path) -> list[Example]:
    return [Example(**r) for r in iter_jsonl(path)]


def _chars(rows: list[Example]) -> int:
    return sum(
        len(m.content or "") + len(json.dumps([c.model_dump() for c in (m.tool_calls or [])]))
        for e in rows
        for m in e.messages
    )


def build(
    base_dir: Path, cont_dir: Path, out_root: Path, n_replay: int, n_val_replay: int, names: tuple[str, str]
) -> dict[str, Any]:
    base_train = sorted(load(base_dir / "train.jsonl"), key=lambda e: unit_hash(SEED, e.id))
    base_val = sorted(load(base_dir / "validation.jsonl"), key=lambda e: unit_hash(SEED, e.id))
    cont_train = load(cont_dir / "train.jsonl")
    cont_val = load(cont_dir / "val.jsonl")
    n_cont = len(cont_train)
    if n_replay + n_cont > len(base_train):
        raise ValueError(f"not enough base rows: need {n_replay + n_cont}, have {len(base_train)}")

    replay = base_train[:n_replay]
    extra = base_train[n_replay : n_replay + n_cont]
    val = [*cont_val, *base_val[:n_val_replay]]

    ids = {
        "replay": {e.id for e in replay},
        "extra": {e.id for e in extra},
        "cont_train": {e.id for e in cont_train},
        "cont_val": {e.id for e in cont_val},
        "base_val": {e.id for e in base_val},
    }
    assert not ids["replay"] & ids["extra"], "control extra rows overlap the replay rows"
    assert not (ids["replay"] | ids["extra"]) & ids["base_val"], "training rows overlap base validation"
    assert not ids["cont_train"] & (ids["replay"] | ids["extra"] | ids["base_val"]), (
        "id collision with base data"
    )
    assert not ids["cont_train"] & ids["cont_val"]
    assert all(e.id.startswith("cont-") for e in [*cont_train, *cont_val])
    assert not any(e.id.startswith("cont-") for e in [*base_train, *base_val])

    treat_name, ctrl_name = names
    arms = {treat_name: [*replay, *cont_train], ctrl_name: [*replay, *extra]}
    manifest: dict[str, Any] = {
        "seed": SEED,
        "n_replay": len(replay),
        "n_added_per_arm": n_cont,
        "n_validation": len(val),
        "validation_composition": {
            "continuation": len(cont_val),
            "replay_from_gds_s35_validation": len(val) - len(cont_val),
        },
        "arms": {},
    }
    for name, rows in arms.items():
        out = out_root / name
        write_jsonl(out / "train.jsonl", rows)
        write_jsonl(out / "validation.jsonl", val)
        by_src: dict[str, int] = {}
        for e in rows:
            by_src[e.source] = by_src.get(e.source, 0) + 1
        manifest["arms"][name] = {
            "n_train": len(rows),
            "by_source": dict(sorted(by_src.items())),
            "chars_total": _chars(rows),
            "chars_added_part": _chars(cont_train if name == treat_name else extra),
            "sha256": {
                "train": sha256_file(out / "train.jsonl"),
                "validation": sha256_file(out / "validation.jsonl"),
            },
            "ids_sha256": __import__("hashlib").sha256("\n".join(e.id for e in rows).encode()).hexdigest(),
        }
        write_json(out / "manifest.json", manifest["arms"][name])
    a, b = manifest["arms"][treat_name], manifest["arms"][ctrl_name]
    manifest["added_chars_ratio_treat_over_ctrl"] = round(
        a["chars_added_part"] / max(1, b["chars_added_part"]), 3
    )
    manifest["shared_rows_between_arms"] = len(ids["replay"])
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/processed/mixtures/gds_s35")
    ap.add_argument("--cont", default="data/processed/continuation")
    ap.add_argument("--out-root", default="data/processed/mixtures")
    ap.add_argument("--n-replay", type=int, default=1500)
    ap.add_argument("--n-val-replay", type=int, default=150)
    ap.add_argument("--report", default="reports/reliability/continuation_data/mixtures.json")
    a = ap.parse_args()
    m = build(
        resolve_path(a.base),
        resolve_path(a.cont),
        resolve_path(a.out_root),
        a.n_replay,
        a.n_val_replay,
        ("cont_treat", "cont_ctrl"),
    )
    rp = resolve_path(a.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    write_json(rp, m)
    print(json.dumps({k: v for k, v in m.items() if k != "arms"}, indent=1))
    for k, v in m["arms"].items():
        print(k, v["n_train"], v["by_source"], "chars", v["chars_total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
