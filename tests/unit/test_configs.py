"""All committed configs must load and reference existing files."""

import glob

import pytest

from toolagent.alignment.rewards import PRESETS
from toolagent.common.io import REPO_ROOT, load_yaml, resolve_path
from toolagent.models.config import load_model_config
from toolagent.training.config import load_sft_config
from toolagent.training.dpo import load_dpo_config
from toolagent.training.grpo import load_grpo_config

TRAINING = sorted(glob.glob(str(REPO_ROOT / "configs/training/*.yaml")))


def _loader(path: str):
    name = path.rsplit("/", 1)[-1]
    if name.startswith("dpo_"):
        return load_dpo_config
    if name.startswith("grpo_"):
        return load_grpo_config
    return load_sft_config


@pytest.mark.parametrize("path", TRAINING)
def test_training_configs_load(path):
    cfg = _loader(path)(path)
    m = load_model_config(cfg.model)
    assert len(m.revision) == 40, "model revisions must be pinned commit SHAs"
    name = path.rsplit("/", 1)[-1]
    if name.startswith("sft_"):
        assert cfg.data.train_subset in {"p010", "p025", "p050", "p100"}
        if cfg.data.mixture:
            assert resolve_path(f"configs/data/mixtures/{cfg.data.mixture}.yaml").exists()
        if cfg.method == "qlora":
            assert cfg.train.optim.startswith("paged_") or "8bit" in cfg.train.optim
    if name.startswith("grpo_"):
        assert cfg.train.reward_preset in PRESETS
        assert cfg.train.per_device_train_batch_size % cfg.train.num_generations == 0
        assert cfg.init != "sft_adapter" or cfg.train.beta == 0


def test_experiment_controls_are_matched():
    """Configs compared within one experiment differ only in the independent variable."""

    def strip(d, *keys):
        d = dict(d)
        for k in ("run_name", "description", *keys):
            d.pop(k, None)
        return d

    mixes = [load_sft_config(p).model_dump() for p in TRAINING if "_mix_" in p]
    assert len(mixes) == 4
    ref = strip(mixes[0], "data")
    assert all(strip(m, "data") == ref for m in mixes)
    grpo = [
        load_grpo_config(p).model_dump()
        for p in TRAINING
        if p.endswith(tuple(f"grpo_qwen3_4b_{k}.yaml" for k in PRESETS))
    ]
    assert len(grpo) == 4
    for g in grpo:
        g["train"].pop("reward_preset")
    assert all(strip(g) == strip(grpo[0]) for g in grpo)
    dpo = [load_dpo_config(p).model_dump() for p in TRAINING if "dpo_qwen3_4b_beta" in p]
    for d in dpo:
        d["train"].pop("beta")
    assert len(dpo) == 3 and all(strip(d) == strip(dpo[0]) for d in dpo)
    ranks = [
        load_sft_config(p).model_dump()
        for p in TRAINING
        if p.endswith(("p050.yaml", "p050_r8.yaml", "p050_r32.yaml"))
    ]
    assert len(ranks) == 3 and all(
        strip(r, "lora", "experiment") == strip(ranks[0], "lora", "experiment") for r in ranks
    )
    for prefix, procs in (
        ("sft_lora_qwen3_4b_ddp", {"1gpu": 1, "2gpu": 2}),
        ("sft_tiny_ddp", {"1_cpu": 1, "2_cpu": 2}),
    ):
        ddp = {p: load_sft_config(p) for p in TRAINING if prefix in p}
        assert len(ddp) == 2
        gb = {
            p: c.train.per_device_train_batch_size
            * c.train.gradient_accumulation_steps
            * next(n for k, n in procs.items() if k in p)
            for p, c in ddp.items()
        }
        assert len(set(gb.values())) == 1, gb
        a, b = (c.model_dump() for c in ddp.values())
        for d in (a, b):
            for k in ("run_name", "description"):
                d.pop(k)
            d["train"].pop("gradient_accumulation_steps")
        assert a == b, (
            "DDP configs may differ only in gradient accumulation (and the launcher's process count)"
        )


@pytest.mark.parametrize("path", sorted(glob.glob(str(REPO_ROOT / "configs/models/*.yaml"))))
def test_model_configs_pinned(path):
    m = load_model_config(path)
    assert len(m.revision) == 40
    assert m.license == "apache-2.0" or m.name == "tiny-qwen2-test"  # test fixture, never reported


def test_dataset_config_pinned():
    cfg = load_yaml(REPO_ROOT / "configs/datasets/glaive_v2.yaml")
    assert len(cfg["source"]["revision"]) == 40 and len(cfg["source"]["sha256"]) == 64


def test_experiment_registry_consistent():
    reg = load_yaml(REPO_ROOT / "configs/experiments/registry.yaml")
    ids = [e["id"] for e in reg["experiments"]]
    assert len(ids) == len(set(ids))
    for e in reg["experiments"]:
        assert e["status"] in {"planned", "in_progress", "completed", "blocked"}
        for run in e.get("runs", []):
            if run.get("config"):
                assert resolve_path(run["config"]).exists(), run["config"]
            if run.get("status") == "completed":
                assert run.get("results"), f"completed run {run['id']} must point at results"
