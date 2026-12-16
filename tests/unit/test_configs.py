"""All committed configs must load and reference existing files."""

import glob

import pytest

from toolagent.common.io import REPO_ROOT, load_yaml, resolve_path
from toolagent.models.config import load_model_config
from toolagent.training.config import load_sft_config


@pytest.mark.parametrize("path", sorted(glob.glob(str(REPO_ROOT / "configs/training/*.yaml"))))
def test_training_configs_load(path):
    cfg = load_sft_config(path)
    m = load_model_config(cfg.model)
    assert len(m.revision) == 40, "model revisions must be pinned commit SHAs"
    assert cfg.data.train_subset in {"p010", "p025", "p050", "p100"}
    if cfg.method == "qlora":
        assert cfg.train.optim.startswith("paged_") or "8bit" in cfg.train.optim


@pytest.mark.parametrize("path", sorted(glob.glob(str(REPO_ROOT / "configs/models/*.yaml"))))
def test_model_configs_pinned(path):
    m = load_model_config(path)
    assert len(m.revision) == 40 and m.license == "apache-2.0"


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
