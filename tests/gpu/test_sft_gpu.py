"""GPU integration tests (run on a GPU node: pytest -m gpu tests/gpu). Not run in CI."""

import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch


def test_tiny_lora_sft_trains_saves_and_reloads(tmp_path, cuda):
    from toolagent.training.config import load_sft_config
    from toolagent.training.sft import run_sft

    cfg = load_sft_config("configs/training/sft_lora_smoke.yaml")
    cfg.data.max_train_examples = 64
    cfg.data.max_eval_examples = 8
    cfg.train.max_steps = 6
    cfg.train.eval_steps = 3
    cfg.train.save_steps = 3
    cfg.profile.enabled = False
    summary = run_sft(cfg, run_dir=tmp_path / "run")
    assert summary["status"] == "completed" and summary["global_steps"] == 6
    assert summary["train_loss_final_avg"] > 0 and summary["memory"]["peak"]["peak_allocated_gib"] > 0
    adapter = tmp_path / "run" / "adapter"
    assert (adapter / "adapter_config.json").exists()
    # reload in a *fresh process*
    out = subprocess.run(
        [sys.executable, "scripts/train/verify_adapter.py", "--model", cfg.model, "--adapter", str(adapter)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(out.stdout[out.stdout.index("{") :])
    assert report["lora_B_nonzero"] > 0


def test_resume_from_checkpoint(tmp_path, cuda):
    from toolagent.training.config import load_sft_config
    from toolagent.training.sft import run_sft

    cfg = load_sft_config("configs/training/sft_lora_smoke.yaml")
    cfg.data.max_train_examples = 64
    cfg.data.max_eval_examples = 8
    cfg.train.eval_steps = 100
    cfg.train.save_steps = 2
    cfg.profile.enabled = False
    cfg.train.max_steps = 4
    run_sft(cfg, run_dir=tmp_path / "run")
    cfg.train.max_steps = 6
    summary = run_sft(cfg, run_dir=tmp_path / "run")  # resumes from checkpoint-4
    assert summary["global_steps"] == 6
