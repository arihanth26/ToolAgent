"""Real SFT / DPO / GRPO / DDP code paths on CPU with a random tiny Qwen2 model (skipped without torch).

Run with the training extra installed:  pytest -m train tests/integration/test_training_cpu.py
These are code-path tests; the tiny model's outputs and losses mean nothing and are never reported.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytestmark = pytest.mark.train
REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "runs/smoke"


def _run(*args: str, torchrun: int = 0) -> None:
    exe = (
        [sys.executable]
        if not torchrun
        else [str(Path(sys.executable).parent / "torchrun"), "--standalone", f"--nproc_per_node={torchrun}"]
    )
    r = subprocess.run([*exe, *args], cwd=REPO, capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-3000:]


@pytest.fixture(scope="module", autouse=True)
def mixture_and_prefs():
    if not (REPO / "data/processed/mixtures/generic_domain_safety/train.jsonl").exists():
        pytest.skip(
            "build the mixture first: scripts/data/build_mixture.py --config configs/data/mixtures/generic_domain_safety.yaml"
        )
    if not (REPO / "data/processed/preferences/pref_v2/train.jsonl").exists():
        pytest.skip("build preferences first: scripts/data/build_preferences_v2.py")


@pytest.fixture(scope="module")
def sft_run():
    shutil.rmtree(SMOKE / "tiny-sft-cpu", ignore_errors=True)
    _run("scripts/train/train_sft.py", "--config", "configs/training/sft_tiny_cpu.yaml")
    return SMOKE / "tiny-sft-cpu"


def test_sft_completes_and_saves_reloadable_adapter(sft_run):
    s = json.loads((sft_run / "summary.json").read_text())
    assert s["status"] == "completed" and s["global_steps"] == 3 and s["mixture"] == "generic_domain_safety"
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from toolagent.models.config import load_model_config

    m = load_model_config("configs/models/tiny_qwen2_test.yaml")
    base = AutoModelForCausalLM.from_pretrained(m.hf_id, revision=m.revision)
    model = PeftModel.from_pretrained(base, str(sft_run / "adapter"))
    out = model(torch.tensor([[1, 2, 3]]))
    assert torch.isfinite(out.logits).all()


def test_dpo_reference_is_the_sft_adapter(sft_run):
    shutil.rmtree(SMOKE / "tiny-dpo-cpu", ignore_errors=True)
    _run("scripts/train/train_dpo.py", "--config", "configs/training/dpo_tiny_cpu.yaml")
    d = SMOKE / "tiny-dpo-cpu"
    s = json.loads((d / "summary.json").read_text())
    assert s["status"] == "completed"
    first = s["loss_curve"][0][1]
    assert abs(first - 0.6931) < 2e-3, "policy == reference at step 0 => DPO loss is ln 2"
    from safetensors.torch import load_file

    a, b = (
        load_file(str(sft_run / "adapter/adapter_model.safetensors")),
        load_file(str(d / "adapter/adapter_model.safetensors")),
    )
    assert set(a) == set(b), (
        "saved DPO adapter must be a drop-in replacement for the SFT adapter (no 'ref' copy)"
    )
    assert any((a[k] - b[k]).abs().max() > 0 for k in a), "DPO must have updated the policy adapter"


def test_grpo_runs_with_toolagent_rewards(sft_run):
    shutil.rmtree(SMOKE / "tiny-grpo-cpu", ignore_errors=True)
    _run("scripts/train/train_grpo.py", "--config", "configs/training/grpo_tiny_cpu.yaml")
    s = json.loads((SMOKE / "tiny-grpo-cpu/summary.json").read_text())
    assert s["status"] == "completed" and s["reward_preset"] == "execution_safety" and s["group_size"] == 4
    assert "rewards/toolagent_execution_safety_reward/mean" in s["reward_keys"]
    assert s["reward_curve"] and "frac_reward_zero_std" in s["reward_curve"][0]


def test_ddp_matches_single_process_gradient_accumulation():
    """Same global batch (2 x 2 accum x 1 proc == 2 x 1 accum x 2 procs) => identical weights after 3 steps."""
    for g in (1, 2):
        shutil.rmtree(SMOKE / f"tiny-ddp{g}-cpu", ignore_errors=True)
    _run("scripts/train/train_sft.py", "--config", "configs/training/sft_tiny_ddp1_cpu.yaml")
    _run("scripts/train/train_sft.py", "--config", "configs/training/sft_tiny_ddp2_cpu.yaml", torchrun=2)
    s2 = json.loads((SMOKE / "tiny-ddp2-cpu/summary.json").read_text())
    assert s2["world_size"] == 2 and s2["global_batch_size"] == 4
    from safetensors.torch import load_file

    a = load_file(str(SMOKE / "tiny-ddp1-cpu/adapter/adapter_model.safetensors"))
    b = load_file(str(SMOKE / "tiny-ddp2-cpu/adapter/adapter_model.safetensors"))
    assert max((a[k] - b[k]).abs().max().item() for k in a) < 1e-5
    assert all(a[k].abs().max() > 0 for k in a if "lora_B" in k)


def test_lora_composition_is_exact(tmp_path, sft_run):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from toolagent.models.config import load_model_config
    from toolagent.training.grpo import compose_lora_adapters

    m = load_model_config("configs/models/tiny_qwen2_test.yaml")
    first = sft_run / "adapter"
    second = SMOKE / "tiny-dpo-cpu/adapter"
    if not second.exists():
        pytest.skip("needs the DPO smoke adapter")
    compose_lora_adapters(first, second, tmp_path / "composed")
    x = torch.tensor([[5, 6, 7, 8]])
    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(m.hf_id, revision=m.revision, dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, str(first)).merge_and_unload()
    seq = PeftModel.from_pretrained(merged, str(second)).merge_and_unload()
    ref = seq(x).logits
    base2 = AutoModelForCausalLM.from_pretrained(m.hf_id, revision=m.revision, dtype=torch.float32)
    comp = PeftModel.from_pretrained(base2, str(tmp_path / "composed")).merge_and_unload()
    assert torch.allclose(comp(x).logits, ref, atol=1e-5)
