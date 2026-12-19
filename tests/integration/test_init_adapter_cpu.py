"""run_sft with ``init_adapter`` and grouped validation loss, on a locally built random Qwen2 (no downloads).

Only the tokenizer, model loading and tokenization are replaced; the PEFT loading, the trainer, grouped evaluation, the
hash guard and the summary are the real code. Skipped without torch/trl/peft.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
peft = pytest.importorskip("peft")
pytestmark = pytest.mark.train

from toolagent.common.schema import Example, Message  # noqa: E402
from toolagent.training import sft as sft_mod  # noqa: E402
from toolagent.training.config import SFTRunConfig  # noqa: E402


def _tiny_model(tmp: Path) -> Path:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    d = tmp / "base"
    Qwen2ForCausalLM(cfg).save_pretrained(d)
    return d


def _tok() -> Any:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1, **{f"t{i}": i for i in range(2, 64)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>")
    fast.chat_template = "x"
    return fast


def _rows(n: int, seed: int) -> list[dict[str, list[int]]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        ids = [rng.randrange(2, 60) for _ in range(rng.randrange(12, 24))]
        out.append({"input_ids": ids, "labels": [-100] * 6 + ids[6:]})
    return out


def _example(i: str) -> Example:
    return Example(
        id=i,
        source="t",
        source_revision="x",
        source_index=0,
        tools=[],
        messages=[Message(role="user", content="hi")],
    )


@pytest.fixture()
def patched(tmp_path, monkeypatch):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = _tiny_model(tmp_path)
    # an "existing SFT adapter" to start from
    m = AutoModelForCausalLM.from_pretrained(base)
    m = get_peft_model(
        m,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    for n, p in m.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)  # non-trivial adapter so "unchanged" is a real check
    init = tmp_path / "init_adapter"
    m.save_pretrained(init)

    mcfg = SimpleNamespace(
        hf_id=str(base),
        revision=None,
        name="tiny",
        chat_template_kwargs={},
        attn_implementation="eager",
        lora_target_modules=["q_proj", "v_proj"],
        model_dump=lambda: {"name": "tiny"},
    )
    monkeypatch.setattr(sft_mod, "load_model_config", lambda p: mcfg)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: _tok())
    ex = {
        "train": [_example(f"cont-{i}") for i in range(12)] + [_example(f"dom-{i}") for i in range(12)],
        "validation": [_example(f"cont-v{i}") for i in range(5)] + [_example(f"dom-v{i}") for i in range(5)],
    }
    monkeypatch.setattr(sft_mod, "load_split", lambda cfg, split: ex[split])

    def fake_tokenize(examples, tok, max_len, kw, cache):
        rows = _rows(len(examples), len(examples))
        return rows, {
            "kept": len(rows),
            "too_long": 0,
            "no_trainable": 0,
            "trainable_tokens": 1,
            "total_tokens": 2,
        }

    monkeypatch.setattr(sft_mod, "tokenize_examples", fake_tokenize)
    return tmp_path, init


def _cfg(tmp: Path, init: Path | None, groups: bool) -> SFTRunConfig:
    return SFTRunConfig(
        run_name="t",
        model="configs/models/tiny_qwen2_test.yaml",
        output_root=str(tmp / "runs"),
        init_adapter=str(init) if init else None,
        data={
            "mixture": "m",
            "max_seq_len": 64,
            **({"eval_groups": {"cont": "cont-", "replay": ""}} if groups else {}),
        },
        train={
            "max_steps": 3,
            "per_device_train_batch_size": 2,
            "per_device_eval_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 1e-3,
            "bf16": False,
            "gradient_checkpointing": False,
            "group_by_length": False,
            "optim": "adamw_torch",
            "logging_steps": 1,
            "eval_steps": 3,
            "save_steps": 100,
            "dataloader_pin_memory": False,
        },
    )


def test_continues_from_init_adapter_without_modifying_it(patched):
    from safetensors.torch import load_file

    tmp, init = patched
    before = load_file(str(init / "adapter_model.safetensors"))
    s = sft_mod.run_sft(_cfg(tmp, init, groups=True))
    assert s["status"] == "completed" and s["global_steps"] == 3
    assert s["init_adapter"]["unchanged_after_training"] is True
    assert s["init_adapter"]["weights_sha256"] != s["adapter_fingerprint"]["weights_sha256"]
    # init adapter file is byte-identical in content
    after_init = load_file(str(init / "adapter_model.safetensors"))
    assert all(torch.equal(before[k], after_init[k]) for k in before)
    # the new adapter started from it (same keys, rank 4 inherited from the init adapter, not the config default 16)
    new = load_file(str(Path(s["adapter"]["path"]) / "adapter_model.safetensors"))
    assert set(new) == set(before)
    assert json.loads((Path(s["adapter"]["path"]) / "adapter_config.json").read_text())["r"] == 4
    assert any(not torch.equal(before[k], new[k]) for k in before), "training must have moved the weights"
    # grouped validation loss
    assert set(s["eval_loss_by_group"]) == {"cont", "replay"}
    assert all(v["final"] == v["final"] for v in s["eval_loss_by_group"].values())  # not NaN
    assert s["data"]["eval"]["groups"]["cont"]["n"] == 5 and s["data"]["eval"]["groups"]["replay"]["n"] == 5


def test_without_init_adapter_behaves_as_before(patched):
    tmp, _ = patched
    s = sft_mod.run_sft(_cfg(tmp, None, groups=False))
    assert s["status"] == "completed" and s["init_adapter"] is None
    assert s["eval_loss_final"] == s["eval_loss_final"]
    assert s["eval_loss_by_group"] == {}


def test_split_eval_groups_assigns_each_example_once():
    exs = [_example(i) for i in ["cont-a", "dom-b", "cont-c", "glaive-d"]]
    g = sft_mod.split_eval_groups(exs, {"cont": "cont-", "replay": ""})
    assert [e.id for e in g["cont"]] == ["cont-a", "cont-c"]
    assert [e.id for e in g["replay"]] == ["dom-b", "glaive-d"]
