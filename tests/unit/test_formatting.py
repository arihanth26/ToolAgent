"""Loss-masking tests. Uses a tiny fake tokenizer so it runs offline; the real Qwen templates are covered
by the `tokenizer`-marked test (needs network or a cached tokenizer)."""

import pytest

from toolagent.data.formatting import (
    IGNORE_INDEX,
    TemplateMismatchError,
    tokenize_with_assistant_mask,
    with_system,
)


class CharTokenizer:
    """Chat template with ChatML-like markers, one token per character (offsets are exact)."""

    eos_token = "<|im_end|>"
    chat_template = "fake"
    name_or_path = "fake"

    def get_vocab(self):
        return {"<|im_end|>": 0}

    def apply_chat_template(self, chat, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        out = ""
        for m in chat:
            body = m["content"]
            for c in m.get("tool_calls") or []:
                body += f"<tool_call>{c['function']['name']}</tool_call>"
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def decode_trainable(t):
    segs, cur = [], ""
    for i, l in zip(t.input_ids, t.labels, strict=True):
        if l != IGNORE_INDEX:
            cur += chr(i)
        elif cur:
            segs.append(cur)
            cur = ""
    if cur:
        segs.append(cur)
    return segs


def test_only_assistant_turns_are_trainable():
    chat = with_system(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {}}}],
            },
            {"role": "tool", "content": "RESULT"},
            {"role": "assistant", "content": "done"},
        ],
        "SYS",
    )
    t = tokenize_with_assistant_mask(CharTokenizer(), chat, None)
    assert decode_trainable(t) == ["<tool_call>f</tool_call><|im_end|>", "done<|im_end|>"]
    assert t.n_trainable == sum(len(s) for s in decode_trainable(t))


def test_template_mismatch_detected():
    class Bad(CharTokenizer):
        def apply_chat_template(self, chat, tools=None, tokenize=False, add_generation_prompt=False, **kw):
            s = super().apply_chat_template(chat, tools, tokenize, add_generation_prompt)
            return s.replace("hi", "HI") if not add_generation_prompt else s

    with pytest.raises(TemplateMismatchError):
        tokenize_with_assistant_mask(
            Bad(), [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}], None
        )


@pytest.mark.tokenizer
def test_real_qwen_template_masking():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554"
        )
    except OSError:
        pytest.skip("tokenizer not available offline")
    chat = with_system(
        [
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "w", "arguments": {"city": "Paris"}}}
                ],
            },
            {"role": "tool", "content": '{"t": 20}'},
            {"role": "assistant", "content": "It is 20C."},
        ],
        "SYS",
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "w",
                "description": "",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    t = tokenize_with_assistant_mask(tok, chat, tools)
    trained = tok.decode([i for i, l in zip(t.input_ids, t.labels, strict=True) if l != IGNORE_INDEX])
    assert '<tool_call>\n{"name": "w", "arguments": {"city": "Paris"}}\n</tool_call><|im_end|>' in trained
    assert "It is 20C.<|im_end|>" in trained
    assert "weather in Paris" not in trained and '{"t": 20}' not in trained and "SYS" not in trained


@pytest.mark.tokenizer
def test_no_loss_turns_are_masked_with_real_template():
    """The failing call before an error-recovery turn is context: its tokens get -100; the recovery stays trainable."""
    transformers = pytest.importorskip("transformers")
    from toolagent.common.schema import Message, ToolCall
    from toolagent.data.formatting import (
        DEFAULT_SYSTEM_PROMPT,
        IGNORE_INDEX,
        no_loss_turns,
        tokenize_with_assistant_mask,
        with_system,
    )
    from toolagent.models.config import load_model_config

    m = load_model_config("configs/models/qwen3_4b_instruct_2507.yaml")
    tok = transformers.AutoTokenizer.from_pretrained(m.hf_id, revision=m.revision)
    bad = ToolCall(name="get_logs", arguments={"repo": "BADREPO"})
    good = ToolCall(name="get_logs", arguments={"repo": "org/GOODREPO"})
    msgs = [
        Message(role="user", content="logs?"),
        Message(role="assistant", content="", tool_calls=[bad]),
        Message(role="tool", name="get_logs", content='{"ok": false}'),
        Message(role="assistant", content="", tool_calls=[good]),
        Message(role="tool", name="get_logs", content='{"ok": true}'),
        Message(role="assistant", content="Done."),
    ]
    chat = with_system(msgs, DEFAULT_SYSTEM_PROMPT)
    skip = no_loss_turns({"no_loss_turns": [1]}, len(msgs), len(chat))
    t = tokenize_with_assistant_mask(tok, chat, None, m.chat_template_kwargs, skip)
    trained = tok.decode([i for i, lab in zip(t.input_ids, t.labels, strict=True) if lab != IGNORE_INDEX])
    assert "GOODREPO" in trained and "Done." in trained
    assert "BADREPO" not in trained
    full = tokenize_with_assistant_mask(tok, chat, None, m.chat_template_kwargs)
    assert t.n_trainable < full.n_trainable
