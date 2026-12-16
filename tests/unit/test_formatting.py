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
