"""Focused unit and failure tests for the shared finetuning-labs core."""

from __future__ import annotations

import json

import pytest

from finetuning_labs.core import (
    build_shifted_sft_example,
    digest,
    export_chat_jsonl,
    run_manifest,
    saved_call,
    sft_row_to_messages,
    write_json,
)


class FakeChatTokenizer:
    """Minimal deterministic tokenizer for testing chat-template masking offline."""

    eos_token_id = 2

    def __init__(self, *, mutate_prefix: bool = False, supports_thinking_flag: bool = True):
        self.mutate_prefix = mutate_prefix
        self.supports_thinking_flag = supports_thinking_flag
        self.seen_enable_thinking: list[bool | None] = []

    def _encode_text(self, text: str) -> list[int]:
        return [10 + (ord(ch) % 200) for ch in text]

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
        **kwargs,
    ):
        if "enable_thinking" in kwargs:
            if not self.supports_thinking_flag:
                raise TypeError("unexpected keyword argument 'enable_thinking'")
            self.seen_enable_thinking.append(kwargs["enable_thinking"])
        assert tokenize is True and return_dict is False
        tokens = [1]
        for message in messages:
            role_id = {"system": 3, "user": 4, "assistant": 5}[message["role"]]
            tokens.append(role_id)
            tokens.extend(self._encode_text(message["content"]))
            tokens.append(self.eos_token_id)
        if add_generation_prompt:
            tokens.append(5)
        elif self.mutate_prefix:
            tokens[0] = 99
        return tokens


def test_sft_row_to_messages_accepts_three_field_and_chat_formats():
    three_field = {"system": "Be direct.", "user": "Fix this.", "assistant": "Fixed."}
    assert sft_row_to_messages(three_field) == [
        {"role": "system", "content": "Be direct."},
        {"role": "user", "content": "Fix this."},
        {"role": "assistant", "content": "Fixed."},
    ]
    chat = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi."},
        ]
    }
    assert sft_row_to_messages(chat) == chat["messages"]


@pytest.mark.parametrize(
    "bad_row",
    [
        {"system": "s", "user": "u", "assistant": "   "},
        {"system": "s", "user": "u"},
        {"messages": [{"role": "user", "content": "only user"}]},
        {"messages": [{"role": "assistant", "content": "no user"}]},
        {"messages": [{"role": "user", "content": "ok"}, {"role": "assistant", "content": ""}]},
    ],
)
def test_sft_row_to_messages_rejects_invalid_rows(bad_row):
    with pytest.raises(ValueError):
        sft_row_to_messages(bad_row)


def test_export_chat_jsonl_writes_manifest_and_rejects_empty(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        export_chat_jsonl([], tmp_path / "empty.jsonl")

    target = tmp_path / "train.jsonl"
    receipt = export_chat_jsonl(
        [{"system": "Sys", "user": "Prompt", "assistant": "Reply"}],
        target,
        metadata={"source": "unit-test"},
    )
    lines = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {
            "messages": [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Prompt"},
                {"role": "assistant", "content": "Reply"},
            ]
        }
    ]
    manifest = json.loads(target.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert receipt["row_count"] == 1
    assert manifest["jsonl_sha256"] == receipt["jsonl_sha256"]
    assert manifest["metadata"] == {"source": "unit-test"}


def test_build_shifted_sft_example_aligns_next_token_targets_and_weights():
    tokenizer = FakeChatTokenizer()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "AB"},
    ]
    example = build_shifted_sft_example(
        messages, tokenizer, max_seq_length=64, enable_thinking=False
    )
    prompt_tokens = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True
    )
    full_tokens = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    assert example["input_tokens"] == full_tokens[:-1]
    assert example["target_tokens"] == full_tokens[1:]
    assert len(example["weights"]) == len(full_tokens) - 1
    # Prompt tokens have weight 0; assistant tokens + EOS have weight 1.
    assert example["weights"][: len(prompt_tokens) - 1] == [0.0] * (len(prompt_tokens) - 1)
    assert example["weights"][len(prompt_tokens) - 1 :] == [1.0] * (
        len(full_tokens) - len(prompt_tokens)
    )
    assert tokenizer.seen_enable_thinking == [False, False]


def test_build_shifted_sft_example_rejects_overlength_and_prefix_mismatch():
    messages = [
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "done"},
    ]
    with pytest.raises(ValueError, match="max_seq_length"):
        build_shifted_sft_example(messages, FakeChatTokenizer(), max_seq_length=5)

    with pytest.raises(ValueError, match="prefix"):
        build_shifted_sft_example(
            messages, FakeChatTokenizer(mutate_prefix=True), max_seq_length=128
        )


def test_build_shifted_sft_example_falls_back_when_tokenizer_lacks_enable_thinking():
    tokenizer = FakeChatTokenizer(supports_thinking_flag=False)
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    example = build_shifted_sft_example(
        messages, tokenizer, max_seq_length=64, enable_thinking=False
    )
    assert sum(example["weights"]) > 0


def test_saved_call_and_run_manifest_reject_changed_requests(tmp_path):
    run_manifest(tmp_path, {"stage": "sft", "v": 1})
    run_manifest(tmp_path, {"stage": "sft", "v": 1})
    with pytest.raises(ValueError, match="run identity"):
        run_manifest(tmp_path, {"stage": "sft", "v": 2})

    calls = 0

    def invoke():
        nonlocal calls
        calls += 1
        return {"text": "ok"}

    path = tmp_path / "call.json"
    first = saved_call(path, {"k": 1}, invoke)
    second = saved_call(path, {"k": 1}, invoke)
    assert first == second and calls == 1
    assert digest({"k": 1}) == first["request_sha256"]

    write_json(tmp_path / "atomic.json", {"ok": True})
    assert json.loads((tmp_path / "atomic.json").read_text()) == {"ok": True}
