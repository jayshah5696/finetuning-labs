"""Focused unit and failure tests for the shared Tinker SFT and GRPO provider."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from finetuning_labs.core import export_chat_jsonl
from finetuning_labs.tinker import (
    TINKER_FREE_MODELS,
    TinkerGRPOConfig,
    TinkerSFTConfig,
    build_grpo_datum,
    compute_grpo_advantages,
    resolve_tinker_preset,
    run_tinker_grpo,
    run_tinker_sft,
    validate_tinker_grpo_config,
    validate_tinker_sft_config,
)


class _FakeTokenizer:
    eos_token_id = 2

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
        **kwargs,
    ):
        tokens = [1]
        for message in messages:
            tokens.append({"system": 3, "user": 4, "assistant": 5}[message["role"]])
            tokens.extend(10 + (ord(ch) % 200) for ch in message["content"])
            tokens.append(self.eos_token_id)
        if add_generation_prompt:
            tokens.append(5)
        return tokens

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(65 + (t % 26)) for t in tokens if t != self.eos_token_id)


@dataclass
class _FakeFuture:
    value: object

    def result(self, timeout=None):
        return self.value


class _FakeSampler:
    def __init__(self, responses):
        self._responses = responses
        self.calls = 0

    def sample(self, *, prompt, num_samples, sampling_params):
        self.calls += 1
        seqs = self._responses[:num_samples]
        return _FakeFuture(SimpleNamespace(sequences=seqs))


class _FakeTrainingClient:
    def __init__(self, *, base_model: str, rank: int, sampler: _FakeSampler | None = None):
        self.base_model = base_model
        self.rank = rank
        self.sampler = sampler
        self.fwdbwd_calls = []
        self.optim_calls = []
        self.saved = []

    def forward_backward(self, data, loss_fn="cross_entropy"):
        self.fwdbwd_calls.append((loss_fn, list(data)))
        return _FakeFuture(SimpleNamespace(metrics={"loss:mean": 0.42}))

    def forward(self, data, loss_fn="cross_entropy"):
        return _FakeFuture(SimpleNamespace(metrics={"loss:mean": 0.35}))

    def optim_step(self, optim_params):
        self.optim_calls.append(optim_params.learning_rate)
        return _FakeFuture(SimpleNamespace(metrics={"grad_norm": 0.2}))

    def save_weights_for_sampler(self, name: str):
        self.saved.append(name)
        return _FakeFuture(SimpleNamespace(path=f"tinker://run-1/sampler_weights/{name}"))

    def save_weights_and_get_sampling_client(self, name: str):
        self.saved.append(name)
        return self.sampler


class _FakeServiceClient:
    def __init__(self, sampler: _FakeSampler | None = None):
        self.sampler = sampler
        self.training_client: _FakeTrainingClient | None = None
        self.closed = False

    def create_lora_training_client(self, *, base_model: str, rank: int = 32, seed=None):
        self.training_client = _FakeTrainingClient(
            base_model=base_model, rank=rank, sampler=self.sampler
        )
        return _FakeFuture(self.training_client)

    def close(self):
        self.closed = True


def _fake_tinker_module():
    return SimpleNamespace(
        Datum=lambda *, model_input, loss_fn_inputs: {
            "model_input": model_input,
            "loss_fn_inputs": loss_fn_inputs,
        },
        ModelInput=SimpleNamespace(
            from_ints=lambda *, tokens: {"tokens": list(tokens)},
            __call__=lambda *, chunks: {"chunks": chunks},
        ),
        TensorData=lambda *, data, dtype, shape: {"data": data, "dtype": dtype, "shape": shape},
        AdamParams=lambda *, learning_rate, weight_decay=0.0: SimpleNamespace(
            learning_rate=learning_rate, weight_decay=weight_decay
        ),
        SamplingParams=lambda *, max_tokens, temperature=0.8, stop=None: SimpleNamespace(
            max_tokens=max_tokens, temperature=temperature, stop=stop
        ),
        types=SimpleNamespace(
            EncodedTextChunk=lambda *, tokens: {"tokens": tokens},
            ModelInput=lambda *, chunks: {"chunks": chunks},
        ),
    )


def test_tinker_presets_and_validation():
    preset = resolve_tinker_preset("inkling-2-mini")
    assert preset["base_model"] == "thinkingmachines/Inkling-2-Mini"
    assert "inkling-2-mini" in TINKER_FREE_MODELS

    with pytest.raises(ValueError, match="Unknown"):
        resolve_tinker_preset("unknown-model")

    over_cap = TinkerSFTConfig(
        base_model="thinkingmachines/Inkling-2-Mini",
        tokenizer_model="thinkingmachines/Inkling-2-Mini",
        max_seq_length=131072,
        free_tier=True,
    )
    with pytest.raises(ValueError, match="65536"):
        validate_tinker_sft_config(over_cap)

    bad_group = TinkerGRPOConfig(
        base_model="thinkingmachines/Inkling-2-Mini",
        tokenizer_model="thinkingmachines/Inkling-2-Mini",
        group_size=1,
    )
    with pytest.raises(ValueError, match="group_size"):
        validate_tinker_grpo_config(bad_group)


def test_compute_grpo_advantages_handles_normal_and_zero_variance_groups():
    adv = compute_grpo_advantages([0.0, 1.0, 0.5, 0.5])
    assert sum(adv) == pytest.approx(0.0, abs=1e-6)
    assert adv[1] > adv[2] > adv[0]

    flat = compute_grpo_advantages([0.5, 0.5, 0.5])
    assert flat == [0.0, 0.0, 0.0]


def test_build_grpo_datum_uses_only_rl_keys_and_masks_prompt():
    mod = _fake_tinker_module()
    datum = build_grpo_datum(
        prompt_tokens=[1, 3, 4],
        completion_tokens=[20, 21, 2],
        completion_logprobs=[-0.5, -0.2, -0.1],
        advantage=1.25,
        tinker_module=mod,
    )
    inputs = datum["loss_fn_inputs"]
    assert set(inputs) == {"target_tokens", "logprobs", "advantages"}
    assert "weights" not in inputs
    assert inputs["target_tokens"]["data"] == [3, 4, 20, 21, 2]
    assert inputs["logprobs"]["data"] == [0.0, 0.0, -0.5, -0.2, -0.1]
    assert inputs["advantages"]["data"] == [0.0, 0.0, 1.25, 1.25, 1.25]


def test_run_tinker_sft_dry_run_and_live_loop(tmp_path, monkeypatch):
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    train_path = tmp_path / "train.jsonl"
    export_chat_jsonl(
        [{"system": "S", "user": f"U{i}", "assistant": f"A{i}"} for i in range(4)],
        train_path,
    )
    cfg = TinkerSFTConfig(
        base_model="thinkingmachines/Inkling-2-Mini",
        tokenizer_model="thinkingmachines/Inkling-2-Mini",
        batch_size=2,
        epochs=1,
        max_seq_length=256,
    )
    dry = run_tinker_sft(
        cfg, train_path, tmp_path / "dry", dry_run=True, tokenizer=_FakeTokenizer()
    )
    assert dry["status"] == "dry_run"
    assert dry["planned_steps"] == 2

    service = _FakeServiceClient()
    live = run_tinker_sft(
        cfg,
        train_path,
        tmp_path / "live",
        dry_run=False,
        tokenizer=_FakeTokenizer(),
        tinker_module=_fake_tinker_module(),
        service_factory=lambda: service,
    )
    assert live["status"] == "completed"
    assert live["steps"] == 2
    assert live["checkpoint_path"] == "tinker://run-1/sampler_weights/sft-final"
    assert service.closed


def test_run_tinker_grpo_executes_rollouts_and_importance_sampling(tmp_path):
    sampler = _FakeSampler(
        [
            SimpleNamespace(tokens=[20, 21, 2], logprobs=[-0.5, -0.2, -0.1]),
            SimpleNamespace(tokens=[22, 23, 2], logprobs=[-0.6, -0.3, -0.1]),
        ]
    )
    service = _FakeServiceClient(sampler=sampler)
    prompts = [
        {
            "id": "p1",
            "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
        }
    ]
    cfg = TinkerGRPOConfig(
        base_model="thinkingmachines/Inkling-2-Mini",
        tokenizer_model="thinkingmachines/Inkling-2-Mini",
        steps=2,
        prompts_per_step=1,
        group_size=2,
        max_completion_tokens=64,
        max_seq_length=256,
    )

    def reward_fn(prompt_rec, completion_text):
        return {"reward": 1.0 if completion_text.startswith("U") else 0.0, "components": 1.0}

    result = run_tinker_grpo(
        cfg,
        prompts,
        reward_fn,
        tmp_path / "grpo",
        dry_run=False,
        tokenizer=_FakeTokenizer(),
        tinker_module=_fake_tinker_module(),
        service_factory=lambda: service,
    )
    assert result["status"] == "completed"
    assert result["steps"] == 2
    assert service.training_client is not None
    assert len(service.training_client.fwdbwd_calls) == 2
    assert service.training_client.fwdbwd_calls[0][0] == "importance_sampling"
    rollout_lines = (tmp_path / "grpo/rollouts.jsonl").read_text().splitlines()
    assert len(rollout_lines) == 4
    assert json.loads(rollout_lines[0])["prompt_id"] == "p1"
