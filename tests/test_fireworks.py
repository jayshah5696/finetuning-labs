"""Focused unit and failure tests for Fireworks serverless core and rewriter integration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from finetuning_labs.core import export_chat_jsonl
from finetuning_labs.fireworks import (
    FIREWORKS_FREE_MODELS,
    FireworksSFTConfig,
    cosine_lr,
    fireworks_chat_backend,
    resolve_model_preset,
    run_fireworks_sft,
    validate_sft_config,
)
from finetuning_labs.rewriter.benchmark import Bundle, Case, Rules
from finetuning_labs.rewriter.evaluation import generate_cases
from finetuning_labs.rewriter.fireworks_run import export_english_rewriter_chat


def test_rewriter_train_rejects_stale_data(tmp_path, monkeypatch):
    from finetuning_labs.rewriter import fireworks_run

    (tmp_path / "train.jsonl").write_text("edited")

    def fresh_export(path):
        (path / "train.jsonl").write_text("verified")
        (path / "dev.jsonl").write_text("verified")

    monkeypatch.setattr(fireworks_run, "export_english_rewriter_chat", fresh_export)
    with pytest.raises(ValueError, match="stale"):
        fireworks_run.main(["train", "--data-dir", str(tmp_path), "--dry-run"])
    assert (tmp_path / "train.jsonl").read_text() == "edited"


class _FakeChatTokenizer:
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


@dataclass
class _FakeFuture:
    value: object

    def result(self, timeout=None):
        return self.value


class _FakeTrainingClient:
    def __init__(self, *, base_model: str, rank: int, alpha: int, training_tier: str):
        self.base_model = base_model
        self.rank = rank
        self.alpha = alpha
        self.training_tier = training_tier
        self.run_id = "run-fake-001"
        self.fwdbwd_batches = []
        self.optim_lrs = []
        self.saved_checkpoints = []

    def forward_backward(self, datums, loss_fn="cross_entropy"):
        self.fwdbwd_batches.append((loss_fn, list(datums)))
        return _FakeFuture(SimpleNamespace(metrics={"loss:sum": 1.25 * len(datums)}))

    def forward(self, datums, loss_fn="cross_entropy"):
        return _FakeFuture(SimpleNamespace(metrics={"loss:sum": 0.9 * len(datums)}))

    def optim_step(self, adam_params):
        self.optim_lrs.append(adam_params.learning_rate)
        return _FakeFuture(SimpleNamespace(metrics={"grad_norm": 0.5}))

    def save_weights_for_sampler(self, name: str):
        self.saved_checkpoints.append(name)
        return _FakeFuture(SimpleNamespace(path=f"accounts/demo/trainingSessions/s1/ckpts/{name}"))


class _FakeServiceClient:
    def __init__(self):
        self.training_session_id = "sess-123"
        self.closed = False
        self.deleted_session = False
        self.training_client: _FakeTrainingClient | None = None

    def create_lora_training_client(self, *, base_model, rank, alpha=32, training_tier=None):
        self.training_client = _FakeTrainingClient(
            base_model=base_model, rank=rank, alpha=alpha, training_tier=training_tier
        )
        return self.training_client

    def delete_training_session(self):
        self.deleted_session = True

    def close(self):
        self.closed = True


class _FakeCheckpointClient:
    def __init__(self):
        self.account_id = "demo"
        self.closed = False
        self.promoted = []

    def list_training_session_checkpoints(self, session_name, page_size=200):
        return [
            {
                "name": f"{session_name}/checkpoints/final",
                "checkpointName": "final",
                "promotable": True,
                "createTime": "2026-12-26T00:00:00Z",
            }
        ]

    def promote_session_checkpoint(self, *, name, output_model_id, base_model):
        call = {"name": name, "output_model_id": output_model_id, "base_model": base_model}
        self.promoted.append(call)
        return {"model": f"accounts/demo/models/{output_model_id}"}

    def close(self):
        self.closed = True


def _fake_sdk():
    return SimpleNamespace(
        Datum=lambda *, model_input, loss_fn_inputs: {
            "model_input": model_input,
            "loss_fn_inputs": loss_fn_inputs,
        },
        ModelInput=lambda *, chunks: {"chunks": chunks},
        TensorData=lambda *, data, dtype, shape: {"data": data, "dtype": dtype, "shape": shape},
        AdamParams=lambda *, learning_rate, weight_decay=0.01: SimpleNamespace(
            learning_rate=learning_rate, weight_decay=weight_decay
        ),
        types=SimpleNamespace(EncodedTextChunk=lambda *, tokens: {"tokens": tokens}),
    )


def test_presets_and_config_validation():
    glm = resolve_model_preset("glm-5p3-flash")
    inkling = resolve_model_preset("inkling-2-small")
    assert glm["base_model"] == "accounts/fireworks/models/glm-5p3-flash"
    assert inkling["base_model"] == "accounts/fireworks/models/inkling-2-small"
    assert set(FIREWORKS_FREE_MODELS) == {"glm-5p3-flash", "inkling-2-small"}

    with pytest.raises(ValueError, match="Unknown"):
        resolve_model_preset("not-a-model")

    bad = FireworksSFTConfig(
        base_model="accounts/fireworks/models/glm-5p3-flash",
        tokenizer_model="zai-org/GLM-5.3-Flash",
        lora_rank=0,
    )
    with pytest.raises(ValueError, match="lora_rank"):
        validate_sft_config(bad)

    bad_tier = FireworksSFTConfig(
        base_model="accounts/fireworks/models/glm-5p3-flash",
        tokenizer_model="zai-org/GLM-5.3-Flash",
        training_tier="enterprise",
    )
    with pytest.raises(ValueError, match="training_tier"):
        validate_sft_config(bad_tier)


def test_cosine_lr_bounds():
    assert cosine_lr(0, total_steps=10, peak_lr=1e-4, warmup_steps=2) == pytest.approx(5e-5)
    assert cosine_lr(1, total_steps=10, peak_lr=1e-4, warmup_steps=2) == pytest.approx(1e-4)
    assert cosine_lr(9, total_steps=10, peak_lr=1e-4, warmup_steps=2) < 2e-5


def test_run_fireworks_sft_dry_run_works_offline_without_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    train_path = tmp_path / "train.jsonl"
    export_chat_jsonl(
        [{"system": "Sys", "user": f"Prompt {i}", "assistant": f"Answer {i}"} for i in range(4)],
        train_path,
    )
    cfg = FireworksSFTConfig(
        base_model="accounts/fireworks/models/glm-5p3-flash",
        tokenizer_model="zai-org/GLM-5.3-Flash",
        output_model_id="rewriter-glm-test",
        batch_size=2,
        epochs=1,
        max_seq_length=256,
    )
    result = run_fireworks_sft(
        cfg,
        train_path,
        tmp_path / "run-dry",
        dry_run=True,
        tokenizer=_FakeChatTokenizer(),
    )
    assert result["status"] == "dry_run"
    assert result["train_rows"] == 4
    assert result["planned_steps"] == 2
    assert (tmp_path / "run-dry/dry_run.json").exists()


def test_run_fireworks_sft_executes_loop_and_promotes_checkpoint(tmp_path):
    train_path = tmp_path / "train.jsonl"
    dev_path = tmp_path / "dev.jsonl"
    export_chat_jsonl(
        [{"system": "S", "user": f"U{i}", "assistant": f"A{i}"} for i in range(5)],
        train_path,
    )
    export_chat_jsonl(
        [{"system": "S", "user": "DevU", "assistant": "DevA"}],
        dev_path,
    )
    service = _FakeServiceClient()
    cp_client = _FakeCheckpointClient()
    cfg = FireworksSFTConfig(
        base_model="accounts/fireworks/models/glm-5p3-flash",
        tokenizer_model="zai-org/GLM-5.3-Flash",
        output_model_id="rewriter-glm-sft",
        lora_rank=16,
        lora_alpha=32,
        batch_size=2,
        epochs=1,
        max_seq_length=256,
        training_tier="free",
    )
    result = run_fireworks_sft(
        cfg,
        train_path,
        tmp_path / "run-live",
        dev_jsonl=dev_path,
        dry_run=False,
        tokenizer=_FakeChatTokenizer(),
        sdk_module=_fake_sdk(),
        service_factory=lambda: service,
        checkpoint_client_factory=lambda: cp_client,
    )
    assert result["status"] == "completed"
    assert result["steps"] == 3
    assert result["promoted_model"] == "accounts/demo/models/rewriter-glm-sft"
    assert service.training_client is not None
    assert service.training_client.training_tier == "free"
    assert len(service.training_client.fwdbwd_batches) == 3
    assert len(service.training_client.optim_lrs) == 3
    assert service.training_client.saved_checkpoints == ["final"]
    assert cp_client.promoted[0]["output_model_id"] == "rewriter-glm-sft"
    assert service.closed and cp_client.closed
    metrics_lines = (tmp_path / "run-live/metrics.jsonl").read_text().splitlines()
    assert len(metrics_lines) == 3
    assert json.loads((tmp_path / "run-live/result.json").read_text())["dev_loss"] is not None


def test_fireworks_chat_backend_integrates_with_rewriter_generate_cases(tmp_path):
    class _FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                id="chatcmpl-1",
                model=kwargs["model"],
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Ask Rina to review 3 files."),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=42, completion_tokens=8, total_tokens=50),
                model_dump=lambda mode="json": {"id": "chatcmpl-1", "model": kwargs["model"]},
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    backend = fireworks_chat_backend(
        {"model": "accounts/fireworks/models/glm-5p3-flash", "max_output_tokens": 256},
        client=fake_client,
    )
    case = Case(
        id="c1",
        input="ask Rina to review 3 files",
        output="Ask Rina to review 3 files.",
        mode="/slack",
        checks="Keep recipient and quantity.",
        rules=Rules(required_any=(("Rina",), ("3",))),
    )
    bundle = Bundle(cases=(case,), fixtures=(), manifest={})
    rows = generate_cases(
        bundle,
        tmp_path / "glm-eval",
        {"model": "accounts/fireworks/models/glm-5p3-flash", "max_output_tokens": 256},
        backend,
    )
    assert len(rows) == 1
    assert rows[0]["status"] == "completed"
    assert rows[0]["text"] == "Ask Rina to review 3 files."
    assert rows[0]["provider"] == "fireworks"


def test_fireworks_chat_backend_requires_api_key(monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FIREWORKS_API_KEY"):
        fireworks_chat_backend({"model": "accounts/fireworks/models/glm-5p3-flash"})


def test_export_english_rewriter_chat_preserves_counts_and_holdouts(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    receipt = export_english_rewriter_chat(tmp_path, project_root=project_root)
    assert receipt["train"]["row_count"] >= 1995
    assert receipt["dev"]["row_count"] == 89
    assert set(receipt["verified_freezes"]) == {
        "holdout_freeze_sha256",
        "english_holdout_freeze_sha256",
        "validation_freeze_sha256",
    }
    assert receipt["distributions"]["train"]["count"] == receipt["train"]["row_count"]
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "dev.jsonl").exists()
    first = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])
    assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant"]


def test_export_english_rewriter_chat_rejects_tampered_freezes(tmp_path):
    from finetuning_labs.rewriter.fireworks_run import _verify_all_rewriter_freezes

    project_root = Path(__file__).resolve().parents[1]
    fake_root = tmp_path / "repo"
    (fake_root / "data/rewriter").mkdir(parents=True)
    for name in ("holdout-freeze.json", "english-holdout-freeze.json", "validation-freeze.json"):
        (fake_root / "data/rewriter" / name).write_bytes(
            (project_root / "data/rewriter" / name).read_bytes()
        )
    # Tamper english-holdout-freeze count so it must fail closed.
    en_freeze = json.loads((fake_root / "data/rewriter/english-holdout-freeze.json").read_text())
    en_freeze["dev"]["count"] = 999
    (fake_root / "data/rewriter/english-holdout-freeze.json").write_text(json.dumps(en_freeze))
    with pytest.raises(ValueError, match="English holdout freeze mismatch"):
        _verify_all_rewriter_freezes(
            fake_root,
            project_root / "data/rewriter/current",
            {"dev": [], "validation": []},
            {"dev": [], "validation": []},
            [],
        )
