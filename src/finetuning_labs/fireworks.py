"""Shared Fireworks Serverless Training and SMI inference backend for Finetuning Labs."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .core import (
    build_shifted_sft_example,
    code_provenance,
    digest,
    load_chat_jsonl,
    run_manifest,
    write_json,
)

FIREWORKS_API_ROOT = "https://api.fireworks.ai"
FIREWORKS_SERVERLESS_URL = f"{FIREWORKS_API_ROOT}/training/v1/serverless"
FIREWORKS_INFERENCE_URL = f"{FIREWORKS_API_ROOT}/inference/v1"

FIREWORKS_FREE_MODELS: dict[str, dict[str, Any]] = {
    "glm-5p3-flash": {
        "base_model": "accounts/fireworks/models/glm-5p3-flash",
        "tokenizer_model": "zai-org/GLM-5.3-Flash",
        "training_tier": "free",
        "max_seq_length": 32768,
        "lora_rank": 16,
        "lora_alpha": 32,
        "enable_thinking": False,
    },
    "inkling-2-small": {
        "base_model": "accounts/fireworks/models/inkling-2-small",
        "tokenizer_model": "thinkingmachines/Inkling-2-Small",
        "training_tier": "free",
        "max_seq_length": 32768,
        "lora_rank": 16,
        "lora_alpha": 32,
        "enable_thinking": False,
    },
}


@dataclass(frozen=True)
class FireworksSFTConfig:
    """Validated settings for a Fireworks serverless LoRA SFT run."""

    base_model: str
    tokenizer_model: str
    output_model_id: str | None = None
    training_tier: str = "free"
    lora_rank: int = 16
    lora_alpha: int = 32
    max_seq_length: int = 32768
    epochs: int = 2
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    seed: int = 42
    enable_thinking: bool | None = False
    checkpoint_name: str = "final"
    close_session_on_exit: bool = False
    base_url: str = FIREWORKS_API_ROOT


def resolve_model_preset(name: str, *, config_path: Path | None = None) -> dict[str, Any]:
    """Return a pinned Fireworks model preset by short name."""
    catalog = dict(FIREWORKS_FREE_MODELS)
    if config_path is not None and config_path.exists():
        catalog.update(json.loads(config_path.read_text(encoding="utf-8")))
    if name not in catalog:
        choices = ", ".join(sorted(catalog))
        raise ValueError(f"Unknown Fireworks model preset {name!r}; expected one of: {choices}")
    return dict(catalog[name])


def validate_sft_config(config: FireworksSFTConfig) -> None:
    """Reject invalid serverless LoRA training configurations before spending API calls."""
    if not config.base_model.startswith("accounts/") or "/models/" not in config.base_model:
        raise ValueError(
            "base_model must be a Fireworks model resource like 'accounts/fireworks/models/...'"
        )
    if not config.tokenizer_model.strip():
        raise ValueError("tokenizer_model is required to render SFT datums")
    if config.training_tier not in {"free", "paid"}:
        raise ValueError(f"training_tier must be 'free' or 'paid', got {config.training_tier!r}")
    if config.lora_rank <= 0:
        raise ValueError("lora_rank must be positive for Fireworks serverless training")
    if config.lora_alpha <= 0:
        raise ValueError("lora_alpha must be positive")
    if config.max_seq_length < 16:
        raise ValueError("max_seq_length must be at least 16")
    if config.epochs <= 0:
        raise ValueError("epochs must be positive")
    if config.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if not 0.0 <= config.warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0.0, 1.0)")


def cosine_lr(
    step: int,
    *,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute linear warmup followed by cosine decay learning rate."""
    if total_steps <= 1:
        return peak_lr
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _load_tokenizer(tokenizer_model: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_model, token=False)


def _require_api_key() -> str:
    key = os.environ.get("FIREWORKS_API_KEY")
    if not key:
        raise RuntimeError("FIREWORKS_API_KEY is required for Fireworks training and inference")
    return key


def _make_datum(example: dict[str, Any], sdk_module: Any) -> Any:
    return sdk_module.Datum(
        model_input=sdk_module.ModelInput(
            chunks=[sdk_module.types.EncodedTextChunk(tokens=example["input_tokens"])]
        ),
        loss_fn_inputs={
            "weights": sdk_module.TensorData(
                data=example["weights"],
                dtype="float32",
                shape=[len(example["weights"])],
            ),
            "target_tokens": sdk_module.TensorData(
                data=example["target_tokens"],
                dtype="int64",
                shape=[len(example["target_tokens"])],
            ),
        },
    )


def _extract_loss(result: Any, batch_size: int) -> float | None:
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return None
    if "loss:mean" in metrics:
        return float(metrics["loss:mean"])
    if "loss" in metrics:
        return float(metrics["loss"])
    if "loss:sum" in metrics and batch_size > 0:
        return float(metrics["loss:sum"]) / batch_size
    return None


def _promote_checkpoint(
    cp_client: Any,
    *,
    session_id: str,
    checkpoint_name: str,
    output_model_id: str,
    base_model: str,
) -> dict[str, Any]:
    session_name = f"accounts/{cp_client.account_id}/trainingSessions/{session_id}"
    rows = cp_client.list_training_session_checkpoints(session_name, page_size=200)
    promotable = [
        row
        for row in rows
        if row.get("promotable")
        and checkpoint_name in (row.get("checkpointName") or row.get("name") or "")
    ]
    if not promotable:
        promotable = [row for row in rows if row.get("promotable")]
    if not promotable:
        raise RuntimeError(
            f"No promotable checkpoint found in session {session_name} for {checkpoint_name!r}"
        )
    target = max(promotable, key=lambda row: row.get("createTime", ""))
    promoted = cp_client.promote_session_checkpoint(
        name=target["name"],
        output_model_id=output_model_id,
        base_model=base_model,
    )
    return {
        "checkpoint": target["name"],
        "promoted_model": promoted.get("model")
        or f"accounts/{cp_client.account_id}/models/{output_model_id}",
        "raw": promoted,
    }


def run_fireworks_sft(
    config: FireworksSFTConfig,
    train_jsonl: Path,
    output_dir: Path,
    *,
    dev_jsonl: Path | None = None,
    dry_run: bool = False,
    tokenizer: Any | None = None,
    sdk_module: Any | None = None,
    service_factory: Callable[[], Any] | None = None,
    checkpoint_client_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run or dry-run a Fireworks serverless LoRA SFT loop with durable receipts."""
    validate_sft_config(config)
    train_conversations = load_chat_jsonl(train_jsonl)
    dev_conversations = load_chat_jsonl(dev_jsonl) if dev_jsonl is not None else []

    steps_per_epoch = math.ceil(len(train_conversations) / config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = int(total_steps * config.warmup_ratio)

    spec = {
        "stage": "fireworks_sft",
        "config": asdict(config),
        "train_jsonl": str(train_jsonl),
        "train_sha256": digest(train_conversations),
        "train_rows": len(train_conversations),
        "dev_jsonl": str(dev_jsonl) if dev_jsonl is not None else None,
        "dev_sha256": digest(dev_conversations) if dev_conversations else None,
        "dev_rows": len(dev_conversations),
        "planned_steps": total_steps,
        "provenance": code_provenance(Path(__file__)),
    }
    run_manifest(output_dir, spec)

    active_tokenizer = tokenizer
    if active_tokenizer is None and not dry_run:
        active_tokenizer = _load_tokenizer(config.tokenizer_model)

    token_stats: dict[str, Any] = {"tokenized": False}
    train_examples: list[dict[str, Any]] = []
    dev_examples: list[dict[str, Any]] = []
    if active_tokenizer is not None:
        train_examples = [
            build_shifted_sft_example(
                messages,
                active_tokenizer,
                max_seq_length=config.max_seq_length,
                enable_thinking=config.enable_thinking,
            )
            for messages in train_conversations
        ]
        dev_examples = [
            build_shifted_sft_example(
                messages,
                active_tokenizer,
                max_seq_length=config.max_seq_length,
                enable_thinking=config.enable_thinking,
            )
            for messages in dev_conversations
        ]
        token_stats = {
            "tokenized": True,
            "max_train_tokens": max(ex["total_tokens"] for ex in train_examples),
            "total_train_tokens": sum(ex["total_tokens"] for ex in train_examples),
            "total_assistant_tokens": sum(ex["assistant_tokens"] for ex in train_examples),
            "max_dev_tokens": max((ex["total_tokens"] for ex in dev_examples), default=0),
        }

    if dry_run:
        receipt = {
            "status": "dry_run",
            "train_rows": len(train_conversations),
            "dev_rows": len(dev_conversations),
            "planned_steps": total_steps,
            "warmup_steps": warmup_steps,
            "token_stats": token_stats,
            "checked_at": datetime.now(UTC).isoformat(),
        }
        write_json(output_dir / "dry_run.json", receipt)
        return receipt

    if sdk_module is None:
        from fireworks.training import sdk as imported_sdk

        sdk_module = imported_sdk

    api_key = _require_api_key() if service_factory is None else ""
    root_url = config.base_url.rstrip("/")
    serverless_url = (
        root_url
        if root_url.endswith("/training/v1/serverless")
        else f"{root_url}/training/v1/serverless"
    )

    if service_factory is None:
        service_factory = lambda: sdk_module.FiretitanServiceClient(
            base_url=serverless_url, api_key=api_key
        )
    if checkpoint_client_factory is None:
        checkpoint_client_factory = lambda: sdk_module.FireworksClient(
            api_key=api_key, base_url=root_url
        )

    train_datums = [_make_datum(example, sdk_module) for example in train_examples]
    dev_datums = [_make_datum(example, sdk_module) for example in dev_examples]
    rng = random.Random(config.seed)
    metrics_path = output_dir / "metrics.jsonl"
    started = time.perf_counter()

    with ExitStack() as stack:
        service = service_factory()
        stack.callback(service.close)
        if config.close_session_on_exit:
            delete_fn = getattr(service, "delete_training_session", None)
            if delete_fn is not None:
                stack.callback(delete_fn)
        enable_retry = getattr(service, "_enable_serverless_supervised_409_retry", None)
        if enable_retry is not None:
            enable_retry()

        training_client = service.create_lora_training_client(
            base_model=config.base_model,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            training_tier=config.training_tier,
        )
        session_id = getattr(service, "training_session_id", None)
        run_id = getattr(training_client, "run_id", None)

        global_step = 0
        last_loss: float | None = None
        for epoch in range(config.epochs):
            order = list(range(len(train_datums)))
            rng.shuffle(order)
            for offset in range(0, len(order), config.batch_size):
                batch = [train_datums[idx] for idx in order[offset : offset + config.batch_size]]
                lr = cosine_lr(
                    global_step,
                    total_steps=total_steps,
                    peak_lr=config.learning_rate,
                    warmup_steps=warmup_steps,
                )
                fwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
                opt_future = training_client.optim_step(
                    sdk_module.AdamParams(learning_rate=lr, weight_decay=config.weight_decay)
                )
                fwd_result = fwd_future.result()
                opt_result = opt_future.result()
                global_step += 1
                loss = _extract_loss(fwd_result, len(batch))
                if loss is not None:
                    last_loss = loss
                row = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "batch_size": len(batch),
                    "lr": lr,
                    "loss": loss,
                    "optim_metrics": getattr(opt_result, "metrics", None),
                }
                with metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(
                    f"step {global_step}/{total_steps} epoch={epoch + 1} lr={lr:.2e} loss={loss}",
                    flush=True,
                )

        dev_loss: float | None = None
        if dev_datums and hasattr(training_client, "forward"):
            dev_losses: list[float] = []
            for offset in range(0, len(dev_datums), config.batch_size):
                batch = dev_datums[offset : offset + config.batch_size]
                val = _extract_loss(
                    training_client.forward(batch, loss_fn="cross_entropy").result(),
                    len(batch),
                )
                if val is not None:
                    dev_losses.append(val)
            if dev_losses:
                dev_loss = sum(dev_losses) / len(dev_losses)

        snapshot = training_client.save_weights_for_sampler(config.checkpoint_name).result()
        checkpoint_path = getattr(snapshot, "path", None)

        promotion: dict[str, Any] | None = None
        if config.output_model_id:
            if not session_id:
                raise RuntimeError("Missing training_session_id; cannot promote checkpoint")
            cp_client = checkpoint_client_factory()
            stack.callback(cp_client.close)
            promotion = _promote_checkpoint(
                cp_client,
                session_id=session_id,
                checkpoint_name=config.checkpoint_name,
                output_model_id=config.output_model_id,
                base_model=config.base_model,
            )

    result = {
        "status": "completed",
        "base_model": config.base_model,
        "training_tier": config.training_tier,
        "training_session_id": session_id,
        "run_id": run_id,
        "steps": global_step,
        "final_train_loss": last_loss,
        "dev_loss": dev_loss,
        "checkpoint_path": checkpoint_path,
        "promoted_model": promotion["promoted_model"] if promotion else None,
        "promotion": promotion,
        "token_stats": token_stats,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "completed_at": datetime.now(UTC).isoformat(),
    }
    write_json(output_dir / "result.json", result)
    return result


def fireworks_chat_backend(
    config: dict[str, Any],
    *,
    client: Any | None = None,
) -> Callable[[list[dict[str, str]]], dict[str, Any]]:
    """Build an OpenAI-compatible Fireworks chat backend matching evaluation.generate_cases."""
    model = config.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Fireworks backend requires a non-empty 'model'")
    base_url = str(config.get("base_url", FIREWORKS_INFERENCE_URL))
    max_tokens = int(config.get("max_output_tokens", 2048))
    temperature = float(config.get("temperature", 0.0))

    active_client = client
    if active_client is None:
        api_key = _require_api_key()
        from openai import OpenAI

        active_client = OpenAI(api_key=api_key, base_url=base_url, timeout=180.0, max_retries=2)

    def generate(messages: list[dict[str, str]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if config.get("extra_body"):
            kwargs["extra_body"] = config["extra_body"]
        response = active_client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = getattr(choice.message, "content", None) or ""
        usage_obj = getattr(response, "usage", None)
        usage = None
        if usage_obj is not None:
            usage = {
                "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
                "completion_tokens": getattr(usage_obj, "completion_tokens", None),
                "total_tokens": getattr(usage_obj, "total_tokens", None),
            }
        raw = response.model_dump(mode="json") if hasattr(response, "model_dump") else None
        return {
            "text": content,
            "finish_reason": getattr(choice, "finish_reason", None),
            "model": getattr(response, "model", model),
            "usage": usage,
            "provider_response_id": getattr(response, "id", None),
            "raw_response": raw,
            "provider": "fireworks",
            "base_url": base_url,
        }

    return generate
