"""Shared Tinker LoRA SFT and GRPO backend built on Finetuning Labs core primitives."""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import time
from collections.abc import Callable, Sequence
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
from .fireworks import cosine_lr

TINKER_FREE_MAX_CONTEXT = 65536

TINKER_FREE_MODELS: dict[str, dict[str, Any]] = {
    "inkling-2-mini": {
        "base_model": "thinkingmachines/Inkling-2-Mini",
        "tokenizer_model": "thinkingmachines/Inkling-2-Mini",
        "free_tier": True,
        "max_seq_length": TINKER_FREE_MAX_CONTEXT,
        "lora_rank": 16,
        "enable_thinking": False,
    }
}


@dataclass(frozen=True)
class TinkerSFTConfig:
    """Validated settings for a Tinker LoRA SFT warm-start run."""

    base_model: str
    tokenizer_model: str
    free_tier: bool = True
    lora_rank: int = 16
    max_seq_length: int = 8192
    epochs: int = 2
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    seed: int = 42
    enable_thinking: bool | None = False
    checkpoint_name: str = "sft-final"


@dataclass(frozen=True)
class TinkerGRPOConfig:
    """Validated settings for a Tinker on-policy GRPO run using importance_sampling."""

    base_model: str
    tokenizer_model: str
    free_tier: bool = True
    lora_rank: int = 16
    max_seq_length: int = 8192
    steps: int = 100
    prompts_per_step: int = 8
    group_size: int = 4
    max_completion_tokens: int = 256
    temperature: float = 0.8
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    seed: int = 42
    enable_thinking: bool | None = False
    init_state_path: str | None = None
    checkpoint_name: str = "grpo-final"


def resolve_tinker_preset(name: str, *, config_path: Path | None = None) -> dict[str, Any]:
    """Return a pinned Tinker model preset by short name."""
    catalog = dict(TINKER_FREE_MODELS)
    if config_path is not None and config_path.exists():
        catalog.update(json.loads(config_path.read_text(encoding="utf-8")))
    if name not in catalog:
        choices = ", ".join(sorted(catalog))
        raise ValueError(f"Unknown Tinker model preset {name!r}; expected one of: {choices}")
    return dict(catalog[name])


def validate_tinker_sft_config(config: TinkerSFTConfig) -> None:
    """Reject invalid Tinker SFT settings before spending API calls."""
    if not config.base_model.strip():
        raise ValueError("base_model is required")
    if not config.tokenizer_model.strip():
        raise ValueError("tokenizer_model is required")
    if config.lora_rank <= 0:
        raise ValueError("lora_rank must be positive")
    if config.max_seq_length < 16:
        raise ValueError("max_seq_length must be at least 16")
    if config.free_tier and config.max_seq_length > TINKER_FREE_MAX_CONTEXT:
        raise ValueError(
            f"Tinker free tier caps context at {TINKER_FREE_MAX_CONTEXT} tokens; "
            f"got max_seq_length={config.max_seq_length}"
        )
    if config.epochs <= 0 or config.batch_size <= 0 or config.learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")


def validate_tinker_grpo_config(config: TinkerGRPOConfig) -> None:
    """Reject invalid Tinker GRPO settings before starting rollouts."""
    if not config.base_model.strip():
        raise ValueError("base_model is required")
    if config.lora_rank <= 0:
        raise ValueError("lora_rank must be positive")
    if config.free_tier and config.max_seq_length > TINKER_FREE_MAX_CONTEXT:
        raise ValueError(
            f"Tinker free tier caps context at {TINKER_FREE_MAX_CONTEXT} tokens; "
            f"got max_seq_length={config.max_seq_length}"
        )
    if config.group_size < 2:
        raise ValueError("group_size must be at least 2 for group-relative advantages")
    if config.steps <= 0 or config.prompts_per_step <= 0 or config.learning_rate <= 0:
        raise ValueError("steps, prompts_per_step, and learning_rate must be positive")
    if config.max_completion_tokens < 8 or config.max_completion_tokens >= config.max_seq_length:
        raise ValueError("max_completion_tokens must be >= 8 and smaller than max_seq_length")


def compute_grpo_advantages(rewards: Sequence[float], *, eps: float = 1e-8) -> list[float]:
    """Compute zero-mean unit-variance group-relative advantages; flat groups yield zeros."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = sum((value - mean) ** 2 for value in rewards) / len(rewards)
    std = math.sqrt(variance)
    if std < eps:
        return [0.0 for _ in rewards]
    return [(value - mean) / std for value in rewards]


def _build_model_input(tokens: Sequence[int], tinker_module: Any) -> Any:
    model_input_cls = tinker_module.ModelInput
    if hasattr(model_input_cls, "from_ints"):
        return model_input_cls.from_ints(tokens=list(tokens))
    return tinker_module.types.ModelInput(
        chunks=[tinker_module.types.EncodedTextChunk(tokens=list(tokens))]
    )


def _make_sft_datum(example: dict[str, Any], tinker_module: Any) -> Any:
    return tinker_module.Datum(
        model_input=_build_model_input(example["input_tokens"], tinker_module),
        loss_fn_inputs={
            "weights": tinker_module.TensorData(
                data=example["weights"],
                dtype="float32",
                shape=[len(example["weights"])],
            ),
            "target_tokens": tinker_module.TensorData(
                data=example["target_tokens"],
                dtype="int64",
                shape=[len(example["target_tokens"])],
            ),
        },
    )


def build_grpo_datum(
    prompt_tokens: Sequence[int],
    completion_tokens: Sequence[int],
    completion_logprobs: Sequence[float],
    advantage: float,
    tinker_module: Any,
) -> Any:
    """Build a Tinker importance_sampling RL datum with prompt tokens masked to zero."""
    if not prompt_tokens or not completion_tokens:
        raise ValueError("prompt_tokens and completion_tokens must be non-empty")
    if len(completion_tokens) != len(completion_logprobs):
        raise ValueError("completion_tokens and completion_logprobs lengths must match")
    full_tokens = list(prompt_tokens) + list(completion_tokens)
    input_tokens = full_tokens[:-1]
    target_tokens = full_tokens[1:]
    prompt_mask_len = len(prompt_tokens) - 1
    logprobs = [0.0] * prompt_mask_len + [float(lp) for lp in completion_logprobs]
    advantages = [0.0] * prompt_mask_len + [float(advantage)] * len(completion_tokens)
    return tinker_module.Datum(
        model_input=_build_model_input(input_tokens, tinker_module),
        loss_fn_inputs={
            "target_tokens": tinker_module.TensorData(
                data=target_tokens,
                dtype="int64",
                shape=[len(target_tokens)],
            ),
            "logprobs": tinker_module.TensorData(
                data=logprobs,
                dtype="float32",
                shape=[len(logprobs)],
            ),
            "advantages": tinker_module.TensorData(
                data=advantages,
                dtype="float32",
                shape=[len(advantages)],
            ),
        },
    )


def _require_tinker_key() -> str:
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        raise RuntimeError("TINKER_API_KEY is required for live Tinker training and sampling")
    return key


def _load_tokenizer(tokenizer_model: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_model, token=False)


def _render_prompt_tokens(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool | None,
) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": False,
    }
    if enable_thinking is not None:
        try:
            tokens = tokenizer.apply_chat_template(
                messages, enable_thinking=enable_thinking, **kwargs
            )
        except TypeError:
            tokens = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        tokens = tokenizer.apply_chat_template(messages, **kwargs)
    return [int(token) for token in tokens]


def _extract_loss(result: Any) -> float | None:
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return None
    for key in ("loss:mean", "loss", "loss:sum"):
        if key in metrics:
            return float(metrics[key])
    return None


def _resolve_future(value: Any) -> Any:
    return value.result() if hasattr(value, "result") else value


def run_tinker_sft(
    config: TinkerSFTConfig,
    train_jsonl: Path,
    output_dir: Path,
    *,
    dev_jsonl: Path | None = None,
    dry_run: bool = False,
    tokenizer: Any | None = None,
    tinker_module: Any | None = None,
    service_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run or dry-run Tinker LoRA SFT warm-start training with durable receipts."""
    validate_tinker_sft_config(config)
    train_conversations = load_chat_jsonl(train_jsonl)
    dev_conversations = load_chat_jsonl(dev_jsonl) if dev_jsonl is not None else []
    steps_per_epoch = math.ceil(len(train_conversations) / config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = int(total_steps * config.warmup_ratio)

    spec = {
        "stage": "tinker_sft",
        "config": asdict(config),
        "train_jsonl": str(train_jsonl),
        "train_sha256": digest(train_conversations),
        "train_rows": len(train_conversations),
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

    if tinker_module is None:
        import tinker as imported_tinker

        tinker_module = imported_tinker
    if service_factory is None:
        api_key = _require_tinker_key()
        service_factory = lambda: tinker_module.ServiceClient(api_key=api_key)

    train_datums = [_make_sft_datum(ex, tinker_module) for ex in train_examples]
    dev_datums = [_make_sft_datum(ex, tinker_module) for ex in dev_examples]
    rng = random.Random(config.seed)
    metrics_path = output_dir / "metrics.jsonl"
    started = time.perf_counter()

    with ExitStack() as stack:
        service = service_factory()
        if hasattr(service, "close"):
            stack.callback(service.close)
        training_client = _resolve_future(
            service.create_lora_training_client(
                base_model=config.base_model,
                rank=config.lora_rank,
                seed=config.seed,
            )
        )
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
                    tinker_module.AdamParams(learning_rate=lr, weight_decay=config.weight_decay)
                )
                fwd_result = _resolve_future(fwd_future)
                _resolve_future(opt_future)
                global_step += 1
                loss = _extract_loss(fwd_result)
                if loss is not None:
                    last_loss = loss
                row = {"step": global_step, "epoch": epoch + 1, "lr": lr, "loss": loss}
                with metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

        dev_loss: float | None = None
        if dev_datums and hasattr(training_client, "forward"):
            losses = []
            for offset in range(0, len(dev_datums), config.batch_size):
                batch = dev_datums[offset : offset + config.batch_size]
                val = _extract_loss(
                    _resolve_future(training_client.forward(batch, "cross_entropy"))
                )
                if val is not None:
                    losses.append(val)
            if losses:
                dev_loss = sum(losses) / len(losses)

        snapshot = _resolve_future(training_client.save_weights_for_sampler(config.checkpoint_name))
        state_path = None
        if hasattr(training_client, "save_state"):
            state_resp = _resolve_future(
                training_client.save_state(f"{config.checkpoint_name}-state")
            )
            state_path = getattr(state_resp, "path", None)

    result = {
        "status": "completed",
        "base_model": config.base_model,
        "steps": global_step,
        "final_train_loss": last_loss,
        "dev_loss": dev_loss,
        "checkpoint_path": getattr(snapshot, "path", None),
        "state_path": state_path,
        "token_stats": token_stats,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "completed_at": datetime.now(UTC).isoformat(),
    }
    write_json(output_dir / "result.json", result)
    return result


def run_tinker_grpo(
    config: TinkerGRPOConfig,
    prompts: Sequence[dict[str, Any]],
    reward_fn: Callable[[dict[str, Any], str], dict[str, Any]],
    output_dir: Path,
    *,
    dry_run: bool = False,
    tokenizer: Any | None = None,
    tinker_module: Any | None = None,
    service_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run or dry-run on-policy GRPO with exact programmatic rewards on Tinker."""
    validate_tinker_grpo_config(config)
    if not prompts:
        raise ValueError("GRPO requires at least one prompt record")

    spec = {
        "stage": "tinker_grpo",
        "config": asdict(config),
        "prompt_count": len(prompts),
        "prompts_sha256": digest(list(prompts)),
        "provenance": code_provenance(Path(__file__)),
    }
    run_manifest(output_dir, spec)

    active_tokenizer = tokenizer
    if active_tokenizer is None and not dry_run:
        active_tokenizer = _load_tokenizer(config.tokenizer_model)

    if dry_run:
        receipt = {
            "status": "dry_run",
            "prompt_count": len(prompts),
            "planned_steps": config.steps,
            "rollouts_per_step": config.prompts_per_step * config.group_size,
            "checked_at": datetime.now(UTC).isoformat(),
        }
        write_json(output_dir / "dry_run.json", receipt)
        return receipt

    if tinker_module is None:
        import tinker as imported_tinker

        tinker_module = imported_tinker
    if service_factory is None:
        api_key = _require_tinker_key()
        service_factory = lambda: tinker_module.ServiceClient(api_key=api_key)

    rng = random.Random(config.seed)
    shuffled = list(prompts)
    rng.shuffle(shuffled)
    prompt_cycle = itertools.cycle(shuffled)
    sampling_params = tinker_module.SamplingParams(
        max_tokens=config.max_completion_tokens,
        temperature=config.temperature,
    )
    rollouts_path = output_dir / "rollouts.jsonl"
    metrics_path = output_dir / "metrics.jsonl"
    started = time.perf_counter()

    with ExitStack() as stack:
        service = service_factory()
        if hasattr(service, "close"):
            stack.callback(service.close)
        if config.init_state_path and hasattr(service, "create_training_client_from_state"):
            training_client = _resolve_future(
                service.create_training_client_from_state(config.init_state_path)
            )
        else:
            training_client = _resolve_future(
                service.create_lora_training_client(
                    base_model=config.base_model,
                    rank=config.lora_rank,
                    seed=config.seed,
                )
            )

        mean_rewards: list[float] = []
        for step in range(1, config.steps + 1):
            batch_prompts = [next(prompt_cycle) for _ in range(config.prompts_per_step)]
            sampler = _resolve_future(
                training_client.save_weights_and_get_sampling_client(f"grpo-step-{step:04d}")
            )
            step_datums: list[Any] = []
            step_rewards: list[float] = []

            for record in batch_prompts:
                prompt_tokens = _render_prompt_tokens(
                    active_tokenizer,
                    record["messages"],
                    enable_thinking=config.enable_thinking,
                )
                if len(prompt_tokens) + config.max_completion_tokens > config.max_seq_length:
                    raise ValueError(
                        f"Prompt {record.get('id')} exceeds max_seq_length={config.max_seq_length}"
                    )
                response = _resolve_future(
                    sampler.sample(
                        prompt=_build_model_input(prompt_tokens, tinker_module),
                        num_samples=config.group_size,
                        sampling_params=sampling_params,
                    )
                )
                sequences = list(getattr(response, "sequences", []))
                group_scores = []
                group_texts = []
                for seq in sequences:
                    comp_tokens = [int(tok) for tok in seq.tokens]
                    text = active_tokenizer.decode(comp_tokens, skip_special_tokens=True)
                    scored = reward_fn(record, text)
                    group_scores.append(scored)
                    group_texts.append(text)

                rewards = [float(item["reward"]) for item in group_scores]
                advantages = compute_grpo_advantages(rewards)
                step_rewards.extend(rewards)

                for draw_idx, (seq, text, scored, advantage) in enumerate(
                    zip(sequences, group_texts, group_scores, advantages, strict=True)
                ):
                    with rollouts_path.open("a", encoding="utf-8") as stream:
                        stream.write(
                            json.dumps(
                                {
                                    "step": step,
                                    "prompt_id": record.get("id"),
                                    "draw": draw_idx,
                                    "reward": float(scored["reward"]),
                                    "advantage": advantage,
                                    "details": scored,
                                    "completion": text,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    if advantage == 0.0:
                        continue
                    comp_tokens = [int(tok) for tok in seq.tokens]
                    comp_logprobs = [float(lp) for lp in (seq.logprobs or [0.0] * len(comp_tokens))]
                    step_datums.append(
                        build_grpo_datum(
                            prompt_tokens,
                            comp_tokens,
                            comp_logprobs,
                            advantage,
                            tinker_module,
                        )
                    )

            step_loss: float | None = None
            if step_datums:
                fwd_future = training_client.forward_backward(
                    step_datums, loss_fn="importance_sampling"
                )
                opt_future = training_client.optim_step(
                    tinker_module.AdamParams(
                        learning_rate=config.learning_rate,
                        weight_decay=config.weight_decay,
                    )
                )
                step_loss = _extract_loss(_resolve_future(fwd_future))
                _resolve_future(opt_future)

            mean_reward = sum(step_rewards) / len(step_rewards) if step_rewards else 0.0
            mean_rewards.append(mean_reward)
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "step": step,
                            "mean_reward": mean_reward,
                            "nonzero_datums": len(step_datums),
                            "loss": step_loss,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        final_snapshot = _resolve_future(
            training_client.save_weights_for_sampler(config.checkpoint_name)
        )

    result = {
        "status": "completed",
        "base_model": config.base_model,
        "steps": config.steps,
        "final_mean_reward": mean_rewards[-1] if mean_rewards else None,
        "checkpoint_path": getattr(final_snapshot, "path", None),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "completed_at": datetime.now(UTC).isoformat(),
    }
    write_json(output_dir / "result.json", result)
    return result
