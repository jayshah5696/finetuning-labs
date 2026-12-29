"""Shared durable-run, chat-dataset, and SFT masking primitives for Finetuning Labs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VALID_ROLES = ("system", "user", "assistant")


def digest(value: Any) -> str:
    """Return a deterministic SHA-256 hex digest for JSON-serializable data."""
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Write formatted JSON atomically with fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def saved_call(path: Path, request: dict[str, Any], invoke: Callable[[], dict[str, Any]]) -> dict:
    """Reserve and record a provider call; never reissue or accept tampered requests."""
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["request_sha256"] != digest(request) or digest(record["request"]) != digest(
            request
        ):
            raise ValueError("saved request differs from the requested call")
        if record["status"] == "completed" and digest(record["result"]) != record["result_sha256"]:
            raise ValueError("saved result hash differs from its contents")
        return record
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "status": "started",
        "request": request,
        "request_sha256": digest(request),
        "started_at": datetime.now(UTC).isoformat(),
    }
    # Reserve before spending. An interrupted started record is never an implicit retry.
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    started = time.perf_counter()
    try:
        result = invoke()
        record.update(status="completed", result=result, result_sha256=digest(result))
    except Exception as error:  # noqa: BLE001 -- preserve a failed call without exposing payloads
        record.update(status="error", error_type=type(error).__name__)
        status = getattr(error, "status_code", None)
        if isinstance(status, int):
            record["http_status"] = status
    record["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    write_json(path, record)
    return record


def run_manifest(path: Path, spec: dict[str, Any]) -> None:
    """Write a run manifest once and reject conflicting specs in the same directory."""
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))["spec"] != spec:
            raise ValueError("run identity changed; use a new output directory")
    else:
        write_json(manifest, {"spec": spec, "created_at": datetime.now(UTC).isoformat()})


def code_provenance(source_file: Path | None = None) -> dict[str, Any]:
    """Capture the current Git commit, dirty flag, and runner file SHA-256."""
    target = (source_file or Path(__file__)).resolve()
    cwd = target.parent
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
        dirty: bool | None = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=cwd, text=True)
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "not-in-git-checkout", None
    return {
        "code_commit": os.environ.get("RUN_CODE_COMMIT", commit),
        "code_dirty": dirty,
        "runner_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def sft_row_to_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Convert a 3-field SFT row or OpenAI chat row into a validated message list."""
    if not isinstance(row, dict):
        raise TypeError("SFT row must be a JSON object")
    if "messages" in row:
        raw_messages = row["messages"]
        if not isinstance(raw_messages, list) or len(raw_messages) < 2:
            raise ValueError("Chat row requires at least a user and assistant message")
        messages = []
        for item in raw_messages:
            if not isinstance(item, dict):
                raise TypeError("Each chat message must be an object")
            role = item.get("role")
            content = item.get("content")
            if role not in VALID_ROLES or not isinstance(content, str):
                raise ValueError(f"Invalid chat message role or content: {role!r}")
            messages.append({"role": role, "content": content})
    elif {"system", "user", "assistant"}.issubset(row):
        if any(not isinstance(row[key], str) for key in ("system", "user", "assistant")):
            raise ValueError("system, user, and assistant fields must be strings")
        messages = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": row["user"]},
            {"role": "assistant", "content": row["assistant"]},
        ]
    else:
        raise ValueError("Row must contain 'messages' or ('system', 'user', 'assistant')")

    if not any(message["role"] == "user" and message["content"].strip() for message in messages):
        raise ValueError("Chat row must contain at least one non-empty user message")
    if messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
        raise ValueError("Chat row must end with a non-empty assistant message")
    return messages


def export_chat_jsonl(
    rows: Sequence[dict[str, Any]],
    destination: Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and atomically export chat JSONL rows with a SHA-256 sidecar manifest."""
    if not rows:
        raise ValueError("Cannot export an empty chat dataset")
    normalized = [{"messages": sft_row_to_messages(row)} for row in rows]
    payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in normalized) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".writing")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(destination)
    receipt = {
        "path": str(destination),
        "row_count": len(normalized),
        "jsonl_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "rows_sha256": digest(normalized),
        "metadata": metadata or {},
        "exported_at": datetime.now(UTC).isoformat(),
    }
    write_json(destination.with_suffix(".manifest.json"), receipt)
    return receipt


def load_chat_jsonl(path: Path) -> list[list[dict[str, str]]]:
    """Load and validate OpenAI chat JSONL or 3-field SFT JSONL rows."""
    messages_list: list[list[dict[str, str]]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name}:{number}: invalid JSON") from error
        messages_list.append(sft_row_to_messages(row))
    if not messages_list:
        raise ValueError(f"{path.name}: dataset is empty")
    return messages_list


def _apply_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool | None,
) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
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


def build_shifted_sft_example(
    messages: list[dict[str, str]],
    tokenizer: Any,
    *,
    max_seq_length: int,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Build next-token-shifted SFT inputs, targets, and assistant-only loss weights."""
    if max_seq_length < 2:
        raise ValueError("max_seq_length must be at least 2")
    validated = sft_row_to_messages({"messages": messages})
    prompt_tokens = _apply_template(
        tokenizer,
        validated[:-1],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    full_tokens = _apply_template(
        tokenizer,
        validated,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    if len(full_tokens) > max_seq_length:
        raise ValueError(
            f"Sequence length {len(full_tokens)} exceeds max_seq_length={max_seq_length}; "
            "increase max_seq_length rather than silently truncating data"
        )
    if len(full_tokens) <= len(prompt_tokens):
        raise ValueError("Rendered conversation has no assistant tokens after the prompt")
    if full_tokens[: len(prompt_tokens)] != prompt_tokens:
        raise ValueError("Chat template changed the prompt prefix when adding the assistant turn")
    input_tokens = full_tokens[:-1]
    target_tokens = full_tokens[1:]
    # target_tokens[i] predicts full_tokens[i + 1]; supervise starting at full_tokens[len(prompt)].
    supervised_start = len(prompt_tokens) - 1
    weights = [0.0] * supervised_start + [1.0] * (len(target_tokens) - supervised_start)
    return {
        "input_tokens": input_tokens,
        "target_tokens": target_tokens,
        "weights": weights,
        "prompt_tokens": len(prompt_tokens),
        "total_tokens": len(full_tokens),
        "assistant_tokens": len(full_tokens) - len(prompt_tokens),
    }
