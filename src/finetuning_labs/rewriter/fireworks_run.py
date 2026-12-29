"""Fireworks Serverless SFT and evaluation runner for the English rewriter."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..core import code_provenance, digest, export_chat_jsonl, write_json
from ..fireworks import (
    FireworksSFTConfig,
    fireworks_chat_backend,
    resolve_model_preset,
    run_fireworks_sft,
)
from .boost_data import verify_holdouts
from .comparison import markdown, paired_report
from .evaluation import (
    bundle_identity,
    evaluation_bundle,
    generate_cases,
    hosted_backend,
    judge_cases,
)
from .hf_data import SPLITS, english_splits
from .reviewed_publication import audit_publication

PROJECT = Path(__file__).resolve().parents[3]


def _verify_all_rewriter_freezes(
    project_root: Path,
    release: Path,
    en_rows: dict[str, list[dict[str, Any]]],
    en_guides: dict[str, list[dict[str, Any]]],
    support: list[dict[str, Any]],
) -> dict[str, str]:
    """Verify holdout-freeze, english-holdout-freeze, and validation-freeze manifests."""
    holdout_path = project_root / "data/rewriter/holdout-freeze.json"
    holdout_freeze = json.loads(holdout_path.read_text(encoding="utf-8"))
    verify_holdouts(
        {name: (release / name).read_bytes() for name in holdout_freeze}, holdout_freeze
    )

    english_path = project_root / "data/rewriter/english-holdout-freeze.json"
    english_freeze = json.loads(english_path.read_text(encoding="utf-8"))
    for split, expected in english_freeze.items():
        ids = [m["id"] for m in support if m["split"] == split and m["language"] == "en"]
        if (
            len(en_rows[split]) != expected["count"]
            or digest(en_rows[split]) != expected["data_sha256"]
            or digest(en_guides[split]) != expected["sft_sha256"]
            or ids != expected["case_ids"]
        ):
            raise ValueError(f"English holdout freeze mismatch for split {split!r}")

    val_path = project_root / "data/rewriter/validation-freeze.json"
    val_freeze = json.loads(val_path.read_text(encoding="utf-8"))
    bundle_dir = project_root / "data/rewriter" / val_freeze["bundle"]
    for rel_name, expected_sha in val_freeze["files"].items():
        actual_sha = hashlib.sha256((bundle_dir / rel_name).read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"Validation freeze mismatch for {rel_name!r}")

    return {
        "holdout_freeze_sha256": hashlib.sha256(holdout_path.read_bytes()).hexdigest(),
        "english_holdout_freeze_sha256": hashlib.sha256(english_path.read_bytes()).hexdigest(),
        "validation_freeze_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
    }


def _split_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    word_counts = sorted(len(row["input"].split()) for row in rows)
    identity_count = sum(1 for row in rows if row["input"] == row["output"])
    modes = Counter(row["mode"] for row in rows)
    buckets = Counter(
        "short_lt_30w" if w < 30 else ("medium_30_150w" if w < 150 else "long_ge_150w")
        for w in word_counts
    )
    median_words = word_counts[len(word_counts) // 2] if word_counts else 0
    return {
        "count": len(rows),
        "median_input_words": median_words,
        "identity_count": identity_count,
        "identity_rate_pct": round(100.0 * identity_count / len(rows), 2) if rows else 0.0,
        "modes": dict(modes),
        "length_buckets": dict(buckets),
    }


def export_english_rewriter_chat(
    output_dir: Path,
    *,
    project_root: Path = PROJECT,
) -> dict[str, Any]:
    """Audit data/rewriter/current, verify all three freezes, and export English train/dev JSONL."""
    release = project_root / "data/rewriter/current"
    audit_publication(release)

    rows = {
        split: [
            json.loads(line)
            for line in (release / f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for split in SPLITS
    }
    guides = {
        split: [
            json.loads(line)
            for line in (release / f"sft/{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for split in SPLITS
    }
    support = json.loads((release / "supporting.json").read_text(encoding="utf-8"))
    english_rows, english_guides = english_splits(rows, guides, support)
    verified_freezes = _verify_all_rewriter_freezes(
        project_root, release, english_rows, english_guides, support
    )

    val_inputs = {row["input"] for row in english_rows["validation"]}
    exported_inputs = {row["input"] for row in english_rows["train"]} | {
        row["input"] for row in english_rows["dev"]
    }
    if val_inputs & exported_inputs:
        raise ValueError("Validation input overlapped with exported train or dev rows")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_receipt = export_chat_jsonl(
        english_guides["train"],
        output_dir / "train.jsonl",
        metadata={"source": "data/rewriter/current", "split": "train", "language": "en"},
    )
    dev_receipt = export_chat_jsonl(
        english_guides["dev"],
        output_dir / "dev.jsonl",
        metadata={"source": "data/rewriter/current", "split": "dev", "language": "en"},
    )
    summary = {
        "source": "data/rewriter/current",
        "language": "en",
        "train": train_receipt,
        "dev": dev_receipt,
        "distributions": {
            "train": _split_distribution(english_rows["train"]),
            "dev": _split_distribution(english_rows["dev"]),
        },
        "verified_freezes": verified_freezes,
        "validation_excluded": not bool(val_inputs & exported_inputs),
        "provenance": code_provenance(Path(__file__)),
    }
    write_json(output_dir / "export.json", summary)
    return summary


def run_rewriter_fireworks_eval(
    output_dir: Path,
    *,
    model: str,
    arm: str = "tuned",
    validation_source: str = "current",
    max_output_tokens: int = 2048,
    temperature: float = 0.0,
    workers: int = 4,
    project_root: Path = PROJECT,
) -> dict[str, Any]:
    """Generate frozen English validation rewrites through Fireworks SMI using core generate_cases."""
    if validation_source not in {"current", "reviewed-v2"}:
        raise ValueError("validation_source must be 'current' or 'reviewed-v2'")
    bundle_path = project_root / f"data/rewriter/{validation_source}/validation-bundle"
    bundle = evaluation_bundle(bundle_path, english_only=True)
    config = {
        "backend": "fireworks_chat",
        "model": model,
        "arm": arm,
        "validation_source": validation_source,
        "english_only": True,
        "validation_count": len(bundle.cases),
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
    } | code_provenance(Path(__file__))
    backend = fireworks_chat_backend(config)
    rows = generate_cases(bundle, output_dir / arm, config, backend, workers=workers)
    return {
        "arm": arm,
        "model": model,
        "validation_count": len(rows),
        "bundle_sha256": bundle_identity(bundle),
        "output_dir": str(output_dir / arm),
    }


def judge_rewriter_fireworks_eval(
    run_dir: Path,
    *,
    arms: list[str],
    validation_source: str = "current",
    workers: int = 4,
    project_root: Path = PROJECT,
) -> dict[str, Any]:
    """Judge generated Fireworks rewriter arms with the repository Sol rubric."""
    bundle_path = project_root / f"data/rewriter/{validation_source}/validation-bundle"
    bundle = evaluation_bundle(bundle_path, english_only=True)
    settings = tomllib.loads((project_root / "configs/rewriter.toml").read_text(encoding="utf-8"))
    judge_config = settings["judge"] | {
        "rubric": (bundle_path / "supporting/judge-system.txt").read_text(encoding="utf-8")
    }
    judge = hosted_backend(judge_config, judge=True)
    results: dict[str, Any] = {}
    for arm in arms:
        judge_cases(
            bundle,
            run_dir / arm,
            run_dir / f"{arm}-judge",
            judge_config,
            judge,
            workers=workers,
        )
        results[arm] = json.loads(
            (run_dir / f"{arm}-judge/metrics.json").read_text(encoding="utf-8")
        )
    if set(arms) >= {"stock", "tuned"}:
        report = paired_report(
            bundle,
            run_dir / "stock",
            run_dir / "tuned",
            run_dir / "stock-judge",
            run_dir / "tuned-judge",
        )
        write_json(run_dir / "comparison/comparison.json", report)
        (run_dir / "comparison/REPORT.md").write_text(markdown(report), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    exp = subparsers.add_parser("export", help="Export verified English train/dev chat JSONL.")
    exp.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT / "artifacts/fireworks/rewriter-data",
    )

    tr = subparsers.add_parser("train", help="Run or dry-run Fireworks serverless LoRA SFT.")
    tr.add_argument("--preset", default="glm-5p3-flash")
    tr.add_argument("--data-dir", type=Path, default=PROJECT / "artifacts/fireworks/rewriter-data")
    tr.add_argument(
        "--output-dir", type=Path, default=PROJECT / "artifacts/fireworks/rewriter-glm-sft"
    )
    tr.add_argument("--output-model-id", default="rewriter-glm-5p3-flash-sft")
    tr.add_argument("--training-tier", choices=["free", "paid"], default="free")
    tr.add_argument("--lora-rank", type=int, default=16)
    tr.add_argument("--lora-alpha", type=int, default=32)
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--learning-rate", type=float, default=1e-4)
    tr.add_argument("--max-seq-length", type=int, default=32768)
    tr.add_argument("--dry-run", action="store_true")

    ev = subparsers.add_parser(
        "eval-generate", help="Run frozen English validation cases through Fireworks inference."
    )
    ev.add_argument("--model", required=True)
    ev.add_argument("--arm", choices=["stock", "tuned"], default="tuned")
    ev.add_argument("--validation-source", choices=["current", "reviewed-v2"], default="current")
    ev.add_argument(
        "--output-dir", type=Path, default=PROJECT / "artifacts/fireworks/rewriter-eval"
    )
    ev.add_argument("--workers", type=int, default=4)

    jg = subparsers.add_parser("eval-judge", help="Judge Fireworks rewriter outputs with Sol.")
    jg.add_argument("--run-dir", type=Path, required=True)
    jg.add_argument("--arm", choices=["stock", "tuned"], action="append", required=True)
    jg.add_argument("--validation-source", choices=["current", "reviewed-v2"], default="current")
    jg.add_argument("--workers", type=int, default=4)

    args = parser.parse_args(argv)
    if args.command == "export":
        print(json.dumps(export_english_rewriter_chat(args.output_dir), indent=2))
    elif args.command == "train":
        if any((args.data_dir / name).exists() for name in ("train.jsonl", "dev.jsonl")):
            with TemporaryDirectory() as tmp:
                export_english_rewriter_chat(Path(tmp))
                for name in ("train.jsonl", "dev.jsonl"):
                    cached = args.data_dir / name
                    if (
                        not cached.is_file()
                        or cached.read_bytes() != (Path(tmp) / name).read_bytes()
                    ):
                        raise ValueError(
                            f"Missing or stale {name}. Run export again before training."
                        )
        else:
            export_english_rewriter_chat(args.data_dir)
        preset = resolve_model_preset(
            args.preset, config_path=PROJECT / "configs/fireworks-models.json"
        )
        cfg = FireworksSFTConfig(
            base_model=preset["base_model"],
            tokenizer_model=preset["tokenizer_model"],
            output_model_id=args.output_model_id,
            training_tier=args.training_tier,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            max_seq_length=args.max_seq_length,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            enable_thinking=preset.get("enable_thinking", False),
        )
        result = run_fireworks_sft(
            cfg,
            args.data_dir / "train.jsonl",
            args.output_dir,
            dev_jsonl=args.data_dir / "dev.jsonl",
            dry_run=args.dry_run,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "eval-generate":
        result = run_rewriter_fireworks_eval(
            args.output_dir,
            model=args.model,
            arm=args.arm,
            validation_source=args.validation_source,
            workers=args.workers,
        )
        print(json.dumps(result, indent=2))
    else:
        result = judge_rewriter_fireworks_eval(
            args.run_dir,
            arms=args.arm,
            validation_source=args.validation_source,
            workers=args.workers,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
