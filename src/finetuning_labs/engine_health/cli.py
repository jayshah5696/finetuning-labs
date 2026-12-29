"""CLI for N-CMAPSS multi-component engine health dataset, baseline, LLM eval, and Tinker runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..core import digest
from ..tinker import (
    TinkerGRPOConfig,
    TinkerSFTConfig,
    resolve_tinker_preset,
    run_tinker_grpo,
    run_tinker_sft,
)
from .baseline import constant_early_reward, evaluate_llm_predictions, run_tabular_baseline
from .dataset import (
    build_ncmapss_windows,
    download_ncmapss_files,
    export_engine_health_sft,
)
from .reward import score_engine_explanation

PROJECT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    dl = subparsers.add_parser("download", help="Download N-CMAPSS HDF5 files to local cache.")
    dl.add_argument("--raw-dir", type=Path, default=PROJECT / "artifacts/engine-health/raw")
    dl.add_argument("--force", action="store_true")

    prep = subparsers.add_parser(
        "prepare", help="Build unit-safe windows and export SFT and GRPO datasets."
    )
    prep.add_argument("--raw-dir", type=Path, default=PROJECT / "artifacts/engine-health/raw")
    prep.add_argument(
        "--processed-dir", type=Path, default=PROJECT / "artifacts/engine-health/processed"
    )
    prep.add_argument("--sft-dir", type=Path, default=PROJECT / "artifacts/engine-health/sft")
    prep.add_argument("--windows-per-cycle", type=int, default=3)
    prep.add_argument("--dev-unit-fraction", type=float, default=0.34)
    prep.add_argument("--max-sft-train", type=int, help="Optionally cap the SFT training split.")
    export = subparsers.add_parser(
        "export", help="Rebuild warm-start and GRPO data from processed windows."
    )
    export.add_argument(
        "--processed-dir", type=Path, default=PROJECT / "artifacts/engine-health/processed"
    )
    export.add_argument("--sft-dir", type=Path, default=PROJECT / "artifacts/engine-health/sft")
    export.add_argument("--max-sft-train", type=int)

    base = subparsers.add_parser(
        "baseline", help="Run tabular HistGradientBoosting baseline and cheat floors."
    )
    base.add_argument(
        "--processed-dir", type=Path, default=PROJECT / "artifacts/engine-health/processed"
    )
    base.add_argument(
        "--output-dir", type=Path, default=PROJECT / "artifacts/engine-health/baseline"
    )

    ev = subparsers.add_parser(
        "eval-llm", help="Score saved LLM prediction JSONL on dev or test with per-unit metrics."
    )
    ev.add_argument("--predictions-jsonl", type=Path, required=True)
    ev.add_argument("--split", choices=["dev", "test"], default="dev")
    ev.add_argument(
        "--processed-dir", type=Path, default=PROJECT / "artifacts/engine-health/processed"
    )
    ev.add_argument("--output-dir", type=Path, default=PROJECT / "artifacts/engine-health/llm-eval")

    sft = subparsers.add_parser("train-sft", help="Run or dry-run Tinker SFT warm start.")
    sft.add_argument("--preset", default="inkling-2-mini")
    sft.add_argument("--sft-dir", type=Path, default=PROJECT / "artifacts/engine-health/sft")
    sft.add_argument(
        "--output-dir", type=Path, default=PROJECT / "artifacts/engine-health/tinker-sft"
    )
    sft.add_argument("--epochs", type=int, default=2)
    sft.add_argument("--batch-size", type=int, default=8)
    sft.add_argument("--lora-rank", type=int, default=16)
    sft.add_argument("--learning-rate", type=float, default=1e-4)
    sft.add_argument("--dry-run", action="store_true")

    grpo = subparsers.add_parser("train-grpo", help="Run or dry-run Tinker GRPO with exact reward.")
    grpo.add_argument("--preset", default="inkling-2-mini")
    grpo.add_argument(
        "--prompts-jsonl",
        type=Path,
        default=PROJECT / "artifacts/engine-health/sft/grpo_prompts.jsonl",
    )
    grpo.add_argument(
        "--output-dir", type=Path, default=PROJECT / "artifacts/engine-health/tinker-grpo"
    )
    grpo.add_argument("--init-state-path", default=None)
    grpo.add_argument("--steps", type=int, default=100)
    grpo.add_argument("--prompts-per-step", type=int, default=8)
    grpo.add_argument("--group-size", type=int, default=4)
    grpo.add_argument("--lora-rank", type=int, default=16)
    grpo.add_argument("--learning-rate", type=float, default=2e-5)
    grpo.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "download":
        print(json.dumps(download_ncmapss_files(args.raw_dir, force=args.force), indent=2))
    elif args.command == "export":
        print(
            json.dumps(
                export_engine_health_sft(
                    args.processed_dir, args.sft_dir, max_train_rows=args.max_sft_train
                ),
                indent=2,
            )
        )
    elif args.command == "prepare":
        h5_files = sorted(args.raw_dir.glob("*.h5"))
        if not h5_files:
            raise FileNotFoundError(
                f"No .h5 files found in {args.raw_dir}; run 'download' or place N-CMAPSS files there"
            )
        build_ncmapss_windows(
            h5_files,
            args.processed_dir,
            windows_per_cycle=args.windows_per_cycle,
            dev_unit_fraction=args.dev_unit_fraction,
        )
        receipt = export_engine_health_sft(
            args.processed_dir, args.sft_dir, max_train_rows=args.max_sft_train
        )
        print(json.dumps(receipt, indent=2))
    elif args.command == "baseline":
        print(json.dumps(run_tabular_baseline(args.processed_dir, args.output_dir), indent=2))
    elif args.command == "eval-llm":
        report = evaluate_llm_predictions(
            args.processed_dir, args.predictions_jsonl, args.output_dir, split=args.split
        )
        print(json.dumps(report, indent=2))
    elif args.command == "train-sft":
        preset = resolve_tinker_preset(
            args.preset, config_path=PROJECT / "configs/tinker-models.json"
        )
        cfg = TinkerSFTConfig(
            base_model=preset["base_model"],
            tokenizer_model=preset["tokenizer_model"],
            free_tier=preset.get("free_tier", True),
            lora_rank=args.lora_rank,
            max_seq_length=min(8192, preset["max_seq_length"]),
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            enable_thinking=preset.get("enable_thinking", False),
        )
        result = run_tinker_sft(
            cfg,
            args.sft_dir / "train.jsonl",
            args.output_dir,
            dev_jsonl=args.sft_dir / "dev.jsonl",
            dry_run=args.dry_run,
        )
        print(json.dumps(result, indent=2))
    else:
        preset = resolve_tinker_preset(
            args.preset, config_path=PROJECT / "configs/tinker-models.json"
        )
        prompts = [
            json.loads(line)
            for line in args.prompts_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        receipt_path = args.prompts_jsonl.with_name("export_receipt.json")
        receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
        if not prompts or receipt.get("grpo_prompts", {}).get("sha256") != digest(prompts):
            raise ValueError(
                "Missing, empty or changed GRPO export. Run engine-health-export again."
            )
        cfg = TinkerGRPOConfig(
            base_model=preset["base_model"],
            tokenizer_model=preset["tokenizer_model"],
            free_tier=preset.get("free_tier", True),
            lora_rank=args.lora_rank,
            max_seq_length=min(8192, preset["max_seq_length"]),
            steps=args.steps,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            learning_rate=args.learning_rate,
            enable_thinking=preset.get("enable_thinking", False),
            init_state_path=args.init_state_path,
        )

        def score_rollout(record, text):
            grade = score_engine_explanation(record, text)
            grade["constant_early_reward"] = constant_early_reward(record)
            return grade

        result = run_tinker_grpo(
            cfg,
            prompts,
            score_rollout,
            args.output_dir,
            dry_run=args.dry_run,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
