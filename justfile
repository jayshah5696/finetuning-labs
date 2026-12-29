default:
    @just --list

sync:
    uv sync --locked

test:
    uv run --locked --group data --group hosted pytest -q

check: test
    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked finetuning-labs audit

build:
    uv build

review:
    uv run --locked finetuning-labs review --output artifacts/benchmark-review.html

export:
    uv run --locked finetuning-labs export --output artifacts/benchmark-guide.jsonl

tokens:
    uv run --locked --group data finetuning-labs tokens --report artifacts/benchmark-tokens.json

training-audit:
    uv run --locked --group data python -m finetuning_labs.rewriter.training --run data/rewriter/training/v3-20261027 --audit --allow-historical-freeze

# The target above audits historical mechanics; that pilot failed independent data review.
reviewed-audit:
    uv run --locked --group data --group hosted python -c 'from pathlib import Path; from finetuning_labs.rewriter.reviewed_publication import audit_publication; print({"verified_files": len(audit_publication(Path("data/rewriter/current")))})'
    uv run --locked finetuning-labs --bundle data/rewriter/reviewed-v2/validation-bundle audit
    uv run --locked finetuning-labs --bundle data/rewriter/current/validation-bundle audit

notebook dataset_revision="37188b56128f6ccaead17b7deaf082ed78e6a513" model_size="350m":
    uv run --locked python scripts/build_lora_notebook.py --dataset-revision {{dataset_revision}} --model-size {{model_size}}

notebook-check output="artifacts/lora-notebook-check":
    uv run --locked --group data --group training python scripts/check_lora_notebook.py --output {{output}}

fireworks-rewriter-export output="artifacts/fireworks/rewriter-data":
    uv run --locked --group data --group hosted python -m finetuning_labs.rewriter.fireworks_run export --output-dir {{output}}

fireworks-rewriter-dry-run data="artifacts/fireworks/rewriter-data" output="artifacts/fireworks/rewriter-glm-dry-run":
    uv run --locked --group data --group hosted python -m finetuning_labs.rewriter.fireworks_run train --preset glm-5p3-flash --data-dir {{data}} --output-dir {{output}} --dry-run

writing-skill-audit:
    uv run --locked python -m finetuning_labs.skills.writing audit

engine-health-download:
    uv run --locked --group engine-health python -m finetuning_labs.engine_health.cli download

engine-health-prepare:
    uv run --locked --group engine-health python -m finetuning_labs.engine_health.cli prepare

engine-health-review:
    uv run --locked python -m finetuning_labs.engine_health.review

engine-health-export:
    uv run --locked --group engine-health python -m finetuning_labs.engine_health.cli export

engine-health-baseline:
    uv run --locked --group engine-health python -m finetuning_labs.engine_health.cli baseline

engine-health-dry-run:
    uv run --locked --group tinker --group engine-health python -m finetuning_labs.engine_health.cli train-sft --dry-run
    uv run --locked --group tinker --group engine-health python -m finetuning_labs.engine_health.cli train-grpo --dry-run

# Evaluation and publication commands have explicit output paths and run IDs.
# See README.md. Neither is part of the default offline check.
