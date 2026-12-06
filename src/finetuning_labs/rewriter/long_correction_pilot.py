"""Run and stage an English long-document correction pilot."""

import argparse
import json
from pathlib import Path

from .arka_pipeline import GENERATION_PROMPT, run_generation
from .benchmark import Case, Rules, deterministic_checks
from .diverse_expansion import (
    complete_decisions,
    exact_sol_pass,
    expansion_leakage_index,
    is_native_strong,
    native_rejection,
    stage_expansion_dataset,
    validate_diverse_candidate,
)
from .evaluation import digest, write_json
from .scale_data import VERIFY_SYSTEM, review_candidates
from .training import PROJECT, Example, token_audit

PILOT = PROJECT / "data/rewriter/expansions/long-self-corrections"
AUTHORING_PROMPT = GENERATION_PROMPT.replace(
    "Scenario:\n{seed_instruction}",
    """Plan the clean target first. Build the rough input from that same content in the same
order. Insert only the explicit correction from the scenario near its intended position.
Add natural spoken or drafting imperfections suitable for the mode. When writing the final
target, remove the obsolete instruction and speech-repair wording. Keep the nearby unaffected
number or action, including its own role. Preserve every actor, assignment and condition.
Keep optional suggestions optional, tentative decisions tentative, and required actions required.
Do not expand brief facts into new instructions in the target. If you add fictional detail to
make the draft substantive, preserve the same detail in both fields. Use local edits unless
the mode needs organization. Check every paragraph through the closing line.

Scenario:
{seed_instruction}""",
)
SOL_REVIEW = (
    VERIFY_SYSTEM
    + """
For these long documents, independently trace each explicit self-correction from the source.
For a value replacement, check the role of the corrected value and any nearby value that
must survive. For a cancellation, check which action was canceled, the surviving action,
the exact scope of its condition, and any nearby action that must survive independently.
Read to the end and reject omitted or invented facts, assignments, conditions, or exceptions.
"""
)
REVIEW_OPTIONS = {
    "prefix": "sol",
    "model": "openai/gpt-6.1-sol",
    "batch_size": 1,
    "workers": 4,
    "max_tokens": 4096,
}
SOL_SECOND_REVIEW = SOL_REVIEW + "\nIndependently identify and explain concrete discrepancies."


def correction_issues(row, plan):
    """Check case-specific evidence before a semantic reviewer sees the pair."""
    failures = []
    for side, key, terms, forbidden in (
        ("source", "input", plan.get("source_terms", ()), ()),
        ("target", "output", plan.get("target_terms", ()), tuple(plan.get("obsolete_phrases", ()))),
    ):
        case = Case(
            id="correction-check",
            input=row["input"],
            output=row["output"],
            mode=row["mode"],
            checks="",
            rules=Rules(required_any=tuple((term,) for term in terms), forbidden=forbidden),
        )
        failures.extend(f"{side} {issue}" for issue in deterministic_checks(case, row[key]))
    return failures


def write_review_batch(root, pairs):
    generation = root / "generation"
    generation.mkdir(parents=True, exist_ok=True)
    (generation / "candidates.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row, _ in pairs)
    )
    write_json(generation / "supporting.json", [meta for _, meta in pairs])


def prepare_review(root):
    from transformers import AutoTokenizer

    rows = [json.loads(line) for line in (root / "candidates.jsonl").read_text().splitlines()]
    metadata = json.loads((root / "supporting.json").read_text())
    preset = json.loads((PROJECT / "configs/training-models.json").read_text())["350m"]
    tokenizer = AutoTokenizer.from_pretrained(
        preset["model_id"], revision=preset["model_revision"], token=False
    )
    heldout = expansion_leakage_index()
    pairs = list(zip(rows, metadata, strict=True))
    for row, meta in pairs:
        if digest(row) != meta["row_sha256"]:
            raise ValueError(f"Candidate hash differs for {meta['id']}")
        issues = meta["mechanical_issues"]
        issues.extend(correction_issues(row, meta))
        issues.extend(validate_diverse_candidate(row["input"], row["output"], meta["context"]))
        if heldout.matches(row["input"]) or heldout.matches(row["output"]):
            issues.append("heldout_overlap")
        if not complete_decisions(meta):
            issues.append("incomplete_native_decisions")
        if native_rejection(meta):
            issues.append("native_veto")

        case = Case(id=meta["id"], context=meta["context"], **row)
        example = Example(case, "train", meta["source_group"], "long", "independent", case.id)
        try:
            audit = token_audit(example, tokenizer)
        except ValueError as error:
            issues.append(f"350m token audit: {error}")
        else:
            meta["tokens_350m"] = {
                key: value for key, value in audit.items() if key.endswith("_tokens")
            }
        meta["mechanical_issues"] = sorted(set(issues))
    write_review_batch(root, pairs)
    return pairs


def verify_and_stage(root, stage):
    pairs = prepare_review(root)
    if not any(not meta["mechanical_issues"] for _, meta in pairs):
        return {"staged_pairs": 0, "reason": "No candidate cleared the pre-review checks."}

    review_candidates(root, system_prompt=SOL_REVIEW, **REVIEW_OPTIONS)
    report = json.loads((root / "sol-reviews.json").read_text())
    first = {review["id"]: review for review in report["reviews"]}
    needs_second = [
        (row, meta)
        for row, meta in pairs
        if not meta["mechanical_issues"]
        and exact_sol_pass(first.get(meta["id"]), row, meta)
        and not is_native_strong(meta)
    ]
    if needs_second:
        adjudication = root / "adjudication"
        write_review_batch(adjudication, needs_second)
        review_candidates(
            adjudication,
            system_prompt=SOL_SECOND_REVIEW,
            **REVIEW_OPTIONS,
        )
    if not report["reviews"]:
        return {"staged_pairs": 0, "reason": "No completed Sol reviews were recorded."}
    return stage_expansion_dataset(root, stage, namespace=PILOT.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("generate", "verify"))
    parser.add_argument(
        "--plan", type=Path, help="Use a fresh source plan with the revised prompt."
    )
    parser.add_argument("--run", type=Path, default=PILOT / "run")
    parser.add_argument("--stage", type=Path, default=PILOT / "staged")
    args = parser.parse_args()
    if args.step == "generate":
        plan_path = args.plan or PILOT / "source-plan.json"
        plans = json.loads(plan_path.read_text())
        for plan in plans:
            plan.update(language="en", length="long", split="train", identity=False)
            plan.setdefault("source_group", plan["id"])
            plan.setdefault("context", {})
        result = run_generation(
            args.run,
            plans_override=plans,
            prompt_override=AUTHORING_PROMPT if args.plan else None,
        )
    else:
        result = verify_and_stage(args.run, args.stage)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
