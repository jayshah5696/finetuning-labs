"""Read-only adapters for published rewrites and writing review drafts."""

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .core import digest
from .rewriter.benchmark import COMMON_SYSTEM, MODES, Case
from .skills import writing


def rewriter_case(row, guide, meta, reviews):
    if digest(row) != meta["row_sha256"]:
        raise ValueError("Stale rewriter metadata")
    case = Case(id=meta["id"], **row, context=meta["context"], language=meta["language"])
    if guide != {
        "system": COMMON_SYSTEM + MODES[case.mode],
        "user": case.user_message(),
        "assistant": case.output,
    }:
        raise ValueError(f"Stale prompt for {case.id}")
    result = {
        **row,
        "id": case.id,
        "split": meta["split"],
        "language": meta["language"],
        "system": guide["system"],
        "user": guide["user"],
        "reviews": reviews,
        "scores": {k.split(".")[-1]: v["score"] for k, v in meta["decisions"].items()},
        "rules": meta.get("rules"),
        "source_hash": meta["row_sha256"],
    }
    return result | {"hash": digest(result)}


def rewriter_rows():
    root = writing.PROJECT / "data/rewriter/current"
    support = json.loads((root / "supporting.json").read_text())
    reviews = defaultdict(list)
    for path in sorted((root / "reviews").glob("*.json")):
        report = json.loads(path.read_text())
        for review in report["reviews"]:
            key = review["id"], review["row_sha256"]
            reviews[key].append(
                {
                    "model": report["reviewer_model"],
                    **{
                        k: review[k]
                        for k in (
                            "input_verdict",
                            "output_verdict",
                            "pair_verdict",
                            "verdict",
                            "critique",
                        )
                    },
                }
            )
    results = []
    for split in ("train", "dev", "validation"):
        data, guides = [
            (root / folder / f"{split}.jsonl").read_text().splitlines()
            for folder in ("data", "sft")
        ]
        metadata = [m for m in support if m["split"] == split]
        for line, guide, m in zip(data, guides, metadata, strict=True):
            results.append(
                rewriter_case(
                    json.loads(line), json.loads(guide), m, reviews[m["id"], m["row_sha256"]]
                )
            )
    return results


def writing_rows(path=None):
    if path is None:
        path = writing.DEFAULT_CASES_PATH.with_name("review-drafts.jsonl")
    drafts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        draft = json.loads(line)
        if draft["id"] in drafts or not draft["output"].strip():
            raise ValueError(f"Duplicate or empty writing draft: {draft['id']}")
        drafts[draft["id"]] = draft
    version = hashlib.sha256(Path(writing.__file__).read_bytes()).hexdigest()
    rows = []
    for case in writing.load_writing_cases():
        draft = drafts.pop(case.id, None)
        if not draft or draft["request_sha256"] != digest(
            [writing.WRITING_SKILL_PROMPT, asdict(case)]
        ):
            raise ValueError(f"Stale or missing writing draft: {case.id}")
        row = {
            **asdict(case),
            "system": writing.WRITING_SKILL_PROMPT,
            "version": version,
            "author": draft["author"],
            "output": draft["output"],
            "grade": writing.grade_writing_output(draft["output"], case),
        }
        rows.append(row | {"hash": digest(row)})
    if drafts:
        raise ValueError("Unknown writing draft IDs")
    return rows


def grade_draft(row, draft):
    if not isinstance(draft, str) or len(draft) > 16000:
        raise ValueError("Draft must be at most 16,000 characters.")
    if not draft.strip():
        return None
    case = writing.WritingCase(**{k: row[k] for k in writing.WritingCase.__dataclass_fields__})
    return writing.grade_writing_output(draft, case)
