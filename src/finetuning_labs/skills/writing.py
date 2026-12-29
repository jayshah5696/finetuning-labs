"""Writing skill-to-weights benchmark, mechanical veto gate, SFT builder, and blind Sol eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tomllib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core import code_provenance, export_chat_jsonl, run_manifest, saved_call, write_json
from ..fireworks import (
    FireworksSFTConfig,
    fireworks_chat_backend,
    resolve_model_preset,
    run_fireworks_sft,
)

PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_CASES_PATH = PROJECT / "data/skills/writing/cases.jsonl"

NEUTRAL_SYSTEM_PROMPT = "You are a helpful technical writer. Respond directly to the user request."

WRITING_SKILL_PROMPT = (
    "Follow these writing rules strictly for every response:\n"
    "1. Start with the main point, problem, or result. Cut preambles, hedging, and generic closers.\n"
    "2. Use short, direct sentences in active voice with everyday words.\n"
    "3. Preserve every exact number, filename, symbol, fact order, and constraint supplied by the user.\n"
    "4. Never use em dashes, en dashes, horizontal bars, double hyphens as dashes, curly quotes, "
    "or decorative emojis.\n"
    "5. Never use abstract metaphor nouns such as substrate, ratchet, wedge, flywheel, north star, "
    "tapestry, bedrock, nexus, vantage, or locus.\n"
    "6. Never use AI vocabulary tells or their inflections: delve, pivotal, testament, underscore, "
    "vibrant, foster, showcase, interplay, intricate, breathtaking, groundbreaking, leverage, "
    "seamless, robust, synergy, or abstract landscape.\n"
    "7. Never include chatbot filler or openers such as 'Great question', 'Certainly', 'Of course', "
    "'Here is the thing', 'I hope this helps', 'Hope it helps', 'Let me know if', 'In order to', "
    "'Due to the fact that', or 'It is important to note that'.\n"
    "8. Return only the requested prose."
)

WRITING_JUDGE_RUBRIC = (
    "You are a strict, blind writing quality reviewer. You receive a JSON packet with 'case_id', "
    "'prompt', 'required_literals', 'ordered_fact_pairs', and 'candidate'. Judge ONLY the candidate "
    "against the prompt and plain technical writing rules: factual faithfulness (every number, name, "
    "direction, and constraint preserved accurately), task completion (answers the prompt without "
    "copying instructions or dumping bare keywords), plain direct prose (active voice, short clear "
    "sentences, no filler), and absence of AI slop/cliches/dashes/chatbot preambles. "
    "Return strict JSON matching the schema. Fail closed if facts are reversed, invented, or omitted."
)

BANNED_METAPHOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in [
        ("substrate", r"\bsubstrates?\b"),
        ("ratchet", r"\bratchets?\b"),
        ("wedge", r"\bwedges?\b"),
        ("flywheel", r"\bflywheels?\b"),
        ("north star", r"\bnorth stars?\b"),
        ("tapestry", r"\btapestr(?:y|ies)\b"),
        ("bedrock", r"\bbedrocks?\b"),
        ("nexus", r"\bnexus(?:es)?\b"),
        ("vantage", r"\bvantages?\b"),
        ("locus", r"\blocus\b"),
    ]
)

AI_VOCAB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in [
        ("delve", r"\bdelv(?:e|es|ed|ing)\b"),
        ("pivotal", r"\bpivotal(?:ly)?\b"),
        ("testament", r"\btestaments?\b"),
        ("underscore", r"\bunderscor(?:e|es|ed|ing)\b"),
        ("vibrant", r"\bvibran(?:t|cy)\b"),
        ("foster", r"\bfoster(?:s|ed|ing)?\b"),
        ("showcase", r"\bshowcas(?:e|es|ed|ing)\b"),
        ("interplay", r"\binterplay\b"),
        ("intricate", r"\bintrica(?:te|tely|cy|cies)\b"),
        ("breathtaking", r"\bbreathtaking(?:ly)?\b"),
        ("groundbreaking", r"\bgroundbreaking\b"),
        ("leverage", r"\bleverag(?:e|es|ed|ing)\b"),
        ("seamless", r"\bseamless(?:ly|ness)?\b"),
        ("robust", r"\brobust(?:ly|ness)?\b"),
        ("synergy", r"\bsynerg(?:y|ies|istic|iz(?:e|es|ed|ing))\b"),
        ("landscape", r"\blandscapes?\b"),
        ("game_changer", r"\bgame[- ]changers?\b"),
        ("realm", r"\brealms?\b"),
        ("crucial", r"\bcrucial(?:ly)?\b"),
        ("comprehensive", r"\bcomprehensive(?:ly)?\b"),
    ]
)

CHATBOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in [
        ("hope_helps", r"\b(?:i\s+)?hope(?:fully)?\s+(?:this|it|that)\s+helps\b"),
        ("great_question", r"\bgreat\s+question\b"),
        ("let_me_know", r"\blet\s+me\s+know\s+if\b"),
        ("feel_free", r"\bfeel\s+free\s+to\s+reach\s+out\b"),
        ("glad_to_help", r"\b(?:i(?:'d|\s+would)\s+be\s+)?(?:glad|happy)\s+to\s+help\b"),
        ("certainly", r"(?:^|\n|[.!?]\s+)certainly\b"),
        ("of_course", r"(?:^|\n|[.!?]\s+)of\s+course\b"),
        ("absolutely", r"(?:^|\n|[.!?]\s+)absolutely[!.,]"),
        ("sure_opener", r"(?:^|\n|[.!?]\s+)sure[!.,]"),
        (
            "here_is_your",
            r"\bhere(?:'s|\s+is)\s+(?:your|the)\s+(?:rewritten|revised|updated|summary|advisory|plain)\b",
        ),
        ("heres_the_thing", r"\bhere(?:'s|\s+is)\s+the\s+thing\b"),
        ("sure_thing", r"\bsure\s+thing\b"),
    ]
)

FILLER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in [
        ("in_order_to", r"\bin\s+order\s+to\b"),
        ("due_to_the_fact", r"\bdue\s+to\s+the\s+fact\s+that\b"),
        ("important_to_note", r"\bit\s+is\s+important\s+to\s+note\s+that\b"),
        ("worth_noting", r"\bit(?:'s|\s+is)\s+worth\s+noting\s+that\b"),
    ]
)

_EMOJI_RE = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e0-\U0001f1ff]")
_CURLY_QUOTES_RE = re.compile("[\u2018\u2019\u201c\u201d\u201e\u201f\u00ab\u00bb]")
# Match unicode dashes, spaced hyphens, triple hyphens, and word--word (not CLI flags like --dry-run).
_DASH_RE = re.compile(r"[\u2012\u2013\u2014\u2015\u2212\u2e3a]|\s-\s|\s---?\s|\w--\w")
_WORD_RE = re.compile(r"[A-Za-z0-9_./:+%-]+")
_PROSE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "go",
        "he",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "on",
        "or",
        "so",
        "the",
        "to",
        "up",
        "us",
        "we",
    }
)


@dataclass(frozen=True)
class WritingCase:
    """Single prompt and factual/structural contract in the writing skill benchmark."""

    id: str
    split: str
    category: str
    prompt: str
    required_literals: tuple[str, ...] = ()
    ordered_fact_pairs: tuple[tuple[str, str], ...] = ()
    min_words: int = 15
    max_sentences: int | None = None


def load_writing_cases(path: Path = DEFAULT_CASES_PATH) -> list[WritingCase]:
    """Load and validate writing skill cases from JSONL."""
    cases: list[WritingCase] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        split = raw.get("split")
        if split not in {"train", "test"}:
            raise ValueError(f"{path.name}:{number}: split must be 'train' or 'test'")
        literals = tuple(str(item) for item in raw.get("required_literals", []))
        pairs = tuple((str(pair[0]), str(pair[1])) for pair in raw.get("ordered_fact_pairs", []))
        cases.append(
            WritingCase(
                id=str(raw["id"]),
                split=split,
                category=str(raw["category"]),
                prompt=str(raw["prompt"]),
                required_literals=literals,
                ordered_fact_pairs=pairs,
                min_words=int(raw.get("min_words", 15)),
                max_sentences=int(raw["max_sentences"]) if raw.get("max_sentences") else None,
            )
        )
    if not cases:
        raise ValueError(f"{path.name}: contains no cases")
    return cases


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def audit_writing_cases(cases: Sequence[WritingCase]) -> dict[str, Any]:
    """Audit split sizes, literal strength, exact duplicates, and train/test near-duplicates."""
    id_counts = Counter(case.id for case in cases)
    prompt_counts = Counter(case.prompt.strip().lower() for case in cases)
    duplicate_ids = sorted(cid for cid, count in id_counts.items() if count > 1)
    duplicate_prompts = sorted(prompt for prompt, count in prompt_counts.items() if count > 1)

    train = [case for case in cases if case.split == "train"]
    test = [case for case in cases if case.split == "test"]

    weak_literals = [
        (case.id, lit) for case in cases for lit in case.required_literals if len(lit.strip()) <= 2
    ]

    near_duplicates: list[dict[str, Any]] = []
    train_ngrams = [(case.id, _word_ngrams(case.prompt, 5)) for case in train]
    for t_case in test:
        t_grams = _word_ngrams(t_case.prompt, 5)
        if not t_grams:
            continue
        for tr_id, tr_grams in train_ngrams:
            if not tr_grams:
                continue
            overlap = len(t_grams & tr_grams) / min(len(t_grams), len(tr_grams))
            if overlap >= 0.35:
                near_duplicates.append(
                    {
                        "train_id": tr_id,
                        "test_id": t_case.id,
                        "five_gram_overlap": round(overlap, 3),
                    }
                )

    passed = (
        not duplicate_ids
        and not duplicate_prompts
        and not weak_literals
        and not near_duplicates
        and bool(train)
        and bool(test)
    )
    return {
        "total_count": len(cases),
        "train_count": len(train),
        "test_count": len(test),
        "categories": dict(Counter(case.category for case in cases)),
        "duplicate_ids": duplicate_ids,
        "duplicate_prompts": duplicate_prompts,
        "weak_literals": weak_literals,
        "near_duplicates": near_duplicates,
        "passed": passed,
    }


def _literal_regex(literal: str) -> re.Pattern[str]:
    escaped = re.escape(literal)
    prefix = r"(?<!\w)" if literal[0].isalnum() else ""
    suffix = r"(?!\w)" if literal[-1].isalnum() else ""
    return re.compile(prefix + escaped + suffix)


def _split_sentences(text: str) -> list[str]:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]


def grade_writing_output(text: str, case: WritingCase | None = None) -> dict[str, Any]:
    """Run hardened mechanical veto checks (not a standalone RL reward; pair with Sol judging)."""
    failures: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return {"passed": False, "failures": ["empty_output"]}

    stripped = text.strip()
    if _DASH_RE.search(stripped):
        failures.append("em_or_en_dash")
    if _CURLY_QUOTES_RE.search(stripped):
        failures.append("curly_quotes")
    if _EMOJI_RE.search(stripped):
        failures.append("decorative_emoji")

    for label, pattern in BANNED_METAPHOR_PATTERNS:
        if pattern.search(stripped):
            failures.append(f"banned_metaphor_noun:{label}")
    for label, pattern in AI_VOCAB_PATTERNS:
        if pattern.search(stripped):
            failures.append(f"ai_vocabulary_tell:{label}")
    for label, pattern in CHATBOT_PATTERNS:
        if pattern.search(stripped):
            failures.append(f"chatbot_artifact:{label}")
    for label, pattern in FILLER_PATTERNS:
        if pattern.search(stripped):
            failures.append(f"filler_phrase:{label}")

    words = _WORD_RE.findall(stripped)
    sentences = _split_sentences(stripped)
    if not re.search(r"[.!?]$", stripped):
        failures.append("incomplete_sentence")

    if case is not None:
        if len(words) < case.min_words:
            failures.append(f"too_short:{len(words)}<{case.min_words}")
        if case.max_sentences is not None and len(sentences) > case.max_sentences:
            failures.append(f"too_many_sentences:{len(sentences)}>{case.max_sentences}")

        # Reject prompt-echoing outputs.
        out_grams = _word_ngrams(stripped, 4)
        prompt_grams = _word_ngrams(case.prompt, 4)
        if out_grams and prompt_grams:
            echo_ratio = len(out_grams & prompt_grams) / len(out_grams)
            if echo_ratio > 0.45:
                failures.append(f"prompt_echo:{echo_ratio:.2f}")

        # Require real prose substance beyond simply listing required literals.
        residual = stripped
        for literal in case.required_literals:
            pat = _literal_regex(literal)
            if not pat.search(stripped):
                failures.append(f"missing_literal:{literal}")
            residual = pat.sub(" ", residual)
        non_literal_content_words = [
            w for w in re.findall(r"[A-Za-z]{2,}", residual) if w.lower() not in _PROSE_STOPWORDS
        ]
        if len(non_literal_content_words) < 8:
            failures.append(f"literal_dump_insufficient_prose:{len(non_literal_content_words)}<8")

        # Enforce fact direction/order pairs (e.g. "840MB" must appear before "215MB").
        for first, second in case.ordered_fact_pairs:
            m1 = _literal_regex(first).search(stripped)
            m2 = _literal_regex(second).search(stripped)
            if m1 and m2 and m1.start() >= m2.start():
                failures.append(f"reversed_fact_order:{first}>{second}")

    return {"passed": not failures, "failures": failures}


def student_messages(prompt: str, *, include_skill: bool) -> list[dict[str, str]]:
    """Build chat messages with either the full writing skill or the neutral system prompt."""
    system = WRITING_SKILL_PROMPT if include_skill else NEUTRAL_SYSTEM_PROMPT
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


_CRITERIA = ("factual_faithfulness", "task_completion", "plain_prose_quality", "no_ai_slop")


def _review_verdict(record: dict[str, Any], case_id: str) -> str:
    if record["status"] != "completed":
        return "judge_error"
    judgment = record["result"].get("judgment", {})
    if judgment.get("case_id") != case_id:
        return "judge_error"
    verdict = judgment.get("verdict")
    if verdict in ("fail", "uncertain"):
        return verdict
    if verdict == "pass" and judgment.get("criteria") == dict.fromkeys(_CRITERIA, "pass"):
        return "pass"
    return "uncertain"


def prepare_writing_sft(
    cases: Sequence[WritingCase],
    output_dir: Path,
    config: dict[str, Any],
    generate: Callable[[list[dict[str, str]]], dict[str, Any]],
    *,
    draws_per_prompt: int = 3,
    judge: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    judge_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rejection-sample skill-prompted replies through mechanical veto plus optional Sol review."""
    if draws_per_prompt < 1:
        raise ValueError("draws_per_prompt must be at least 1")
    train_cases = [case for case in cases if case.split == "train"]
    if not train_cases:
        raise ValueError("No train cases provided")

    run_manifest(
        output_dir,
        {
            "stage": "writing_skill_prepare_sft",
            "config": config,
            "draws_per_prompt": draws_per_prompt,
            "semantic_judge_enabled": judge is not None,
            "train_case_ids": [case.id for case in train_cases],
            "provenance": code_provenance(Path(__file__)),
        },
    )

    accepted_rows: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, str]] = set()
    failure_counts: Counter[str] = Counter()

    for case in train_cases:
        messages = student_messages(case.prompt, include_skill=True)
        for draw in range(draws_per_prompt):
            request = {
                "case_id": case.id,
                "draw": draw,
                "config": config,
                "messages": messages,
            }
            record = saved_call(
                output_dir / "calls" / f"{case.id}-draw{draw}.json",
                request,
                lambda msgs=messages: generate(msgs),
            )
            if record["status"] != "completed":
                failure_counts["generation_error"] += 1
                rejected_records.append(
                    {"case_id": case.id, "draw": draw, "failures": ["generation_error"]}
                )
                continue
            text = str(record["result"].get("text", "")).strip()
            grade = grade_writing_output(text, case)
            if not grade["passed"]:
                for reason in grade["failures"]:
                    failure_counts[reason.split(":", 1)[0]] += 1
                rejected_records.append(
                    {"case_id": case.id, "draw": draw, "failures": grade["failures"]}
                )
                continue
            if judge is not None:
                packet = {
                    "case_id": case.id,
                    "prompt": case.prompt,
                    "required_literals": list(case.required_literals),
                    "ordered_fact_pairs": [list(p) for p in case.ordered_fact_pairs],
                    "candidate": text,
                }
                j_record = saved_call(
                    output_dir / "judge-calls" / f"{case.id}-draw{draw}.json",
                    {"packet": packet, "config": judge_config or {"model": "custom"}},
                    lambda pkt=packet: judge(pkt),
                )
                verdict = _review_verdict(j_record, case.id)
                if verdict != "pass":
                    failure_counts[f"semantic_{verdict}"] += 1
                    rejected_records.append(
                        {"case_id": case.id, "draw": draw, "failures": [f"semantic_{verdict}"]}
                    )
                    continue
            key = (case.id, text)
            if key in seen_targets:
                continue
            seen_targets.add(key)
            accepted_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": NEUTRAL_SYSTEM_PROMPT},
                        {"role": "user", "content": case.prompt},
                        {"role": "assistant", "content": text},
                    ]
                }
            )

    if not accepted_rows:
        raise RuntimeError("No candidate passed review; check prompts or model config")

    export_receipt = export_chat_jsonl(
        accepted_rows,
        output_dir / "sft_train.jsonl",
        metadata={
            "skill": "writing",
            "judge_model": (judge_config or {}).get("model"),
            "train_prompts": len(train_cases),
            "draws_per_prompt": draws_per_prompt,
            "semantic_judge_enabled": judge is not None,
        },
    )
    summary = {
        "train_prompts": len(train_cases),
        "draws_per_prompt": draws_per_prompt,
        "semantic_judge_enabled": judge is not None,
        "accepted_examples": len(accepted_rows),
        "rejected_examples": len(rejected_records),
        "failure_counts": dict(failure_counts),
        "sft_export": export_receipt,
    }
    write_json(output_dir / "prepare_summary.json", summary)
    write_json(output_dir / "rejected.json", rejected_records)
    return summary


def writing_sol_judge_backend(
    config: dict[str, Any],
    *,
    client: Any | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a blind GPT-6.2 Sol semantic judge for writing skill validation."""
    active_client = client
    if active_client is None:
        from arka.config.models import LLMConfig
        from arka.llm.openai_client import build_openai_client

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is required for Sol semantic validation")
        active_client = build_openai_client(
            LLMConfig(
                provider="openai",
                model=config["model"],
                api_key=key,
                base_url="https://openrouter.ai/api/v1",
                timeout_seconds=180,
                max_retries=1,
            )
        )

    criteria_props = {
        name: {"type": "string", "enum": ["pass", "fail", "uncertain"]} for name in _CRITERIA
    }
    schema = {
        "type": "object",
        "properties": {
            "case_id": {"type": "string"},
            "verdict": {"type": "string", "enum": ["pass", "fail", "uncertain"]},
            "critique": {"type": "string"},
            "criteria": {
                "type": "object",
                "properties": criteria_props,
                "required": list(criteria_props),
                "additionalProperties": False,
            },
        },
        "required": ["case_id", "verdict", "critique", "criteria"],
        "additionalProperties": False,
    }

    def judge(packet: dict[str, Any]) -> dict[str, Any]:
        response = active_client.responses.create(
            model=config["model"],
            input=[
                {"role": "system", "content": config["rubric"]},
                {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
            ],
            reasoning={"effort": config.get("reasoning_effort", "high")},
            max_output_tokens=int(config.get("max_output_tokens", 4096)),
            store=False,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "writing_skill_verdict",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        judgment = json.loads(response.output_text)
        if judgment.get("case_id") != packet["case_id"]:
            raise ValueError("Judge returned mismatched case_id")
        return {"model": response.model, "judgment": judgment}

    return judge


def evaluate_writing_skill(
    cases: Sequence[WritingCase],
    output_dir: Path,
    *,
    arms: dict[str, tuple[dict[str, Any], Callable[[list[dict[str, str]]], dict[str, Any]], bool]],
    judge: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    judge_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate arms with mechanical veto plus optional blind semantic judge."""
    test_cases = [case for case in cases if case.split == "test"]
    if not test_cases:
        raise ValueError("No test cases provided")

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_name, (arm_config, backend, include_skill) in arms.items():
        arm_dir = output_dir / arm_name
        run_manifest(
            arm_dir,
            {
                "stage": "writing_skill_eval",
                "arm": arm_name,
                "include_skill": include_skill,
                "config": arm_config,
                "test_case_ids": [case.id for case in test_cases],
                "provenance": code_provenance(Path(__file__)),
            },
        )
        mech_passed = 0
        strict_passed = 0
        sem_reviewed = 0
        prompt_tokens: list[int] = []
        rule_failures: Counter[str] = Counter()
        rows: list[dict[str, Any]] = []

        for case in test_cases:
            messages = student_messages(case.prompt, include_skill=include_skill)
            record = saved_call(
                arm_dir / "calls" / f"{case.id}.json",
                {"case_id": case.id, "config": arm_config, "messages": messages},
                lambda msgs=messages, gen=backend: gen(msgs),
            )
            if record["status"] != "completed":
                grade = {"passed": False, "failures": ["generation_error"]}
                text = ""
                usage = None
            else:
                text = str(record["result"].get("text", "")).strip()
                grade = grade_writing_output(text, case)
                usage = record["result"].get("usage")

            if grade["passed"]:
                mech_passed += 1
            else:
                for reason in grade["failures"]:
                    rule_failures[reason.split(":", 1)[0]] += 1

            semantic_verdict: str | None = None
            if judge is not None and text:
                packet = {
                    "case_id": case.id,
                    "prompt": case.prompt,
                    "required_literals": list(case.required_literals),
                    "ordered_fact_pairs": [list(p) for p in case.ordered_fact_pairs],
                    "candidate": text,
                }
                j_record = saved_call(
                    arm_dir / "judge-calls" / f"{case.id}.json",
                    {"packet": packet, "config": judge_config or {"model": "custom"}},
                    lambda pkt=packet: judge(pkt),
                )
                if j_record["status"] == "completed":
                    semantic_verdict = _review_verdict(j_record, case.id)
                    if semantic_verdict in {"pass", "fail", "uncertain"}:
                        sem_reviewed += 1

            strict_ok = grade["passed"] and semantic_verdict == "pass" if judge else None
            if strict_ok:
                strict_passed += 1

            if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
                prompt_tokens.append(usage["prompt_tokens"])
            rows.append(
                {
                    "case_id": case.id,
                    "category": case.category,
                    "mechanical_passed": grade["passed"],
                    "semantic_verdict": semantic_verdict,
                    "strict_passed": strict_ok,
                    "failures": grade["failures"],
                    "text": text,
                }
            )
        write_json(arm_dir / "results.json", rows)
        avg_prompt_tokens = (
            round(sum(prompt_tokens) / len(prompt_tokens), 1) if prompt_tokens else None
        )
        arm_summaries[arm_name] = {
            "include_skill": include_skill,
            "mechanical_passed": mech_passed,
            "strict_passed": strict_passed if judge else None,
            "semantic_reviewed": sem_reviewed,
            "scheduled": len(test_cases),
            "mechanical_pass_rate_pct": round(100.0 * mech_passed / len(test_cases), 1),
            "pass_rate_pct": round(100.0 * strict_passed / len(test_cases), 1) if judge else None,
            "avg_prompt_tokens": avg_prompt_tokens,
            "failure_counts": dict(rule_failures),
        }

    saved_tokens: float | None = None
    if "base_with_skill" in arm_summaries and "tuned" in arm_summaries:
        skilled_tok = arm_summaries["base_with_skill"]["avg_prompt_tokens"]
        tuned_tok = arm_summaries["tuned"]["avg_prompt_tokens"]
        if skilled_tok is not None and tuned_tok is not None:
            saved_tokens = round(skilled_tok - tuned_tok, 1)

    report = {
        "test_count": len(test_cases),
        "semantic_judge_enabled": judge is not None,
        "arms": arm_summaries,
        "prompt_tokens_saved_per_call": saved_tokens,
        "note": (
            "Diagnostic development-validation results require mechanical and blind semantic passes."
            if judge is not None
            else "Mechanical checks only. Omit --mechanical-only for semantic validation."
        ),
    }
    write_json(output_dir / "report.json", report)
    lines = [
        "# Writing skill-to-weights evaluation",
        report["note"],
        "",
        "| Arm | Skill in prompt | Mechanical passes | Strict passes | Pass rate | Avg prompt tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, summary in arm_summaries.items():
        tok = summary["avg_prompt_tokens"] if summary["avg_prompt_tokens"] is not None else "n/a"
        strict = f"{summary['strict_passed']}/{summary['scheduled']}" if judge else "n/a"
        rate = f"{summary['pass_rate_pct']:.1f}%" if judge else "n/a"
        lines.append(
            f"| {arm_name} | {'yes' if summary['include_skill'] else 'no'} | "
            f"{summary['mechanical_passed']}/{summary['scheduled']} | "
            f"{strict} | {rate} | {tok} |"
        )
    if saved_tokens is not None:
        lines.extend(["", f"Average prompt tokens saved per call: **{saved_tokens}**."])
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    aud = subparsers.add_parser("audit", help="Audit the writing skill prompt dataset offline.")
    aud.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)

    prep = subparsers.add_parser(
        "prepare-sft", help="Rejection-sample skill-prompted replies into neutral-prompt SFT JSONL."
    )
    prep.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    prep.add_argument("--preset", default="inkling-2-small")
    prep.add_argument("--model", default=None)
    prep.add_argument("--draws", type=int, default=3)
    prep.add_argument("--temperature", type=float, default=0.7)
    prep.add_argument(
        "--mechanical-only",
        action="store_true",
        help="Skip Sol semantic verification (diagnostic only; not for release training).",
    )
    prep.add_argument(
        "--output-dir", type=Path, default=PROJECT / "artifacts/fireworks/writing-skill-data"
    )

    tr = subparsers.add_parser(
        "train", help="Run or dry-run Fireworks serverless LoRA SFT for the writing skill."
    )
    tr.add_argument("--preset", default="inkling-2-small")
    tr.add_argument(
        "--sft-jsonl",
        type=Path,
        default=PROJECT / "artifacts/fireworks/writing-skill-data/sft_train.jsonl",
    )
    tr.add_argument(
        "--output-dir", type=Path, default=PROJECT / "artifacts/fireworks/writing-skill-sft"
    )
    tr.add_argument("--output-model-id", default="writing-skill-inkling-2-small-sft")
    tr.add_argument("--training-tier", choices=["free", "paid"], default="free")
    tr.add_argument("--lora-rank", type=int, default=16)
    tr.add_argument("--lora-alpha", type=int, default=32)
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--batch-size", type=int, default=4)
    tr.add_argument("--learning-rate", type=float, default=1e-4)
    tr.add_argument("--dry-run", action="store_true")

    ev = subparsers.add_parser("eval", help="Evaluate base, base+skill, and tuned adapter.")
    ev.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    ev.add_argument("--preset", default="inkling-2-small")
    ev.add_argument("--base-model", default=None)
    ev.add_argument("--tuned-model", required=True)
    ev.add_argument(
        "--mechanical-only",
        action="store_true",
        help="Skip blind Sol semantic judge (diagnostic veto only; never report as quality eval).",
    )
    ev.add_argument(
        "--output-dir", type=Path, default=PROJECT / "artifacts/fireworks/writing-skill-eval"
    )

    args = parser.parse_args(argv)
    if args.command == "audit":
        report = audit_writing_cases(load_writing_cases(args.cases))
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    elif args.command == "prepare-sft":
        preset = resolve_model_preset(
            args.preset, config_path=PROJECT / "configs/fireworks-models.json"
        )
        model = args.model or preset["base_model"]
        cfg = {"model": model, "temperature": args.temperature, "max_output_tokens": 1024}
        backend = fireworks_chat_backend(cfg)
        judge_fn = None
        judge_cfg = None
        if not args.mechanical_only:
            settings = tomllib.loads(
                (PROJECT / "configs/rewriter.toml").read_text(encoding="utf-8")
            )
            judge_cfg = settings["judge"] | {"rubric": WRITING_JUDGE_RUBRIC}
            judge_fn = writing_sol_judge_backend(judge_cfg)
        summary = prepare_writing_sft(
            load_writing_cases(args.cases),
            args.output_dir,
            cfg,
            backend,
            draws_per_prompt=args.draws,
            judge=judge_fn,
            judge_config=judge_cfg,
        )
        print(json.dumps(summary, indent=2))
    elif args.command == "train":
        manifest = args.sft_jsonl.with_suffix(".manifest.json")
        receipt = json.loads(manifest.read_text()) if manifest.is_file() else {}
        metadata = receipt.get("metadata", {})
        if (
            metadata.get("skill") != "writing"
            or metadata.get("semantic_judge_enabled") is not True
            or metadata.get("judge_model") != "openai/gpt-6.2-sol"
            or receipt.get("jsonl_sha256")
            != hashlib.sha256(args.sft_jsonl.read_bytes()).hexdigest()
        ):
            raise ValueError("Training requires a matching writing export with Sol semantic review")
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
            max_seq_length=preset["max_seq_length"],
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            enable_thinking=preset.get("enable_thinking", False),
        )
        result = run_fireworks_sft(cfg, args.sft_jsonl, args.output_dir, dry_run=args.dry_run)
        print(json.dumps(result, indent=2))
    else:
        preset = resolve_model_preset(
            args.preset, config_path=PROJECT / "configs/fireworks-models.json"
        )
        base_model = args.base_model or preset["base_model"]
        base_cfg = {"model": base_model, "temperature": 0.0, "max_output_tokens": 1024}
        tuned_cfg = {"model": args.tuned_model, "temperature": 0.0, "max_output_tokens": 1024}
        judge_fn = None
        judge_cfg = None
        if not args.mechanical_only:
            settings = tomllib.loads(
                (PROJECT / "configs/rewriter.toml").read_text(encoding="utf-8")
            )
            judge_cfg = settings["judge"] | {"rubric": WRITING_JUDGE_RUBRIC}
            judge_fn = writing_sol_judge_backend(judge_cfg)
        report = evaluate_writing_skill(
            load_writing_cases(args.cases),
            args.output_dir,
            arms={
                "base": (base_cfg, fireworks_chat_backend(base_cfg), False),
                "base_with_skill": (base_cfg, fireworks_chat_backend(base_cfg), True),
                "tuned": (tuned_cfg, fireworks_chat_backend(tuned_cfg), False),
            },
            judge=judge_fn,
            judge_config=judge_cfg,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
