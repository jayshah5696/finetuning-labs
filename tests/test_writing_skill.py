"""Focused unit, anti-gaming, near-duplicate, and Sol judge tests for Writing Skill-to-Weights."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from finetuning_labs.skills.writing import (
    NEUTRAL_SYSTEM_PROMPT,
    WRITING_SKILL_PROMPT,
    WritingCase,
    audit_writing_cases,
    evaluate_writing_skill,
    grade_writing_output,
    load_writing_cases,
    main,
    prepare_writing_sft,
)


def test_writing_grader_accepts_clean_prose_and_cli_flags():
    case = WritingCase(
        id="t1",
        split="test",
        category="release_notes",
        prompt="Summarize the CLI update.",
        required_literals=("v2.4.0", "--dry-run", "14ms"),
        ordered_fact_pairs=(("v2.4.0", "14ms"),),
        max_sentences=3,
    )
    text = (
        "Release v2.4.0 adds the --dry-run option to check configs offline before sending requests. "
        "Median validation time dropped to 14ms after removing duplicate file reads."
    )
    result = grade_writing_output(text, case)
    assert result["passed"] is True
    assert result["failures"] == []


@pytest.mark.parametrize(
    ("bad_text", "expected_rule"),
    [
        ("", "empty_output"),
        ("We shipped the fix \u2014 latency dropped immediately after deploy.", "em_or_en_dash"),
        ("Read sections 1\u20134 before merging the migration branch.", "em_or_en_dash"),
        ("Here is the summary \u2015 latency dropped by half.", "em_or_en_dash"),
        ("Latency fell--memory usage stayed flat across all nodes.", "em_or_en_dash"),
        ("Use \u201cstrict\u201d mode for checks in production.", "curly_quotes"),
        ("Great launch \U0001f680 latency fell across every region.", "decorative_emoji"),
        ("This creates a flywheel for the data substrate.", "banned_metaphor_noun"),
        ("The patch delves into retries and underscores seamless synergy.", "ai_vocabulary_tell"),
        ("We leveraged a robust architecture across the landscape.", "ai_vocabulary_tell"),
        ("This game-changer brings vibrancy and seamlessness to the realm.", "ai_vocabulary_tell"),
        ("Certainly, here is the thing. Hope it helps.", "chatbot_artifact"),
        ("Absolutely! Feel free to reach out. Hopefully this helps.", "chatbot_artifact"),
        ("Here's the rewritten advisory: upgrade to 2.8.3 now.", "chatbot_artifact"),
        ("We shipped the patch - latency fell across every node.", "em_or_en_dash"),
        ("Use \u201estrict\u201d mode for checks in production.", "curly_quotes"),
        ("Of course, the build passes now.", "chatbot_artifact"),
        (
            "It is important to note that we changed the flag in order to fix retries.",
            "filler_phrase",
        ),
    ],
)
def test_writing_grader_catches_inflected_slop_and_all_dash_forms(bad_text, expected_rule):
    result = grade_writing_output(bad_text)
    assert result["passed"] is False
    assert any(failure.startswith(expected_rule) for failure in result["failures"])


def test_writing_grader_blocks_literal_dump_prompt_echo_and_reversed_facts():
    case = WritingCase(
        id="lit1",
        split="test",
        category="compression",
        prompt="Explain that switching archive.py to zstd shrank artifacts from 840MB to 215MB.",
        required_literals=("archive.py", "zstd", "840MB", "215MB"),
        ordered_fact_pairs=(("840MB", "215MB"),),
        min_words=15,
    )
    # Exploit 1: bare literal dump -> fails!
    dump = "archive.py zstd 840MB 215MB."
    assert grade_writing_output(dump, case)["passed"] is False

    # Exploit 1b: literals padded with stopwords only -> fails!
    stopword_pad = "archive.py zstd 840MB 215MB and the of to in it is on at by we so go up."
    assert grade_writing_output(stopword_pad, case)["passed"] is False

    # Exploit 2: echoing prompt back -> fails!
    echo = "Explain that switching archive.py to zstd shrank artifacts from 840MB to 215MB today."
    assert grade_writing_output(echo, case)["passed"] is False

    # Exploit 3: reversing facts -> fails!
    reversed_facts = (
        "Updating archive.py with zstd increased build artifacts from 215MB up to 840MB "
        "during every nightly pipeline run."
    )
    res_rev = grade_writing_output(reversed_facts, case)
    assert res_rev["passed"] is False
    assert "reversed_fact_order:840MB>215MB" in res_rev["failures"]


def test_neutral_system_prompt_does_not_leak_skill_rules():
    assert WRITING_SKILL_PROMPT not in NEUTRAL_SYSTEM_PROMPT
    for leaked in ("unslop", "em dash", "flywheel", "substrate", "hope this helps"):
        assert leaked not in NEUTRAL_SYSTEM_PROMPT.lower()


def test_committed_writing_benchmark_has_120_cases_and_zero_near_duplicates():
    project_root = Path(__file__).resolve().parents[1]
    cases = load_writing_cases(project_root / "data/skills/writing/cases.jsonl")
    report = audit_writing_cases(cases)
    assert report["train_count"] == 60
    assert report["test_count"] == 60
    assert report["total_count"] == 120
    assert report["duplicate_ids"] == []
    assert report["duplicate_prompts"] == []
    assert report["weak_literals"] == []
    assert report["near_duplicates"] == []
    assert report["passed"] is True


def test_audit_catches_mirrored_train_test_templates():
    mirrored = [
        WritingCase(
            id="tr-1",
            split="train",
            category="rewrite",
            prompt="Rewrite this draft in plain prose while keeping all facts: latency fell to 68ms.",
            required_literals=("68ms",),
        ),
        WritingCase(
            id="te-1",
            split="test",
            category="rewrite",
            prompt="Rewrite this draft in plain prose while keeping all facts: size fell to 215MB.",
            required_literals=("215MB",),
        ),
    ]
    report = audit_writing_cases(mirrored)
    assert report["passed"] is False
    assert len(report["near_duplicates"]) == 1


def test_prepare_writing_sft_filters_bad_samples_and_strips_skill_prompt(tmp_path):
    cases = [
        WritingCase(
            id="tr-1",
            split="train",
            category="status",
            prompt="Write a concise rollout summary covering release v2.4.1 and latency 18ms.",
            required_literals=("v2.4.1", "18ms"),
            min_words=12,
        ),
        WritingCase(
            id="te-1",
            split="test",
            category="status",
            prompt="Held-out prompt mentioning v3.0.0 and 12ms.",
            required_literals=("v3.0.0", "12ms"),
        ),
    ]
    responses = iter(
        [
            "Certainly, release v2.4.1 underscores a seamless 18ms win.",
            "Engineering deployed release v2.4.1 to staging this morning. Median request latency fell to 18ms with zero failed health checks.",
        ]
    )

    def fake_generate(messages):
        assert messages[0]["content"] == WRITING_SKILL_PROMPT
        return {
            "text": next(responses),
            "finish_reason": "stop",
            "model": "accounts/fireworks/models/inkling-2-small",
            "usage": {"prompt_tokens": 220, "completion_tokens": 22, "total_tokens": 242},
        }

    summary = prepare_writing_sft(
        cases,
        tmp_path,
        {"model": "accounts/fireworks/models/inkling-2-small", "draws_per_prompt": 2},
        fake_generate,
        draws_per_prompt=2,
    )
    assert summary["accepted_examples"] == 1
    assert summary["rejected_examples"] == 1
    rows = [json.loads(line) for line in (tmp_path / "sft_train.jsonl").read_text().splitlines()]
    assert rows[0]["messages"][0] == {"role": "system", "content": NEUTRAL_SYSTEM_PROMPT}
    with pytest.raises(ValueError, match="semantic review"):
        main(
            [
                "train",
                "--sft-jsonl",
                str(tmp_path / "sft_train.jsonl"),
                "--dry-run",
                "--output-dir",
                str(tmp_path / "training"),
            ]
        )


def test_evaluate_writing_skill_requires_both_mechanical_and_blind_sol_pass(tmp_path):
    cases = [
        WritingCase(
            id="te-1",
            split="test",
            category="status",
            prompt="Describe patch #420 fixing parser timeouts at 30s.",
            required_literals=("#420", "30s"),
            min_words=12,
        ),
    ]

    def make_backend(arm_name):
        def _gen(messages):
            if arm_name == "base":
                text = "Certainly, patch #420 underscores a 30s improvement for our team."
                ptok = 40
            elif arm_name == "base_with_skill":
                text = "Patch #420 adds a hard 30s timeout to the parser worker. Stuck jobs now exit cleanly without blocking the queue."
                ptok = 240
            else:
                text = "Patch #420 enforces a 30s timeout on every parser worker. Stalled jobs now abort cleanly and free worker slots."
                ptok = 40
            return {
                "text": text,
                "finish_reason": "stop",
                "model": f"fake-{arm_name}",
                "usage": {
                    "prompt_tokens": ptok,
                    "completion_tokens": 20,
                    "total_tokens": ptok + 20,
                },
            }

        return _gen

    # Blind judge fails base_with_skill on a semantic nuance, passes tuned.
    def fake_judge(packet):
        verdict = "pass" if "abort cleanly" in packet["candidate"] else "fail"
        return {
            "model": "openai/gpt-6.2-sol",
            "judgment": {
                "case_id": packet["case_id"],
                "verdict": verdict,
                "critique": "Reviewed blindly.",
                "criteria": {
                    "factual_faithfulness": verdict,
                    "task_completion": verdict,
                    "plain_prose_quality": verdict,
                    "no_ai_slop": verdict,
                },
            },
        }

    report = evaluate_writing_skill(
        cases,
        tmp_path,
        arms={
            "base": ({"model": "base"}, make_backend("base"), False),
            "base_with_skill": ({"model": "base"}, make_backend("base_with_skill"), True),
            "tuned": ({"model": "tuned"}, make_backend("tuned"), False),
        },
        judge=fake_judge,
        judge_config={"model": "openai/gpt-6.2-sol"},
    )
    assert report["semantic_judge_enabled"] is True
    assert report["arms"]["base"]["strict_passed"] == 0
    assert report["arms"]["base_with_skill"]["mechanical_passed"] == 1
    assert report["arms"]["base_with_skill"]["strict_passed"] == 0
    assert report["arms"]["tuned"]["strict_passed"] == 1
    assert report["prompt_tokens_saved_per_call"] == 200.0
    diagnostic = evaluate_writing_skill(
        cases,
        tmp_path / "diagnostic",
        arms={"tuned": ({"model": "tuned"}, make_backend("tuned"), False)},
    )
    assert diagnostic["arms"]["tuned"]["pass_rate_pct"] is None
    assert diagnostic["arms"]["tuned"]["strict_passed"] is None

    def inconsistent_judge(packet):
        result = fake_judge(packet)
        result["judgment"]["criteria"]["factual_faithfulness"] = "uncertain"
        return result

    uncertain = evaluate_writing_skill(
        cases,
        tmp_path / "uncertain",
        arms={"tuned": ({"model": "tuned"}, make_backend("tuned"), False)},
        judge=inconsistent_judge,
    )
    assert uncertain["arms"]["tuned"]["strict_passed"] == 0
