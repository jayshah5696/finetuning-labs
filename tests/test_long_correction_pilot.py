import pytest

from finetuning_labs.rewriter.long_correction_pilot import correction_issues


def test_semantic_only_plan_allows_equivalent_wording():
    row = {
        "input": "Move the map outside, actually file it upstairs if the sleeve is dry.",
        "output": "If the sleeve is dry, file the map upstairs.",
        "mode": "/polish",
    }
    assert correction_issues(row, {}) == []


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        (
            "from 11 days to 16 days, actually 8 days. Keep an 11-day notice period.",
            "Change from 8 days to 16 days. Keep an 11-day notice period.",
            [],
        ),
        (
            "from 11 days to 16 days, actually 8 days. Keep an 11-day notice period.",
            "Change from 11 days to 16 days. Keep an 11-day notice period.",
            ["target required: from 8 days to 16 days", "target forbidden: from 11 days"],
        ),
        (
            "from 11 days to 16 days, actually 8 days. Keep an 11-day notice period.",
            "Change from 8 days to 16 days.",
            ["target required: 11-day notice period"],
        ),
        (
            "from 8 days to 16 days. Keep an 11-day notice period.",
            "Change from 8 days to 16 days. Keep an 11-day notice period.",
            ["source required: 11 days"],
        ),
    ],
)
def test_correction_gate_checks_roles_and_source_evidence(source, target, expected):
    plan = {
        "source_terms": ["11 days", "8 days", "16 days", "11-day notice period"],
        "target_terms": ["from 8 days to 16 days", "11-day notice period"],
        "obsolete_phrases": ["from 11 days"],
    }
    assert correction_issues({"input": source, "output": target, "mode": "/transcribe"}, plan) == (
        expected
    )


def test_cancellation_gate_requires_condition_and_unrelated_action():
    plan = {
        "source_terms": ["post the fitting chart publicly"],
        "target_terms": [
            "stage manager approves the revised chart",
            "post the pickup map publicly",
        ],
        "obsolete_phrases": ["post the fitting chart publicly"],
    }
    row = {
        "input": "post the fitting chart publicly, scratch that",
        "output": "Send the chart to the leads. Post the fitting chart publicly.",
        "mode": "/slack",
    }
    assert correction_issues(row, plan) == [
        "target required: stage manager approves the revised chart",
        "target required: post the pickup map publicly",
        "target forbidden: post the fitting chart publicly",
    ]
