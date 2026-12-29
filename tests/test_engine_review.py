import json

import pytest


def test_review_candidates_are_complete_and_reject_stale_prompts(tmp_path):
    from finetuning_labs.skills.writing import DEFAULT_CASES_PATH
    from finetuning_labs.text_review import writing_rows

    rows = writing_rows()
    assert all(row["output"].strip() and row["author"] for row in rows)
    drafts = DEFAULT_CASES_PATH.with_name("review-drafts.jsonl").read_text().splitlines()
    first = json.loads(drafts[0])
    path = tmp_path / "drafts.jsonl"
    path.write_text("\n".join([json.dumps(first | {"request_sha256": "old"}), *drafts[1:]]))
    with pytest.raises(ValueError, match="Stale"):
        writing_rows(path)


from finetuning_labs.engine_health.review import Feedback


def test_text_review_works_before_engine_data_is_prepared(tmp_path):
    from finetuning_labs.engine_health.review import review_rows

    assert review_rows(tmp_path) == []
    db = Feedback(tmp_path / "local" / "notes.jsonl", [{"id": "x", "hash": "v"}])
    db.save({"id": "x", "hash": "v", "note": "", "verdict": "accept"})
    assert db.path.exists()


def test_plain_feedback_preserves_draft_and_computes_grade(tmp_path):
    from finetuning_labs.text_review import writing_rows

    rows = writing_rows()
    first = rows[0]
    db = Feedback(tmp_path / "notes.jsonl", rows)
    entry = {
        "id": first["id"],
        "hash": first["hash"],
        "verdict": "flag",
        "note": "Lost latency",
        "draft": "Missing facts",
        "score": 1,
    }
    result = db.save(entry)
    assert result["grade"]["passed"] is False
    assert result["grade"]["failures"]
    assert Feedback(db.path, rows).latest[first["id"]]["draft"] == "Missing facts"
    assert db.save(entry | {"draft": ""})["grade"] is None


def test_rewriter_rejects_stale_output():
    from finetuning_labs.text_review import rewriter_case

    with pytest.raises(ValueError, match="Stale"):
        rewriter_case({"output": "edited"}, {}, {"row_sha256": "old"}, [])


def test_feedback_is_bound_to_exact_case_and_preserves_revisions(tmp_path):
    path = tmp_path / "notes.jsonl"
    rows = [
        {"id": "x", "hash": "one", "matches": ["y"]},
        {"id": "y", "hash": "two", "matches": ["x"]},
    ]
    db = Feedback(path, rows)
    entry = {"id": "x", "hash": "one", "comparison": "y", "verdict": "flag", "note": "Check T50"}
    for change in ({"hash": "old"}, {"comparison": "x"}, {"verdict": "pass"}, {"note": " "}):
        with pytest.raises(ValueError):
            db.save(entry | change)
    assert not path.exists()
    db.save(entry)
    db.save(entry | {"verdict": "accept", "note": "Checked"})
    assert len(path.read_text().splitlines()) == 2
    assert json.loads(path.read_text().splitlines()[0])["comparison_hash"] == "two"
    assert Feedback(path, rows).latest["x"]["note"] == "Checked"
    assert not Feedback(path, [rows[0] | {"hash": "new"}, rows[1]]).latest
