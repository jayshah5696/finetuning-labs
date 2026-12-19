import runpy
from pathlib import Path

script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/voice_reading_script.py"))


def normalize(text):
    return " ".join(text.lower().replace(",", "").replace(".", "").split())


def test_held_out_lines_never_appear_in_training_blocks():
    training = {normalize(s) for _, block in script["BLOCKS"] for s in block}
    for name, text in script["HELD_OUT"]:
        assert normalize(text) not in training, name


def test_session_writes_exact_held_out_transcripts(tmp_path):
    path = script["write_session"](tmp_path)
    for name, text in script["HELD_OUT"]:
        assert (tmp_path / "held-out" / f"{name}.txt").read_text().strip() == text
        assert text in path.read_text()
    assert (tmp_path / "enrollment").is_dir() and (tmp_path / "training").is_dir()
