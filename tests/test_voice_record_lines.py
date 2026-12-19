import runpy
import sys
from pathlib import Path

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
recorder = runpy.run_path(str(SCRIPTS / "voice_record_lines.py"))


def test_lines_are_numbered_once_in_script_order():
    lines = recorder["training_lines"]()
    assert [n for n, _, _ in lines] == list(range(1, len(lines) + 1))
    assert len({text for _, _, text in lines}) == len(lines)


def test_resume_skips_only_complete_pairs(tmp_path):
    first, second, third = recorder["training_lines"]()[:3]
    take = tmp_path / "take.wav"
    take.write_bytes(b"RIFF")
    recorder["save"](tmp_path, first[0], first[2], take)
    (tmp_path / f"{second[0]:03d}.wav").write_bytes(b"RIFF")  # transcript missing: redo it
    todo = recorder["pending"](tmp_path)
    assert todo[0] == second and todo[1] == third
    assert (tmp_path / "001.txt").read_text().strip() == first[2]
