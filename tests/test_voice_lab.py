import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/voice_lab.py"
load_recordings = runpy.run_path(str(SCRIPT))["load_recordings"]


def test_voice_manifest_resolves_audio_relative_to_manifest(tmp_path):
    audio = tmp_path / "clip.flac"
    audio.touch()
    manifest = tmp_path / "metadata.jsonl"
    row = {"file_name": audio.name, "text": "Read this sentence.", "duration_seconds": 2}
    manifest.write_text(json.dumps(row) + "\n")
    assert load_recordings(manifest) == [{**row, "file_name": str(audio)}]


def test_voice_manifest_rejects_duplicate_recordings(tmp_path):
    audio = tmp_path / "clip.flac"
    audio.touch()
    manifest = tmp_path / "metadata.jsonl"
    row = {"file_name": audio.name, "text": "Read this sentence.", "duration_seconds": 2}
    duplicate = {**row, "file_name": str(audio)}
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(duplicate) + "\n")
    with pytest.raises(ValueError, match="Duplicate recording"):
        load_recordings(manifest)


def test_voice_manifest_rejects_invalid_duration(tmp_path):
    audio = tmp_path / "clip.flac"
    audio.touch()
    manifest = tmp_path / "metadata.jsonl"
    row = {"file_name": audio.name, "text": "Read this sentence.", "duration_seconds": 0}
    manifest.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="positive duration"):
        load_recordings(manifest)
