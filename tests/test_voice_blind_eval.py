import json
import runpy
import wave
from pathlib import Path

import numpy as np
import pytest

lab = runpy.run_path(str(Path(__file__).parents[1] / "scripts/voice_blind_eval.py"))


def write_wav(path, signal, rate, width=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = 2 ** (8 * width - 1) - 1
    ints = np.round(np.clip(signal, -1, 1) * scale).astype("<i4")
    data = (
        ints.astype("<i2").tobytes()
        if width == 2
        else b"".join(int(v).to_bytes(width, "little", signed=True) for v in ints)
    )
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(data)


def speechlike(rate, seconds=2.0, level=0.1, cutoff=None, seed=0):
    """Noise bursts with pauses. Optional brick-wall low-pass at `cutoff` Hz."""
    rng = np.random.default_rng(seed)
    n = int(rate * seconds)
    x = rng.standard_normal(n)
    if cutoff:
        spec = np.fft.rfft(x)
        spec[np.fft.rfftfreq(n, 1 / rate) > cutoff] = 0
        x = np.fft.irfft(spec, n)
    gate = (np.arange(n) // (rate // 4)) % 2 == 0
    x = x * gate
    return x / np.sqrt(np.mean(x[gate] ** 2)) * level


def make_systems(tmp_path, items=("a", "b")):
    for system, level in (("zonos", 0.2), ("kokoro", 0.02)):
        for item in items:
            write_wav(tmp_path / system / f"{item}.wav", speechlike(24000, level=level), 24000)
    write_wav(tmp_path / "real" / "a.wav", speechlike(48000), 48000)
    return {"zonos": tmp_path / "zonos", "kokoro": tmp_path / "kokoro"}


def test_make_hides_system_names_and_covers_every_pair(tmp_path):
    systems = make_systems(tmp_path)
    lab["make_session"](systems, tmp_path / "real", tmp_path / "session", seed=1)

    listen = tmp_path / "session" / "listen"
    shared = [p.name for p in listen.rglob("*")]
    shared += [(listen / "index.html").read_text(), (listen / "session.json").read_text()]
    assert not any(name in text for text in shared for name in ("zonos", "kokoro"))

    session = json.loads((listen / "session.json").read_text())
    key = json.loads((tmp_path / "session" / "key" / "answer-key.json").read_text())
    assert [item["id"] for item in session["items"]] == ["a", "b"]
    for item in session["items"]:
        assert sorted(key[clip]["system"] for clip in item["clips"]) == ["kokoro", "zonos"]
    assert session["items"][0]["reference"] and session["items"][1]["reference"] is None


def test_page_embeds_sentence_text_exactly(tmp_path):
    systems = make_systems(tmp_path, items=("a",))
    text = 'Tom & Priya said "</script> <b>hi</b>"'
    (tmp_path / "real" / "a.txt").write_text(text)
    lab["make_session"](systems, tmp_path / "real", tmp_path / "session", seed=1)
    page = (tmp_path / "session" / "listen" / "index.html").read_text()
    embedded = page.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded)["items"][0]["text"] == text


def test_make_loudness_matches_playback_copies(tmp_path):
    systems = make_systems(tmp_path, items=("a",))
    lab["make_session"](systems, None, tmp_path / "session", seed=1)
    levels = [
        lab["speech_level_db"](*lab["read_wav"](p))
        for p in (tmp_path / "session" / "listen" / "clips").glob("*.wav")
    ]
    assert len(levels) == 2 and abs(levels[0] - levels[1]) < 0.5


def test_make_rejects_missing_items_and_reused_output(tmp_path):
    systems = make_systems(tmp_path)
    (tmp_path / "kokoro" / "b.wav").unlink()
    with pytest.raises(ValueError, match="kokoro is missing: b"):
        lab["make_session"](systems, None, tmp_path / "session", seed=1)

    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "x").write_text("x")
    write_wav(tmp_path / "kokoro" / "b.wav", speechlike(24000), 24000)
    with pytest.raises(FileExistsError):
        lab["make_session"](systems, None, tmp_path / "used", seed=1)


def test_score_unblinds_means_and_wins(tmp_path):
    systems = make_systems(tmp_path)
    lab["make_session"](systems, None, tmp_path / "session", seed=1)
    key = json.loads((tmp_path / "session" / "key" / "answer-key.json").read_text())
    by_system = {
        s: sorted(c for c, v in key.items() if v["system"] == s) for s in ("zonos", "kokoro")
    }
    ratings = [
        {"clip": c, "similarity": 5, "naturalness": 4, "artifacts": False}
        for c in by_system["zonos"]
    ] + [
        {"clip": c, "similarity": 2, "naturalness": 3, "artifacts": True}
        for c in by_system["kokoro"]
    ]
    path = tmp_path / "ratings.json"
    path.write_text(json.dumps({"rater": "jay", "ratings": ratings}))

    result = lab["score_session"](tmp_path / "session", [path])
    assert result["systems"]["zonos"]["similarity"] == 5
    assert result["systems"]["kokoro"]["artifact_rate"] == 1
    assert result["systems"]["zonos"]["similarity_wins"] == 2
    assert result["systems"]["kokoro"]["similarity_wins"] == 0


@pytest.mark.parametrize(
    "rating, message",
    [
        ({"clip": "nope", "similarity": 3, "naturalness": 3}, "Unknown clip"),
        ({"similarity": 9, "naturalness": 3}, "similarity must be 1 to 5"),
    ],
)
def test_score_rejects_bad_ratings(tmp_path, rating, message):
    systems = make_systems(tmp_path, items=("a",))
    lab["make_session"](systems, None, tmp_path / "session", seed=1)
    clip = next(iter(json.loads((tmp_path / "session/key/answer-key.json").read_text())))
    path = tmp_path / "ratings.json"
    path.write_text(json.dumps({"ratings": [{"clip": clip, **rating}]}))
    with pytest.raises(ValueError, match=message):
        lab["score_session"](tmp_path / "session", [path])


def test_check_flags_band_limited_quiet_and_clipped_recordings(tmp_path):
    write_wav(tmp_path / "good.wav", speechlike(48000, level=0.1), 48000, width=3)
    write_wav(tmp_path / "dictation.wav", speechlike(16000, level=0.1), 16000)
    write_wav(tmp_path / "bluetooth.wav", speechlike(48000, level=0.1, cutoff=4000), 48000)
    write_wav(tmp_path / "quiet.wav", speechlike(48000, level=0.005), 48000)
    write_wav(tmp_path / "clipped.wav", speechlike(48000, level=0.9), 48000)

    report = {Path(r["file"]).name: r for r in lab["check_recordings"](tmp_path)}
    assert report["good.wav"]["problems"] == []
    assert any("sample rate" in p for p in report["dictation.wav"]["problems"])
    assert any("no sound above" in p for p in report["bluetooth.wav"]["problems"])
    assert any("quiet" in p for p in report["quiet.wav"]["problems"])
    assert any("clipping" in p for p in report["clipped.wav"]["problems"])
