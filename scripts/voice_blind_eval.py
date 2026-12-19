"""Current blind listening evaluation for voice clones, plus a recording quality check.

make   Build a blind session from one folder of WAVs per system (same <id>.wav names).
       Writes listen/ (share this: rating page and anonymous, loudness-matched clips)
       and key/ (keep this: which clip came from which system).
score  Unblind one or more downloaded rating files and compare systems.
check  Check new recordings before training: sample rate, real bandwidth, level, clipping.

Why `check` exists: TypeWhisper dictation audio is 16 kHz, so it has no sound above
about 7.5 kHz. Fine-tunes trained on it learned that muffled channel and rendered it
as metallic grain. Train only on recordings that pass this check.
"""

import argparse
import json
import random
import wave
from pathlib import Path

import numpy as np

TARGET_DB = -23.0
MIN_RATE = 44100
MIN_CUTOFF_HZ = 12000
QUIET_DB = -32.0


def read_wav(path):
    """Return mono float samples in [-1, 1] and the sample rate. Supports 16/24/32-bit PCM."""
    with wave.open(str(path), "rb") as src:
        width, rate, channels = src.getsampwidth(), src.getframerate(), src.getnchannels()
        raw = src.readframes(src.getnframes())
    if width == 2:
        ints = np.frombuffer(raw, "<i2").astype(np.float64)
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        ints = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)).astype(np.int64)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints).astype(np.float64)
    elif width == 4:
        ints = np.frombuffer(raw, "<i4").astype(np.float64)
    else:
        raise ValueError(f"{path}: unsupported {8 * width}-bit WAV. Export 16 or 24-bit PCM.")
    x = ints / float(2 ** (8 * width - 1))
    return x.reshape(-1, channels).mean(1), rate


def write_wav(path, x, rate):
    ints = np.round(np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(ints.tobytes())


def _frames(x, rate, ms=25):
    n = max(1, int(rate * ms / 1000))
    k = len(x) // n
    if k == 0:
        raise ValueError("Audio is shorter than one 25 ms frame.")
    return x[: k * n].reshape(k, n)


def _loud(frames):
    db = 10 * np.log10((frames**2).mean(1) + 1e-12)
    return frames[db > np.percentile(db, 95) - 20]


def speech_level_db(x, rate):
    """RMS level of the speaking parts, ignoring pauses."""
    return float(10 * np.log10((_loud(_frames(x, rate)) ** 2).mean() + 1e-12))


def cutoff_hz(x, rate, floor_db=-50.0):
    """Highest frequency where speech still has energy within `floor_db` of its peak band."""
    frames = _loud(_frames(x, rate))
    spec = (np.abs(np.fft.rfft(frames * np.hanning(frames.shape[1]), axis=1)) ** 2).mean(0)
    freqs = np.fft.rfftfreq(frames.shape[1], 1 / rate)
    edges = np.arange(0, rate / 2, 250)
    bands = np.array([spec[(freqs >= a) & (freqs < a + 250)].mean() for a in edges])
    db = 10 * np.log10(bands / bands.max() + 1e-15)
    return int(edges[np.where(db > floor_db)[0].max()] + 250)


def _matched(x, rate):
    gain = 10 ** ((TARGET_DB - speech_level_db(x, rate)) / 20)
    peak = np.abs(x).max() * gain
    return x * gain * (min(1.0, 0.99 / peak) if peak else 1.0)


def make_session(systems, reference_dir, out, seed):
    """Write out/listen (shareable) and out/key (answer key) for a blind comparison."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty. Choose a new output folder.")
    systems = {name: Path(folder) for name, folder in systems.items()}
    ids = sorted({p.stem for folder in systems.values() for p in folder.glob("*.wav")})
    for name, folder in systems.items():
        missing = [i for i in ids if not (folder / f"{i}.wav").is_file()]
        if missing:
            raise ValueError(f"{name} is missing: {', '.join(missing)}")
    if len(systems) < 2 or not ids:
        raise ValueError("Give at least two systems that share WAV names.")

    rng = random.Random(seed)
    listen, key_dir = out / "listen", out / "key"
    (listen / "clips").mkdir(parents=True)
    (listen / "real").mkdir()
    key_dir.mkdir()

    refs = {}
    if reference_dir:
        for p in sorted(Path(reference_dir).glob("*.wav")):
            x, rate = read_wav(p)
            write_wav(listen / "real" / p.name, _matched(x, rate), rate)
            refs[p.stem] = f"real/{p.name}"

    key, items, used = {}, [], set()
    for item_id in ids:
        clips = []
        for name in rng.sample(sorted(systems), len(systems)):
            clip = f"{rng.getrandbits(32):08x}"
            while clip in used:
                clip = f"{rng.getrandbits(32):08x}"
            used.add(clip)
            raw = systems[name] / f"{item_id}.wav"
            x, rate = read_wav(raw)
            write_wav(listen / "clips" / f"{clip}.wav", _matched(x, rate), rate)
            key[clip] = {"system": name, "item": item_id, "raw": str(raw.resolve())}
            clips.append(clip)
        text_file = Path(reference_dir or "", f"{item_id}.txt")
        items.append(
            {
                "id": item_id,
                "text": text_file.read_text().strip()
                if reference_dir and text_file.is_file()
                else "",
                "reference": refs.get(item_id),
                "clips": clips,
            }
        )

    session = {
        "session": f"{rng.getrandbits(32):08x}",
        "real_voice": sorted(refs.values()),
        "items": items,
    }
    (listen / "session.json").write_text(json.dumps(session, indent=1))
    (listen / "index.html").write_text(_page(session))
    (key_dir / "answer-key.json").write_text(json.dumps(key, indent=1))
    return session


def _validate(rating, key):
    clip = rating.get("clip")
    if clip not in key:
        raise ValueError(f"Unknown clip {clip!r}. Ratings belong to another session.")
    for field in ("similarity", "naturalness"):
        value = rating.get(field)
        if not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f"{clip}: {field} must be 1 to 5, got {value!r}")


def score_session(session_dir, rating_files):
    """Unblind ratings. Wins count items where a system had the single highest similarity."""
    session_dir = Path(session_dir)
    key = json.loads((session_dir / "key" / "answer-key.json").read_text())
    rows = []
    for path in rating_files:
        data = json.loads(Path(path).read_text())
        for rating in data["ratings"]:
            _validate(rating, key)
            rows.append(
                {**rating, "rater": data.get("rater", Path(path).stem), **key[rating["clip"]]}
            )

    systems = sorted({v["system"] for v in key.values()})
    result = {"ratings": len(rows), "clips": len(key), "systems": {}}
    for name in systems:
        mine = [r for r in rows if r["system"] == name]
        raws = sorted({v["raw"] for v in key.values() if v["system"] == name})
        audio = [read_wav(p) for p in raws]
        result["systems"][name] = {
            "n": len(mine),
            "similarity": round(float(np.mean([r["similarity"] for r in mine])), 2)
            if mine
            else None,
            "naturalness": round(float(np.mean([r["naturalness"] for r in mine])), 2)
            if mine
            else None,
            "artifact_rate": round(float(np.mean([bool(r.get("artifacts")) for r in mine])), 2)
            if mine
            else None,
            "similarity_wins": 0,
            "median_cutoff_hz": int(np.median([cutoff_hz(x, sr) for x, sr in audio])),
        }
    groups = {}
    for r in rows:
        groups.setdefault((r["rater"], r["item"]), []).append(r)
    for group in groups.values():
        best = max(r["similarity"] for r in group)
        top = [r for r in group if r["similarity"] == best]
        if len(top) == 1:
            result["systems"][top[0]["system"]]["similarity_wins"] += 1
    return result


def check_recordings(folder):
    """Flag recordings that would teach a model a muffled, quiet, or distorted voice."""
    report = []
    for path in sorted(Path(folder).glob("*.wav")):
        x, rate = read_wav(path)
        level, cut = speech_level_db(x, rate), cutoff_hz(x, rate)
        clipped = float(np.mean(np.abs(x) >= 0.999))
        problems = []
        if rate < MIN_RATE:
            problems.append(f"sample rate {rate} Hz: record at 48000 Hz")
        if cut < MIN_CUTOFF_HZ:
            problems.append(
                f"no sound above {cut / 1000:.1f} kHz: use a wired or USB mic, "
                "not Bluetooth or a dictation app"
            )
        if level < QUIET_DB:
            problems.append(f"quiet ({level:.0f} dBFS speech): raise mic gain")
        if clipped > 0.001:
            problems.append(f"clipping on {clipped:.1%} of samples: lower mic gain")
        report.append(
            {
                "file": str(path),
                "rate": rate,
                "seconds": round(len(x) / rate, 1),
                "speech_dbfs": round(level, 1),
                "cutoff_hz": cut,
                "problems": problems,
            }
        )
    return report


def _page(session):
    # Browsers do not decode entities inside <script>; escape "<" as a JSON escape instead.
    data = json.dumps(session).replace("<", "\\u003c")
    return PAGE.replace("__SESSION__", data)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind voice test</title>
<style>
:root { --bg:#fafaf9; --fg:#1c1917; --muted:#57534e; --card:#fff; --line:#e7e5e4; --accent:#2563eb; }
@media (prefers-color-scheme: dark) { :root { --bg:#1c1917; --fg:#f5f5f4; --muted:#a8a29e;
  --card:#292524; --line:#44403c; --accent:#60a5fa; } }
body { background:var(--bg); color:var(--fg); font:16px/1.5 system-ui, sans-serif;
  margin:0 auto; max-width:760px; padding:16px; }
section, .clip { background:var(--card); border:1px solid var(--line); border-radius:8px;
  padding:12px 16px; margin:12px 0; }
.muted { color:var(--muted); font-size:14px; }
audio { width:100%; margin:4px 0; }
.row { display:flex; flex-wrap:wrap; gap:8px 16px; align-items:center; margin:4px 0; }
.row b { min-width:130px; font-weight:600; }
label { white-space:nowrap; }
input[type=text] { width:100%; box-sizing:border-box; padding:6px; background:var(--bg);
  color:var(--fg); border:1px solid var(--line); border-radius:4px; }
button { background:var(--accent); color:#fff; border:0; border-radius:6px;
  padding:10px 16px; font-size:16px; cursor:pointer; }
</style></head><body>
<h1>Blind voice test</h1>
<p class="muted">Each sentence has clips from different systems in random order. Listen to the
real voice first. Rate each clip on its own. Use headphones and keep the volume fixed.</p>
<section id="real"></section>
<div id="items"></div>
<section>
<div class="row"><b>Your name</b><input type="text" id="rater" placeholder="jay"></div>
<p class="muted" id="progress"></p>
<button id="save">Download ratings</button>
</section>
<script id="session" type="application/json">__SESSION__</script>
<script>
const S = JSON.parse(document.getElementById("session").textContent);
const KEY = "blind-" + S.session;
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const store = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {}
  progress(); };
const el = (tag, attrs = {}, kids = []) => { const n = document.createElement(tag);
  Object.assign(n, attrs); kids.forEach(k => n.append(k)); return n; };
const audio = src => el("audio", { controls: true, preload: "none", src });

const real = document.getElementById("real");
real.append(el("h2", { textContent: "Real voice" }));
if (!S.real_voice.length) real.append(el("p", { className: "muted",
  textContent: "No real recordings in this session. Compare against your memory of the voice." }));
S.real_voice.forEach(src => real.append(audio(src)));

function scale(clip, field, label) {
  const row = el("div", { className: "row" }, [el("b", { textContent: label })]);
  for (let v = 1; v <= 5; v++) {
    const input = el("input", { type: "radio", name: clip + field, value: v,
      checked: state[clip]?.[field] === v });
    input.onchange = () => { (state[clip] ||= {})[field] = v; store(); };
    row.append(el("label", {}, [input, " " + v]));
  }
  return row;
}

const items = document.getElementById("items");
S.items.forEach((item, i) => {
  const sec = el("section", {}, [el("h2", { textContent: `Sentence ${i + 1}` })]);
  if (item.text) sec.append(el("p", { textContent: item.text }));
  if (item.reference) sec.append(el("p", { className: "muted", textContent: "Real recording:" }),
    audio(item.reference));
  item.clips.forEach((clip, j) => {
    const art = el("input", { type: "checkbox", checked: !!state[clip]?.artifacts });
    art.onchange = () => { (state[clip] ||= {}).artifacts = art.checked; store(); };
    const note = el("input", { type: "text", placeholder: "Note (optional)",
      value: state[clip]?.note || "" });
    note.oninput = () => { (state[clip] ||= {}).note = note.value; store(); };
    sec.append(el("div", { className: "clip" }, [
      el("b", { textContent: `Clip ${String.fromCharCode(65 + j)}` }), audio(`clips/${clip}.wav`),
      scale(clip, "similarity", "Sounds like me"), scale(clip, "naturalness", "Sounds natural"),
      el("div", { className: "row" }, [el("label", {}, [art,
        " Buzz, hiss, metallic tone, or cut-off words"])]), note]));
  });
  items.append(sec);
});

const all = S.items.flatMap(i => i.clips);
function progress() {
  const done = all.filter(c => state[c]?.similarity && state[c]?.naturalness).length;
  document.getElementById("progress").textContent = `${done} of ${all.length} clips rated.`;
}
progress();
document.getElementById("save").onclick = () => {
  const rater = document.getElementById("rater").value.trim() || "rater";
  const ratings = all.filter(c => state[c]?.similarity && state[c]?.naturalness).map(c => ({
    clip: c, similarity: state[c].similarity, naturalness: state[c].naturalness,
    artifacts: !!state[c].artifacts, note: state[c].note || "" }));
  const blob = new Blob([JSON.stringify({ session: S.session, rater, ratings }, null, 1)],
    { type: "application/json" });
  const a = el("a", { href: URL.createObjectURL(blob), download: `ratings-${rater}.json` });
  document.body.append(a); a.click(); a.remove();
};
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make")
    make.add_argument("--system", action="append", required=True, metavar="NAME=FOLDER")
    make.add_argument(
        "--reference",
        type=Path,
        help="Real recordings; <id>.wav and <id>.txt "
        "matching a system item appear beside that sentence.",
    )
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--seed", type=int, default=0)
    score = sub.add_parser("score")
    score.add_argument("--session", type=Path, required=True)
    score.add_argument("ratings", type=Path, nargs="+")
    check = sub.add_parser("check")
    check.add_argument("folder", type=Path)
    args = parser.parse_args()

    if args.command == "make":
        systems = dict(s.split("=", 1) for s in args.system)
        session = make_session(systems, args.reference, args.out, args.seed)
        print(
            f"{len(session['items'])} sentences x {len(systems)} systems. "
            f"Open {args.out / 'listen' / 'index.html'}. Keep {args.out / 'key'} hidden."
        )
    elif args.command == "score":
        print(json.dumps(score_session(args.session, args.ratings), indent=1))
    else:
        report = check_recordings(args.folder)
        for row in report:
            status = "OK " if not row["problems"] else "FIX"
            print(
                f"{status} {Path(row['file']).name}: {row['rate']} Hz, {row['seconds']} s, "
                f"{row['speech_dbfs']} dBFS, sound up to {row['cutoff_hz'] / 1000:.1f} kHz"
            )
            for problem in row["problems"]:
                print(f"    - {problem}")
        bad = sum(bool(r["problems"]) for r in report)
        print(f"{len(report) - bad} of {len(report)} recordings pass.")
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
