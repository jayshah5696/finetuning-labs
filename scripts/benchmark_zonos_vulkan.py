"""Current ZONOS3-Mini Vulkan benchmark for long speech with a saved embedding."""

import argparse
import json
import re
import subprocess
import time
import wave
from pathlib import Path

PASSAGES = (
    (
        "We arrived at the station just after sunrise. The coffee stand was already open, "
        "and a few people were waiting quietly by the tracks. I bought two cups, handed one "
        "to my friend, and checked the board above the ticket window. Our train was running "
        "late, so we walked to the end of the platform to watch the sky brighten. A worker "
        "in a yellow jacket opened a small gate and waved to the driver of a passing freight train. "
        "By then the station clock had struck seven."
    ),
    (
        "When the train finally arrived, we found seats beside a wide window. The city gave "
        "way to open fields and rows of old trees. Somewhere beyond the river, the conductor "
        "announced a short stop in a village I had never visited. I put my book down and "
        "watched a cyclist cross the bridge. My friend opened a paper bag and offered me "
        "a piece of bread from the market. We agreed to get off at the next stop and walk "
        "the rest of the way before lunch."
    ),
    (
        "The village square was smaller than I expected. A stone fountain stood in the middle, "
        "with benches along two sides. We asked a shopkeeper which path led back to the river. "
        "She told us to follow the wall until we saw a blue sign, then turn left past the garden. "
        "We took our time and stopped at a stall where someone was selling apples from a wooden crate. "
        "A light wind picked up as we reached the path, and the clouds began to move over the hill."
    ),
    (
        "We followed the river for another hour. The path curved around a field and ended at a low "
        "bridge with a view of the water. I took a photo and put my phone back in my pocket. "
        "Across the bridge, there was a small cafe with a table free outside. We sat down, "
        "ordered soup, and compared the photos we had taken that morning. There was enough "
        "time to finish lunch before the next train, so we stayed a little longer and listened "
        "to the water before walking back to the station."
    ),
)


def render(args, text, path, seed):
    command = [
        str(args.cli.resolve()),
        str(args.backbone.resolve()),
        "--tts",
        text,
        str(path),
        "--gpu",
        "--speaker-embedding",
        str(args.embedding.resolve()),
        "--max",
        "720",
        "--cfg-scale",
        str(args.cfg),
        "--seed",
        str(seed),
    ]
    started = time.perf_counter()
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=180)
    elapsed = time.perf_counter() - started
    log = result.stdout + "\n" + result.stderr
    path.with_suffix(".log").write_text(log)
    if (
        result.returncode
        or "backend = Vulkan" not in log
        or "mossdual_istft tensors on GPU" not in log
    ):
        raise ValueError(f"Vulkan generation failed. See {path.with_suffix('.log')}")
    eos = re.search(r"\beos_frame=(\d+)", log)
    if not eos or not 0 < int(eos[1]) < 710:
        raise ValueError(f"Generation did not end before the limit. See {path.with_suffix('.log')}")
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != 44100 or wav.getnchannels() != 1 or not wav.getnframes():
            raise ValueError(f"Invalid output at {path}")
        seconds = wav.getnframes() / wav.getframerate()
    return {"wall_seconds": elapsed, "audio_seconds": seconds}


def join(paths, destination):
    with wave.open(str(destination), "wb") as output:
        for index, path in enumerate(paths):
            with wave.open(str(path), "rb") as source:
                if index == 0:
                    output.setparams(source.getparams())
                output.writeframes(source.readframes(source.getnframes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--embedding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cfg", type=float, default=1.35)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for rep in range(args.repeats):
        for count in (2, 4):
            label = f"{count}-parts-take-{rep + 1}"
            paths = [args.output / f"{label}-{i + 1}.wav" for i in range(count)]
            started = time.perf_counter()
            parts = [
                render(args, text, path, 4200 + i)
                for i, (text, path) in enumerate(zip(PASSAGES, paths))
            ]
            join(paths, args.output / f"{label}.wav")
            row = {
                "take": label,
                "wall_seconds": time.perf_counter() - started,
                "audio_seconds": sum(part["audio_seconds"] for part in parts),
                "parts": parts,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            (args.output / "timings.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
