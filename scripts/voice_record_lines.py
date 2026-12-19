"""Current line-by-line recorder for the training sentences of the reading script.

Shows one sentence at a time and saves it as training/NNN.wav with its exact text in
training/NNN.txt, so every clip has a known transcript. Lines already saved are skipped,
so you can stop and resume. Needs PipeWire (pw-record, pw-play) on Linux.

    uv run --locked --group data python scripts/voice_record_lines.py --session ~/voice-session
"""

import argparse
import signal
import subprocess
import tempfile
from pathlib import Path

from voice_blind_eval import check_file
from voice_reading_script import BLOCKS


def training_lines():
    """(number, block title, sentence) for every training line, numbered as in the script."""
    lines = []
    for title, sentences in BLOCKS:
        for sentence in sentences:
            lines.append((len(lines) + 1, title, sentence))
    return lines


def pending(folder):
    """Lines that have no saved WAV and transcript yet."""
    folder = Path(folder)
    return [
        line
        for line in training_lines()
        if not (
            (folder / f"{line[0]:03d}.wav").is_file() and (folder / f"{line[0]:03d}.txt").is_file()
        )
    ]


def save(folder, number, text, wav):
    """Move a finished take into place and write its transcript."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    Path(wav).replace(folder / f"{number:03d}.wav")
    (folder / f"{number:03d}.txt").write_text(text + "\n")


def find_mic(name):
    """The PipeWire source whose name contains `name`, or None for the default source."""
    sources = subprocess.run(
        ["pactl", "list", "sources", "short"], capture_output=True, text=True, check=True
    ).stdout
    for row in sources.splitlines():
        source = row.split("\t")[1]
        if name.lower() in source.lower() and "monitor" not in source:
            return source
    return None


def record(path, mic):
    """Record until Enter: 48 kHz, 24-bit, mono."""
    command = ["pw-record", "--rate", "48000", "--channels", "1", "--format", "s24"]
    if mic:
        command += ["--target", mic]
    process = subprocess.Popen([*command, str(path)])
    try:
        input("  Recording. Press Enter when you finish the line.")
    finally:
        process.send_signal(signal.SIGINT)
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--mic", default="EarPods", help="Part of the mic source name.")
    args = parser.parse_args()
    folder = args.session.expanduser() / "training"
    mic = find_mic(args.mic)
    print(f"Mic: {mic or 'system default'}")
    todo = pending(folder)
    total = len(training_lines())
    print(f"{total - len(todo)} of {total} lines saved. Ctrl+C stops; saved lines are kept.")
    with tempfile.TemporaryDirectory() as scratch:
        take = Path(scratch) / "take.wav"
        for number, title, text in todo:
            print(f"\n[{number}/{total}] {title}\n\n    {text}\n")
            while True:
                input("  Press Enter, then read the line.")
                record(take, mic)
                result = check_file(take)
                status = "; ".join(result["problems"]) or "OK"
                print(f"  {result['seconds']} s, {result['speech_dbfs']} dBFS: {status}")
                answer = input("  Enter = keep, r = redo, p = play, q = quit: ").strip().lower()
                while answer == "p":
                    subprocess.run(["pw-play", str(take)], check=False)
                    answer = input("  Enter = keep, r = redo, p = play, q = quit: ").strip().lower()
                if answer == "q":
                    return
                if answer != "r":
                    save(folder, number, text, take)
                    break
    print(f"\nAll {total} lines saved in {folder}.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Saved lines are kept; run again to resume.")
