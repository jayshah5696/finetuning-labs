# Voice clone blind evaluation

Speaker-similarity scores from WavLM sat between 0.91 and 0.93 for every system we tried,
so they cannot rank voices. This tool ranks them by blind listening instead.

## Why recordings come first

Every past fine-tune (Qwen3-TTS LoRA, Kokoro Stage 1 and 2) trained on TypeWhisper
dictation audio. That audio is 16 kHz, so it has no sound above about 7.5 kHz. The speech
also sits near -35 dBFS. Kokoro and Qwen generate 24 kHz audio. A spectrum check of the
fine-tuned Kokoro voice showed almost no energy above 8 kHz with the Jay voice vector,
and full-band output with a stock vector on the same checkpoint. The muffled recording
channel became part of the learned voice. Listeners heard it as metallic grain.

The ZONOS profile was enrolled from a TypeWhisper take too. It is cleaner because the
ZONOS weights never changed, but its output is still band-limited.

Check every new recording before training:

```sh
uv run --locked --group data python scripts/voice_blind_eval.py check path/to/recordings
```

A recording passes at 44.1 kHz or more, with sound above 12 kHz, speech louder than
-32 dBFS, and no clipping. Bluetooth mics and dictation apps fail the bandwidth check.

## Record a session

```sh
uv run --locked python scripts/voice_reading_script.py --out ~/voice-session
```

This writes `reading-script.md` and the exact text of the eight held-out lines. To record
from the terminal, find the mic's ID with `wpctl status`, then:

```sh
pw-record --target <mic-id> --rate 48000 --channels 1 --format s24 enrollment.wav
```

Stop with Ctrl+C. Audacity at 48 kHz mono works too.

## Run a blind comparison

Put each system's outputs in its own folder with the same file names, for example
`zonos/casual.wav` and `lora/casual.wav`. Put real held-out recordings in a reference
folder. A real `casual.wav` with `casual.txt` appears beside that sentence.

```sh
uv run --locked --group data python scripts/voice_blind_eval.py make \
  --system zonos=out/zonos --system lora=out/lora \
  --reference held-out/ --out eval/session-1 --seed 1
```

Share only `eval/session-1/listen/`. Open `index.html`, rate each clip, and download the
ratings. Playback copies are loudness-matched; scoring reads the raw files. Keep
`eval/session-1/key/` hidden until scoring:

```sh
uv run --locked --group data python scripts/voice_blind_eval.py score \
  --session eval/session-1 ratings-jay.json ratings-friend.json
```

The score reports mean similarity, naturalness, artifact rate, similarity wins per
sentence, and the median bandwidth of each system's raw output. Treat a small session
as a screening result. Ship a new voice only if it beats the current one on similarity
without losing on naturalness or artifacts.
