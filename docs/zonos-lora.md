# Fine-tune ZONOS3-Mini on your voice

This is the current recipe for a LoRA adapter on the ZONOS3-Mini language model. It
trains on sentence recordings with exact transcripts. The voice prompt is 15 seconds
of your enrollment take, the same prompt `zonos3-cli --clone ... --speaker-mode
reference` uses. The adapter learns what that prompt alone does not reproduce.

Earlier fine-tunes trained on 16 kHz dictation audio and learned its muffled sound.
Record new training data first. See [voice-blind-eval.md](voice-blind-eval.md).

## 1. Record the training sentences

```sh
uv run --locked --group data python scripts/voice_record_lines.py --session ~/voice-session
```

The recorder shows one sentence at a time. It saves `training/NNN.wav` and the
exact text in `training/NNN.txt`. It checks each take for level, bandwidth, and
clipping. Press `r` to redo a take. Run it again to resume.

## 2. Turn the recordings into tokens (this machine)

`prepare` trims silence, converts each clip to 44.1 kHz, and encodes it with
`zonos3-cli`. It needs `zac-encoder.gguf` and `ssl-teacher.gguf` next to the
backbone, from `gguf/` in
[Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini). Each clip takes
about 7.5 seconds to encode.

```sh
uv run --locked --group data python scripts/zonos_lora.py prepare \
  --session ~/voice-session \
  --reference ~/voice-session/enrollment/enrollment.wav \
  --held-out ~/voice-session/held-out \
  --output ~/voice-session/zonos-dataset
```

The command stops before encoding if a clip has no transcript, or if a transcript
matches a held-out test sentence. The dataset has `manifest.jsonl`, `codes/*.npy`,
and `reference.npy`. Codec tokens decode back into your voice, so keep them private.

## 3. Train

The trainer uses the PyTorch release `Zyphra/ZONOS3-Mini-hf` at a pinned revision.
On Colab, choose an L4 GPU and upload `zonos-dataset/`. Then run:

```python
%pip install "transformers>=4.57" safetensors zyphra-textnorm==0.4.2
!git clone -b voice/zonos-lora https://github.com/jayshah5696/finetuning-labs.git /content/finetuning-labs
```

```bash
%%bash
cd /content/finetuning-labs
python scripts/zonos_lora.py train --dataset /content/zonos-dataset --output /content/zonos-run
```

The defaults are rank 16, alpha 16, a learning rate of 1e-4, 3 epochs, and 8
clips per update. The trainer holds out 5% of clips and prints their loss after
each epoch. It saves `epoch-N/adapter.safetensors`, `history.json`, and a copy
of `reference.npy`. Pick the epoch with the lowest validation loss, then confirm
it by listening.

On this machine (Radeon 780M, ROCm PyTorch), a smoke run on 8 clips took about
5.4 seconds per clip per epoch. At that speed, 180 clips take about 16 minutes
per epoch. This is an estimate, not a measured run. Pass `--device cuda` (ROCm
also uses this name).

### How the training sequence is built

Each example is the model's own inference prompt: `[reference tokens][condition
rows][text][3 silence rows]`. The prompt comes from `build_prompt`, so it matches
generation exactly. The clip's tokens follow in the model's delay pattern: row r
holds codebook j of frame r - j. One end-of-audio frame closes the clip. The loss
covers every row after the prompt and skips padding.

Two checks on the base model support this layout:

- The model's own generated tokens score 3.0 nats on codebook 0 and 3.6 on
  codebooks 1 to 9. Without the delay pattern, codebooks 1 to 9 score 10.
- On real recordings, pairing a clip with the wrong text raises the codebook 0
  loss from 5.25 to 6.46. The end-of-audio tokens score 0.05.

The model's forward pass runs under `no_grad` and calls `F.linear(x, module.weight)`
directly, so peft cannot attach to it. The trainer adds LoRA as a weight
parametrization on the attention, GDN, dense, and MoE latent projections.
Routers and expert weights stay frozen.

## 4. Listen

Generate the held-out sentences with the base model and with the adapter. Use
the same seed and reference:

```bash
python scripts/zonos_lora.py generate --texts ~/voice-session/held-out \
  --reference /content/zonos-run/reference.npy --output /content/gen-base
python scripts/zonos_lora.py generate --texts ~/voice-session/held-out \
  --reference /content/zonos-run/reference.npy \
  --adapter /content/zonos-run/epoch-2 --output /content/gen-lora
```

Build a blind session from both folders with `voice_blind_eval.py make`, using the
real held-out recordings as the reference. Keep the adapter only if it beats the
base clone on likeness without losing naturalness.

The adapter runs in PyTorch only. The local Vulkan app (`zonos3-cli`) cannot load
it yet. That would need the merged weights converted to GGUF.
