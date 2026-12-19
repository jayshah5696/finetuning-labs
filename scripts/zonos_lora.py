"""Current ZONOS3-Mini LoRA voice fine-tune: prepare tokens, train an adapter, generate.

prepare   (local, needs zonos3-cli and its encoder files) Turn training/NNN.wav + NNN.txt
          and a reference clip into codec tokens: dataset/{manifest.jsonl, codes/, reference.npy}.
train     (GPU) Train a LoRA adapter on the ZONOS language model, with the reference
          tokens as the voice prompt, exactly as `zonos3-cli --clone ... --speaker-mode
          reference` prompts it at inference.
generate  (GPU) Speak the held-out sentences with or without an adapter, for
          `voice_blind_eval.py make`.

The model's forward pass is inference-only: it runs under no_grad and calls
F.linear(x, module.weight) directly, so peft cannot wrap it. LoRA is added as a weight
parametrization instead (W + B @ A * alpha / r), which every `.weight` read picks up.
"""

import argparse
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MODEL = "Zyphra/ZONOS3-Mini-hf"
MODEL_REVISION = "e39d30df560125d9c434acd5cb0e83e4c2d64e0d"
RUNTIME = Path("~/.local/share/zonos3-mini-jay").expanduser()
TARGETS = ("in_proj", "wo", "wq", "latent_down", "latent_up", "w_out")
SEED = 1234


# ---------------------------------------------------------------------------- tokens


def shear(frames, pad, length):
    """Delay pattern: row r holds codebook j of frame r - j, pad outside (as the model)."""
    count, n = frames.shape
    out = np.full((length, n), pad, dtype=np.int64)
    for j in range(n):
        end = min(length, count + j)
        if end > j:
            out[j:end, j] = frames[: end - j, j]
    return out


def target_rows(prompt, codes, *, silence_frame, prefill, pad, eoa, text_pad):
    """Input rows and next-row targets for one clip.

    `prompt` is the model's own prompt [rows, n + 1], ending in `prefill` silence rows.
    The audio continues it: silence frames, the clip's frames, then one end-of-audio frame,
    all in the delay pattern. Targets are -100 where the row is padding or is prompt.
    """
    n = codes.shape[1]
    frames = np.concatenate(
        [np.tile(silence_frame, (prefill, 1)), codes, np.full((1, n), eoa)]
    ).astype(np.int64)
    audio = np.full((len(frames) + n - 1, n + 1), text_pad, dtype=np.int64)
    audio[:, :n] = shear(frames, pad, len(audio))
    if prefill and not np.array_equal(prompt[-prefill:], audio[:prefill]):
        raise ValueError("The prompt's silence rows do not match the audio layout")
    rows = np.concatenate([prompt, audio[prefill:]])
    targets = np.full((len(rows), n), -100, dtype=np.int64)
    targets[len(prompt) - 1 : -1] = rows[len(prompt) :, :n]
    targets[targets == pad] = -100
    return rows, targets


# ---------------------------------------------------------------------------- prepare


def trim(x, rate, margin=0.2, floor_db=-40.0):
    """Cut leading and trailing silence, keeping `margin` seconds around the speech."""
    hop = rate // 100
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    db = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    voiced = np.flatnonzero(db > np.percentile(db, 95) + floor_db)
    if not len(voiced):
        raise ValueError("No speech found")
    start = max(0, voiced[0] * hop - int(margin * rate))
    end = min(len(x), (voiced[-1] + 1) * hop + int(margin * rate))
    return x[start:end]


def encode(cli, wav, out):
    """Codec tokens [frames, 10] of a 44.1 kHz WAV through zonos3-cli's encoder."""
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run(
            [
                cli,
                RUNTIME / "models/backbone-ptq.gguf",
                "--tts",
                ".",
                Path(scratch) / "unused.wav",
                "--gpu",
                "--clone",
                wav,
                "--speaker-mode",
                "reference",
                "--save-reference",
                out,
                "--max",
                "1",
            ],
            capture_output=True,
            check=False,  # exits 1 after saving: one frame is too short to decode
        )
    codes = np.load(out)
    if codes.ndim != 2 or codes.shape[1] != 10 or not len(codes):
        raise RuntimeError(f"Encoding {wav} failed")
    return codes


def to_44k(source, target, seconds=None):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source)]
    if seconds:
        command += ["-t", str(seconds)]
    subprocess.run(
        [*command, "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(target)], check=True
    )


def training_texts(folder, held_out):
    """Clip -> transcript for every WAV, checked before any slow encoding starts."""
    clips = sorted(Path(folder).glob("*.wav"))
    if not clips:
        raise FileNotFoundError(f"No training WAVs in {folder}")
    blocked = {_words(p.read_text()) for p in Path(held_out).expanduser().glob("*.txt")}
    texts = {}
    for clip in clips:
        transcript = clip.with_suffix(".txt")
        if not transcript.is_file() or not transcript.read_text().strip():
            raise ValueError(f"{clip.name} has no transcript {transcript.name}")
        texts[clip] = transcript.read_text().strip()
        if _words(texts[clip]) in blocked:
            raise ValueError(f"{clip.name} is a held-out test sentence")
    return texts


def prepare(session, out, reference, reference_seconds, held_out):
    sys.path.insert(0, str(Path(__file__).parent))
    from voice_blind_eval import read_wav, write_wav

    session, out = Path(session).expanduser(), Path(out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    texts = training_texts(session / "training", held_out)
    cli = RUNTIME / "zonos3-cli"
    (out / "codes").mkdir(parents=True)
    with tempfile.TemporaryDirectory() as scratch:
        ref = Path(scratch) / "reference.wav"
        to_44k(Path(reference).expanduser(), ref, reference_seconds)
        encode(cli, ref, out / "reference.npy")
        rows = []
        for i, (clip, text) in enumerate(texts.items(), 1):
            x, rate = read_wav(clip)
            cut = Path(scratch) / "cut.wav"
            write_wav(cut, trim(x, rate), rate)
            wav44 = Path(scratch) / "clip.wav"
            to_44k(cut, wav44)
            codes = encode(cli, wav44, out / "codes" / f"{clip.stem}.npy")
            rows.append({"id": clip.stem, "text": text, "frames": len(codes)})
            print(f"{i}/{len(texts)} {clip.stem}: {len(codes)} frames")
    with open(out / "manifest.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    minutes = sum(r["frames"] for r in rows) / 15 / 60
    print(f"Wrote {len(rows)} clips ({minutes:.1f} min) to {out}")


def _words(text):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


# ---------------------------------------------------------------------------- model


def load_model(device):
    import torch
    from transformers import AutoModel

    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    model = AutoModel.from_pretrained(
        MODEL, revision=MODEL_REVISION, trust_remote_code=True, dtype=dtype
    )
    return model.to(device).eval()


def add_lora(model, rank, alpha, targets=TARGETS):
    """Attach LoRA to the named linear layers of the language model; returns the modules."""
    import torch
    from torch import nn
    from torch.nn.utils import parametrize

    class LoRA(nn.Module):
        def __init__(self, out_features, in_features):
            super().__init__()
            self.A = nn.Parameter(torch.empty(rank, in_features))
            self.B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.scale = alpha / rank

        def forward(self, weight):
            return weight + (self.B @ self.A * self.scale).to(weight.dtype)

    added = {}
    device = model.lm.multi_output.weight.device
    for name, module in model.lm.layers.named_modules():
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            lora = LoRA(*module.weight.shape).to(device)
            parametrize.register_parametrization(module, "weight", lora, unsafe=True)
            added[f"layers.{name}"] = lora
    if not added:
        raise ValueError(f"No layers matched {targets}")
    return added


def lora_state(added):
    return {f"{k}.{p}": getattr(m, p).detach().cpu() for k, m in added.items() for p in ("A", "B")}


def load_adapter(model, path):
    from safetensors.torch import load_file

    config = json.loads((Path(path) / "adapter.json").read_text())
    added = add_lora(model, config["rank"], config["alpha"], tuple(config["targets"]))
    state = load_file(Path(path) / "adapter.safetensors")
    for key, module in added.items():
        module.A.data.copy_(state[f"{key}.A"])
        module.B.data.copy_(state[f"{key}.B"])
    return added


def _remote(model):
    """The model's own module, for its cache class."""
    return sys.modules[type(model.lm).__module__]


def prompt_for(model, text, reference):
    """The conditional prompt branch zonos3 builds for reference-mode cloning."""
    normalized = model.normalize_text(text, "en_us")
    cond, _, _ = model.build_prompt(
        normalized,
        speaker_reference_codes=model._reference_codes(reference),
        condition_ids=model._condition_ids(None, None),
        silence_prefill_frames=model.config.generation["silence_prefill_frames"],
    )
    return cond


def example(model, text, codes, reference):
    """Input rows, targets, and condition rows for one training clip."""
    c, g = model.config.lm, model.config.generation
    cond = prompt_for(model, text, reference)
    rows, targets = target_rows(
        cond.rows.numpy().astype(np.int64),
        codes,
        silence_frame=np.array(g["silence_frame"]),
        prefill=g["silence_prefill_frames"],
        pad=c["audio_pad_id"],
        eoa=c["eoa_id"],
        text_pad=c["text_vocab"],
    )
    return rows, targets, cond.condition_rows()


def clip_loss(model, item):
    """Mean cross-entropy over the clip's real target tokens, with gradients."""
    import torch
    import torch.nn.functional as F

    rows, targets, conditions = item
    lm = model.lm
    device = lm.multi_output.weight.device
    forward = type(lm).forward.__wrapped__  # skip the inference-only no_grad wrapper
    logits = forward(
        lm, torch.as_tensor(rows), _remote(model).Zonos3MiniCache(), condition_rows=conditions
    )
    targets = torch.as_tensor(targets, device=device)
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100
    )


# ---------------------------------------------------------------------------- train


def read_dataset(folder):
    folder = Path(folder).expanduser()
    rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text().splitlines()]
    reference = np.load(folder / "reference.npy")
    return [
        (r["id"], r["text"], np.load(folder / "codes" / f"{r['id']}.npy")) for r in rows
    ], reference


def train(args):
    import torch
    from safetensors.torch import save_file

    out = Path(args.output).expanduser()
    if out.exists():
        raise FileExistsError(f"{out} exists: choose a new output folder")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    clips, reference = read_dataset(args.dataset)
    random.shuffle(clips)
    held = max(1, round(len(clips) * args.val_fraction))
    val, fit = clips[:held], clips[held:]
    model = load_model(args.device)
    items = {cid: example(model, text, codes, reference) for cid, text, codes in clips}
    added = add_lora(model, args.rank, args.alpha)
    params = [p for m in added.values() for p in (m.A, m.B)]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.epochs * math.ceil(len(fit) / args.accumulate)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * s / total)),
    )

    def evaluate():
        with torch.no_grad():
            return float(np.mean([clip_loss(model, items[cid]).item() for cid, _, _ in val]))

    history = [{"epoch": 0, "val_loss": evaluate()}]
    print(f"epoch 0: val {history[0]['val_loss']:.4f} ({len(fit)} train, {len(val)} val clips)")
    for epoch in range(1, args.epochs + 1):
        random.shuffle(fit)
        started, losses = time.time(), []
        for step, (cid, _, _) in enumerate(fit, 1):
            loss = clip_loss(model, items[cid])
            (loss / args.accumulate).backward()
            losses.append(loss.item())
            if step % args.accumulate == 0 or step == len(fit):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": evaluate(),
            "seconds": round(time.time() - started, 1),
        }
        history.append(record)
        print(
            f"epoch {epoch}: train {record['train_loss']:.4f}, val {record['val_loss']:.4f}, {record['seconds']} s"
        )
        folder = out / f"epoch-{epoch}"
        folder.mkdir(parents=True)
        save_file(lora_state(added), folder / "adapter.safetensors")
        config = {
            "rank": args.rank,
            "alpha": args.alpha,
            "targets": list(TARGETS),
            "model_revision": MODEL_REVISION,
        }
        (folder / "adapter.json").write_text(json.dumps(config, indent=1))
    shutil.copy(Path(args.dataset).expanduser() / "reference.npy", out / "reference.npy")
    (out / "history.json").write_text(
        json.dumps({"val_clips": [c for c, _, _ in val], "epochs": history}, indent=1)
    )


# ---------------------------------------------------------------------------- generate


def generate(args):
    import torch

    sys.path.insert(0, str(Path(__file__).parent))
    from voice_blind_eval import write_wav

    out = Path(args.output).expanduser()
    out.mkdir(parents=True, exist_ok=False)
    model = load_model(args.device)
    if args.adapter:
        load_adapter(model, args.adapter)
    reference = np.load(Path(args.reference).expanduser())
    for path in sorted(Path(args.texts).expanduser().glob("*.txt")):
        with torch.no_grad():
            speech = model.generate(
                path.read_text().strip(),
                speaker_mode="reference",
                speaker_reference_codes=reference,
                speaker_cfg_scale=args.cfg_scale,
                seed=args.seed,
            )
        write_wav(out / f"{path.stem}.wav", speech.waveform.numpy(), speech.sampling_rate)
        print(f"{path.stem}: {len(speech.waveform) / speech.sampling_rate:.1f} s")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--session", required=True, help="Folder with training/NNN.wav and NNN.txt")
    p.add_argument("--reference", required=True, help="Voice prompt recording, e.g. enrollment.wav")
    p.add_argument("--reference-seconds", type=float, default=15)
    p.add_argument("--held-out", required=True, help="Folder of held-out .txt lines to keep out")
    p.add_argument("--output", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--device", default="cuda")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=float, default=16)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--accumulate", type=int, default=8)
    t.add_argument("--warmup", type=int, default=10)
    t.add_argument("--val-fraction", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=SEED)
    g = sub.add_parser("generate")
    g.add_argument("--texts", required=True, help="Folder of <id>.txt sentences")
    g.add_argument("--reference", required=True, help="reference.npy from prepare or train")
    g.add_argument("--adapter", help="An epoch-N folder; omit for the base model")
    g.add_argument("--output", required=True)
    g.add_argument("--device", default="cuda")
    g.add_argument("--cfg-scale", type=float, default=1.35)
    g.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.session, args.output, args.reference, args.reference_seconds, args.held_out)
    elif args.command == "train":
        train(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
