"""Current Colab voice lab for Qwen3-TTS LoRA training and paired evaluation."""

import argparse
import gc
import json
import math
import random
import sys
from pathlib import Path
from urllib.request import urlretrieve

BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
BASE_REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"
QWEN_CODE_REVISION = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
SEED_START = 4200
MAX_NEW_TOKENS = 384
SAMPLE_RATE = 24000


PROMPTS = [
    (
        "casual",
        "I thought it would take all morning, but I had the first draft ready before lunch.",
    ),
    ("question", "Could you send me the latest version before the meeting?"),
    ("contrast", "I said Tuesday, not Thursday. That changes the whole plan."),
    (
        "numbers",
        "The next train leaves at seven fifteen, and the ticket costs twenty four dollars.",
    ),
    ("names", "Priya will meet Jordan near the library after work."),
    (
        "technical",
        "The server is healthy. The delay starts when the client opens a second connection.",
    ),
    ("list", "Bring a notebook, a charger, and something warm to wear."),
    (
        "long",
        "When I sat down to write, I realized the explanation was clearer if I started with what happened yesterday and walked through the details in the order we found them.",
    ),
]


def load_recordings(manifest):
    """Resolve and validate audio paths before loading the training model."""
    recordings = []
    audio_paths = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        audio = (manifest.parent / row["file_name"]).resolve()
        if not audio.is_file():
            raise FileNotFoundError(audio)
        if audio in audio_paths:
            raise ValueError(f"Duplicate recording: {audio}")
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"{audio} needs a transcript.")
        duration = float(row["duration_seconds"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"{audio} needs a positive duration.")
        recordings.append(
            {"file_name": str(audio), "text": row["text"], "duration_seconds": duration}
        )
        audio_paths.add(audio)
    if not recordings:
        raise ValueError("The training manifest contains no recordings.")
    return recordings


def load_base(torch):
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Google Colab.")
    device = "cuda:0"
    precision = (
        torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
    )
    return snapshot_download(BASE_MODEL, revision=BASE_REVISION, token=False), device, precision


def encode_recordings(records, base_path, device, reference_path):
    from qwen_tts import Qwen3TTSTokenizer

    tokenizer = Qwen3TTSTokenizer.from_pretrained(
        str(Path(base_path) / "speech_tokenizer"), device_map=device
    )
    training_rows = {}

    def encode_batch(batch):
        audio_paths = [row["file_name"] for row in batch]
        result = tokenizer.encode(audio_paths).audio_codes
        if len(result) != len(batch):
            raise RuntimeError("The tokenizer returned an unexpected number of recordings.")
        for row, codes in zip(batch, result, strict=True):
            if codes.ndim != 2 or not codes.shape[0] or codes.shape[1] != 16:
                raise RuntimeError(f"Unexpected audio codes for {row['file_name']}.")
            training_rows[row["file_name"]] = {
                "audio": row["file_name"],
                "text": row["text"],
                "ref_audio": str(reference_path),
                "audio_codes": codes.cpu().tolist(),
            }
        print(f"Encoded {len(training_rows)}/{len(records)} recordings.", flush=True)

    batch = []
    seconds = 0
    for row in sorted(records, key=lambda item: item["duration_seconds"], reverse=True):
        duration = row["duration_seconds"]
        if batch and (len(batch) == 4 or seconds + duration > 45):
            encode_batch(batch)
            batch, seconds = [], 0
        batch.append(row)
        seconds += duration
    if batch:
        encode_batch(batch)
    return [training_rows[row["file_name"]] for row in records]


def run_training(args):
    import librosa
    import soundfile as sf
    import torch
    from peft import LoraConfig, get_peft_model
    from qwen_tts import Qwen3TTSModel
    from safetensors.torch import save_file
    from torch.utils.checkpoint import checkpoint
    from transformers.loss.loss_utils import ForCausalLMLoss

    if args.epochs < 1:
        raise ValueError("Use at least one epoch.")
    records = load_recordings(args.manifest)
    base_path, DEVICE, PRECISION = load_base(torch)
    args.output.mkdir(parents=True, exist_ok=False)
    trainer_dir = args.output / "qwen_trainer"
    trainer_dir.mkdir()
    urlretrieve(
        f"https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/{QWEN_CODE_REVISION}/finetuning/dataset.py",
        trainer_dir / "dataset.py",
    )
    sys.path.insert(0, str(trainer_dir))
    try:
        from dataset import TTSDataset
    finally:
        sys.path.pop(0)

    reference_path = args.output / "speaker-reference.wav"
    reference, _ = librosa.load(args.speaker_ref, sr=SAMPLE_RATE, mono=True)
    sf.write(reference_path, reference, SAMPLE_RATE)
    training_rows = encode_recordings(records, base_path, DEVICE, reference_path)
    gc.collect()
    torch.cuda.empty_cache()

    def batch_loss(talker, batch, speaker_embedding):
        ids = batch["input_ids"]
        codes = batch["codec_ids"]
        mask = batch["codec_mask"]
        text_embeddings = (
            talker.text_projection(talker.model.text_embedding(ids[..., 0]))
            * batch["text_embedding_mask"]
        )
        codec_embeddings = talker.model.codec_embedding(ids[..., 1]) * batch["codec_embedding_mask"]
        codec_embeddings[:, 6] = speaker_embedding
        embeddings = text_embeddings + codec_embeddings
        for level, embed in enumerate(talker.code_predictor.get_input_embeddings(), start=1):
            embeddings = embeddings + embed(codes[..., level]) * mask.unsqueeze(-1)

        output = talker(
            inputs_embeds=embeddings,
            attention_mask=batch["attention_mask"],
            labels=batch["codec_0_labels"],
            output_hidden_states=True,
            use_cache=False,
        )
        # Generation predicts a frame's residual codes from the state before that frame.
        hidden = output.hidden_states[0][-1][:, :-1][mask[:, 1:]]
        codec_targets = codes[mask]

        def residual_loss(target, states):
            return talker.forward_sub_talker_finetune(target, states)[1]

        # Process the residual codebooks in blocks so a long clip does not retain all logits in memory.
        sub_loss = sum(
            checkpoint(residual_loss, targets, states, use_reentrant=False) * len(targets)
            for targets, states in zip(codec_targets.split(128), hidden.split(128), strict=True)
        ) / len(codec_targets)
        return output.loss + 0.3 * sub_loss

    def residual_codebook_loss(logits, labels, vocab_size, **kwargs):
        # Each residual head already predicts the corresponding codebook label.
        return ForCausalLMLoss(
            logits=logits,
            labels=labels,
            vocab_size=vocab_size,
            shift_labels=labels.contiguous(),
            **kwargs,
        )

    def make_batches(rows):
        batch = []
        for index in sorted(range(len(rows)), key=lambda i: len(rows[i]["audio_codes"])):
            length = len(rows[index]["audio_codes"])
            if batch and (len(batch) == 4 or length * (len(batch) + 1) > 640):
                yield batch
                batch = []
            batch.append(index)
        if batch:
            yield batch

    torch.manual_seed(42)
    rng = random.Random(42)
    tts = Qwen3TTSModel.from_pretrained(
        base_path,
        device_map=DEVICE,
        dtype=PRECISION,
        attn_implementation="sdpa",
    )
    model = tts.model
    model.requires_grad_(False).eval()
    dataset = TTSDataset(training_rows, tts.processor, model.config)

    ref_mel = dataset[0]["ref_mel"].clone().to(DEVICE, dtype=PRECISION)
    with torch.no_grad():
        speaker_embedding = model.speaker_encoder(ref_mel).detach()

    layer_count = model.config.talker_config.num_hidden_layers
    adapter = get_peft_model(
        model.talker,
        LoraConfig(
            r=16,
            lora_alpha=32,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            layers_to_transform=list(range(layer_count - 8, layer_count)),
            layers_pattern="layers",
        ),
    )
    adapter.train()
    talker = adapter.get_base_model()
    talker.code_predictor.loss_function = residual_codebook_loss
    trainable = [parameter for parameter in adapter.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.01)

    batches = list(make_batches(training_rows))
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(batches)
        seen, losses, updates = 0, [], 0
        for start in range(0, len(batches), 4):
            accumulation = batches[start : start + 4]
            group_size = sum(len(indices) for indices in accumulation)
            optimizer.zero_grad(set_to_none=True)
            for indices in accumulation:
                cpu_batch = dataset.collate_fn([dataset[index] for index in indices])
                batch = {
                    key: value.to(DEVICE) for key, value in cpu_batch.items() if key != "ref_mels"
                }
                with torch.autocast("cuda", dtype=PRECISION, enabled=PRECISION == torch.bfloat16):
                    loss = batch_loss(talker, batch, speaker_embedding)
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise RuntimeError(f"Nonfinite loss at epoch {epoch}, after {seen} recordings.")
                (loss * (len(indices) / group_size)).backward()
                seen += len(indices)
                losses.extend([value] * len(indices))

            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            print(
                f"Epoch {epoch}/{args.epochs}, {seen}/{len(dataset)} recordings, loss {value:.4f}",
                flush=True,
            )

        if seen != len(dataset) or not updates:
            raise RuntimeError("Training did not process the full dataset and update the adapter.")
        saved = args.output / f"epoch-{epoch}"
        saved.mkdir(parents=True)
        config = adapter.peft_config["default"]
        config.base_model_name_or_path = BASE_MODEL
        config.revision = BASE_REVISION
        adapter.save_pretrained(saved, safe_serialization=True)
        save_file(
            {"embedding": speaker_embedding.cpu().float().contiguous()},
            saved / "speaker.safetensors",
        )
        metrics = {
            "base_model": BASE_MODEL,
            "base_revision": BASE_REVISION,
            "examples_this_epoch": seen,
            "epochs_completed": epoch,
            "optimizer_steps_this_epoch": updates,
            "mean_training_loss": sum(losses) / seen,
        }
        (saved / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"Saved {saved}.", flush=True)


def run_evaluation(args):
    import csv
    from math import gcd

    import jiwer
    import numpy as np
    import soundfile as sf
    import torch
    from peft import PeftModel
    from qwen_tts import Qwen3TTSModel
    from safetensors.torch import load_file
    from scipy.signal import resample_poly
    from transformers import AutoFeatureExtractor, WavLMForXVector, pipeline
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    names = [path.name for path in args.adapters]
    if "base" in names or len(set(names)) != len(names):
        raise ValueError("Give the adapter directories distinct names other than 'base'.")
    actual, ref_rate = sf.read(args.verify_ref, dtype="float32")
    if actual.ndim == 2:
        actual = actual.mean(axis=1)
    starts = args.reference_starts
    if starts is None:
        starts = list(range(0, min(len(actual) // ref_rate // 12, 4) * 12, 12))
    windows = [(start, start + 12) for start in starts]
    if not windows or any(start < 0 or end * ref_rate > len(actual) for start, end in windows):
        raise ValueError("The held-out recording must contain every 12-second reference window.")

    base_path, DEVICE, PRECISION = load_base(torch)
    prompts = PROMPTS
    eval_dir = args.output
    wav_dir = eval_dir / "samples"
    wav_dir.mkdir(parents=True, exist_ok=False)
    speaker = load_file(args.speaker_embedding)["embedding"].reshape(-1)

    def render_arm(arm, adapter_path):
        tts = Qwen3TTSModel.from_pretrained(
            base_path,
            device_map=DEVICE,
            dtype=PRECISION,
            attn_implementation="sdpa",
        )
        model = tts.model
        if adapter_path is not None:
            model.talker = PeftModel.from_pretrained(model.talker, adapter_path).merge_and_unload()
        model.eval()
        # All arms use the same speaker vector, speaker slot, and decoding API.
        profile = model.config.talker_config
        profile.spk_id = {"target_voice": 3000}
        profile.spk_is_dialect = {"target_voice": False}
        model.supported_speakers = profile.spk_id.keys()
        model.config.tts_model_type = model.tts_model_type = "custom_voice"
        weights = model.talker.model.codec_embedding.weight
        with torch.inference_mode():
            weights[3000].copy_(speaker.to(device=weights.device, dtype=weights.dtype))
            for i, (prompt_id, text) in enumerate(prompts):
                torch.manual_seed(SEED_START + i)
                audio, rate = tts.generate_custom_voice(
                    text=text,
                    language=args.language,
                    speaker="target_voice",
                    max_new_tokens=MAX_NEW_TOKENS,
                )
                wav = np.asarray(audio[0]).squeeze()
                if (
                    wav.ndim != 1
                    or not np.isfinite(wav).all()
                    or len(wav) < rate // 2
                    or not np.any(wav)
                ):
                    raise RuntimeError(f"Invalid audio for {arm}/{prompt_id}.")
                sf.write(wav_dir / f"{arm}-{prompt_id}.wav", wav, rate)
                print(f"Generated {arm}/{prompt_id}.", flush=True)

    arms = {"base": None, **dict(zip(names, args.adapters, strict=True))}
    for name, path in arms.items():
        render_arm(name, path)
        gc.collect()
        torch.cuda.empty_cache()

    def to_16k(wav, rate):
        factor = gcd(rate, 16000)
        return resample_poly(wav, 16000 // factor, rate // factor).astype(np.float32)

    asr_id = "openai/whisper-small.en"
    asr_rev = "e8727524f962ee844a7319d92be39ac1bd25655a"
    asr = pipeline(
        "automatic-speech-recognition", model=asr_id, revision=asr_rev, device=0, token=False
    )
    normalize = EnglishTextNormalizer({})
    rows = []
    for arm in arms:
        for prompt_id, expected in prompts:
            path = wav_dir / f"{arm}-{prompt_id}.wav"
            wav, rate = sf.read(path, dtype="float32")
            transcript = asr(
                {"raw": to_16k(wav, rate), "sampling_rate": 16000},
                return_timestamps=len(wav) > 29 * rate,
            )["text"].strip()
            result = jiwer.process_words(normalize(expected), normalize(transcript))
            rows.append(
                {
                    "arm": arm,
                    "id": prompt_id,
                    "text": expected,
                    "asr": transcript,
                    "edits": result.substitutions + result.deletions + result.insertions,
                    "words": result.hits + result.substitutions + result.deletions,
                    "duration_seconds": len(wav) / rate,
                    "near_generation_limit": len(wav) / rate >= 30.5,
                    "wav": path.name,
                }
            )
    del asr
    gc.collect()
    torch.cuda.empty_cache()

    verifier_id = "microsoft/wavlm-base-plus-sv"
    verifier_rev = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
    extractor = AutoFeatureExtractor.from_pretrained(
        verifier_id, revision=verifier_rev, token=False
    )
    verifier = (
        WavLMForXVector.from_pretrained(verifier_id, revision=verifier_rev, token=False)
        .to(DEVICE)
        .eval()
    )

    def vector(wav, rate):
        inp = extractor(to_16k(wav, rate), sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            output = verifier(**{k: v.to(DEVICE) for k, v in inp.items()})
        return torch.nn.functional.normalize(output.embeddings.float(), dim=-1)[0].cpu()

    refs = torch.stack([vector(actual[a * ref_rate : b * ref_rate], ref_rate) for a, b in windows])
    for row in rows:
        wav, rate = sf.read(wav_dir / row["wav"], dtype="float32")
        row["speaker_cosine"] = float((refs @ vector(wav, rate)).mean())

    summary = {}
    for arm in arms:
        group = [row for row in rows if row["arm"] == arm]
        summary[arm] = {
            "n": len(group),
            "word_error_rate": sum(row["edits"] for row in group)
            / sum(row["words"] for row in group),
            "mean_speaker_cosine": sum(row["speaker_cosine"] for row in group) / len(group),
        }

    info = {
        "summary": summary,
        "base_revision": BASE_REVISION,
        "max_new_tokens": MAX_NEW_TOKENS,
        "seed_start": SEED_START,
        "language": args.language,
        "reference_windows_seconds": windows,
        "asr": {"id": asr_id, "revision": asr_rev},
        "verifier": {"id": verifier_id, "revision": verifier_rev},
    }
    (eval_dir / "summary.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    with (eval_dir / "cases.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))

    write_blind_comparison(eval_dir, wav_dir, prompts, args.adapters[-1].name)


def write_blind_comparison(eval_dir, wav_dir, prompts, candidate):
    """Prepare balanced A/B pairs at a shared level and sample rate."""
    import csv
    from math import gcd

    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    blind = eval_dir / "blind-listening"
    blind.mkdir()
    answer_key = []
    order = ["base"] * (len(prompts) // 2) + [candidate] * (len(prompts) - len(prompts) // 2)
    random.Random(1737).shuffle(order)
    for index, ((prompt_id, text), first) in enumerate(zip(prompts, order), 1):
        pair = {"case": index, "prompt_id": prompt_id, "text": text}
        for slot, arm in zip(
            "AB", [first, "base" if first == candidate else candidate], strict=True
        ):
            audio, rate = sf.read(wav_dir / f"{arm}-{prompt_id}.wav", dtype="float32")
            divisor = gcd(rate, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
            rms = np.sqrt(np.mean(audio**2))
            peak = np.max(np.abs(audio))
            factor = min(0.075 / max(float(rms), 1e-6), 0.97 / max(float(peak), 1e-6))
            sf.write(blind / f"{index:02d}-{slot}.wav", audio * factor, SAMPLE_RATE)
            pair[slot] = arm
        answer_key.append(pair)
    (eval_dir / "blind-answer-key.json").write_text(json.dumps(answer_key, indent=2) + "\n")
    with (blind / "ratings.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case",
                "expected_text",
                "sounds_more_like_me_A_B_tie",
                "more_natural_A_B_tie",
                "content_error_or_notes",
            ]
        )
        writer.writerows([index, text, "", "", ""] for index, (_, text) in enumerate(prompts, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train the Qwen3-TTS talker LoRA in Colab.")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--speaker-ref", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=1)
    train.set_defaults(run=run_training)

    evaluate = commands.add_parser("evaluate", help="Compare Qwen Base and one or more adapters.")
    evaluate.add_argument("--adapters", nargs="+", type=Path, required=True)
    evaluate.add_argument("--speaker-embedding", type=Path, required=True)
    evaluate.add_argument("--verify-ref", type=Path, required=True)
    evaluate.add_argument("--language", choices=("English", "Auto"), default="Auto")
    evaluate.add_argument("--reference-starts", type=int, nargs="+", metavar="SECOND")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.set_defaults(run=run_evaluation)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
