# Fine-tune and evaluate a Qwen3-TTS voice

Run the voice lab in a Google Colab GPU runtime. It trains a LoRA adapter on
paired recordings and transcripts, then compares the adapter with Qwen Base
using new sentences and a fixed speaker embedding.

## Train on your recordings

1. In Colab, select an L4 under **Runtime > Change runtime type**. Run these
   commands in a code cell.

   ```python
   %pip install qwen-tts==0.1.1 peft==0.18.1 jiwer==4.0.0
   !git clone https://github.com/jayshah5696/finetuning-labs.git /content/finetuning-labs
   ```

2. Upload your training files to a private Colab session. Make a
   `metadata.jsonl` with one line per recording. `file_name` resolves relative
   to the manifest. Put the measured clip length in `duration_seconds`.

   ```json
   {"file_name":"audio/clip-1.flac","text":"Read the words actually spoken.","duration_seconds":2.8}
   ```

3. Choose a clear speaker reference and keep a take from another recording
   session for evaluation. Put the held-out take outside the training manifest
   and use it for `--verify-ref` below.
4. Run one epoch. The output path must be new.

   ```bash
   %%bash
   cd /content/finetuning-labs
   python scripts/voice_lab.py train \
     --manifest /content/voice-data/metadata.jsonl \
     --speaker-ref /content/voice-data/speaker.wav \
     --output /content/qwen-voice-run
   ```

   `epoch-1/` contains the adapter, `speaker.safetensors`, and the training
   loss and sample count in `training_metrics.json`.

## Compare Base and the adapter

Run this cell with the held-out take. It needs at least 12 seconds of speech.
The evaluator uses up to four 12-second excerpts. Set `--reference-starts`
to choose their starting seconds.

```bash
%%bash
cd /content/finetuning-labs
python scripts/voice_lab.py evaluate \
  --adapters /content/qwen-voice-run/epoch-1 \
  --speaker-embedding /content/qwen-voice-run/epoch-1/speaker.safetensors \
  --verify-ref /content/voice-eval/held-out.wav \
  --output /content/qwen-voice-eval
```

Pass more adapter directories to compare several checkpoints. Give each
directory a distinct name. Every variant uses the same text, seed, speaker
embedding, and decoding settings. The evaluator writes all scores to
`cases.csv` and `summary.json`. The listening set pairs Base with the last
adapter on the list.

Evaluation defaults to `--language Auto` to match the training prefix.
Use `--language English` to reproduce the original evaluation. English
adds a language token and moves the speaker embedding. In a paired
Colab run, Auto reduced the 279-recording adapter's word error rate from
64.5% to 15.5% and removed its two generation-cap hits. Qwen Base scored
0.9% with English. The 280-recording adapter still hit the cap twice in Auto.

The original trainer shifted codec labels before Qwen's causal loss
shifted them again. It also passed the current frame's hidden state to the
residual predictor, whose loss shifted labels across codebook heads.
The current recipe lets the main loss shift full labels once, uses the
previous hidden state, and aligns each residual label with its codebook
head. Start a fresh run from Base to evaluate these fixes. The earlier
adapter weights still reflect the original objective.

Fill in `blind-listening/ratings.csv` before opening `blind-answer-key.json`.
Rate voice likeness and natural delivery independently. Use the Whisper
transcripts in `cases.csv` to find skipped, repeated, or changed words. ASR
can make its own mistakes, so confirm flags by listening. WavLM cosine
similarity measures how close the clips are in a speaker verification model.
Your listening ratings tell you how close they sound to you.

## Follow the code

- `encode_recordings` turns training audio into the codes that Qwen's talker
  predicts. `batch_loss` compares predicted codes with the recorded ones.
- `run_training` computes one speaker embedding and learns LoRA updates in
  the last eight talker layers. The training loss measures code prediction
  on the training batch. It gives no direct measure of how the trained
  adapter will sound on a new sentence.
- `render_arm` gives Base and every adapter the same speaker embedding. It
  puts that embedding into Qwen's custom voice slot and merges the adapter
  into the talker for inference. This checks what the weight changes do
  under the same inference conditions.

ZONOS3-Mini uses a speaker embedding too. The pretrained ZONOS weights use
that embedding during generation. The Qwen experiment also changed talker
weights, which can change pronunciation, timing, and when the model stops.
A weaker checkpoint tells you those changes hurt this test. To explain why,
inspect the clips with errors and rerun with clean transcripts, a fresh
holdout, and earlier checkpoints.
