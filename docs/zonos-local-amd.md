# Local ZONOS3-Mini on AMD

Use the upstream Voice Studio with the ggml Vulkan server. It already supports
recording, speaker embedding import and export, voice controls, and script takes.
Start with a local profile library and add long recording intake and long script
export to that interface. [Studio guide][studio] · [Vulkan server guide][ggml]

## Hardware check

The Radeon 780M ran the ZONOS3-Mini post-training quantized backbone
(`backbone-ptq.gguf`, Q4 experts and Q8 mixers) and compact decoder
(`zac-keep2.gguf`) on Vulkan. The generation benchmark includes process startup,
model load, sequential synthesis, WAV writes, and joining the parts. It uses a
saved embedding and the same script and seeds on each repeat.

| Script | Output audio | Elapsed across two runs |
| --- | ---: | ---: |
| Two paragraphs | 53.8 s | 8.3 to 8.4 s |
| Four paragraphs | 108.5 s | 16.5 to 17.9 s |

This puts an estimate for 60 seconds of generated speech near 9 to 10 seconds
and 120 seconds near 18 to 20 seconds at the tested rate. Time depends on the
script, delivery controls, and runtime settings. Each paragraph reached the
model's end token. The benchmark records the actual duration.

On the four-paragraph take, Whisper flagged three substitutions and one
deletion across 354 words (1.1% WER). This checks intelligibility on that
script. A paired run with a higher precision backbone and the same decoder
would measure the effect of quantization on fidelity.

```bash
python scripts/benchmark_zonos_vulkan.py \
  --cli /path/to/zonos3-cli \
  --backbone /path/to/models/backbone-ptq.gguf \
  --embedding /path/to/voice.npy \
  --output /path/to/new-benchmark-directory --repeats 2
```

Keep the decoder next to the backbone. The benchmark writes WAVs, per-part CLI
logs, and `timings.json` under the output directory.

## Create and use a profile

Load an existing ZONOS3-Mini float32 `[192]` embedding to synthesize
immediately. For a new profile, decode the upload locally and select clear,
single-speaker audio. Let the user preview and replace the selection. Save
the embedding, profile label, encoder version, and the selected clip interval.
Store delivery settings separately so one voice can have several presets.

Zonos Lite accepts 2 to 30 seconds per reference. The native MECT-B2 encoder
accepts up to the first 60 seconds of a file. On the 780M, cold CLI enrollment
took 1.4 seconds for a 20-second input and 3.9 seconds for a 60-second input.
A two-minute file with the same first minute produced an identical embedding
in 3.9 seconds. These were single timing runs on generated test audio.
For a two-minute upload, search the whole file for clean excerpts and use the
best one. Comparing short reference previews gives the user a way to pick
what sounds most like them. [GGML speaker encoder][speaker] · [Studio guide][studio]

Use the upstream `/v2/speakers` routes for session registration and
`/v2/generate` for speech. Keep the saved embedding on disk and register it
again when the server session changes. For larger scripts, send one paragraph
at a time and join the WAVs. Check for an early stop or a generation limit
before presenting a complete export. [Server API][api]

## Controls and packaging

Load `steer.gguf` and read `/v2/controls` at startup. Show only controls the
backend reports. Start with delivery presets and an advanced panel for arousal,
valence, tempo, and speaker guidance. Save the preset and seed alongside the
script. The server also supports speaking-rate, loudness, and bandwidth
conditioning. Some controls depend on embedding mode or batch capacity.
[Controls guide][features] · [Vulkan server guide][ggml]

Publish a Linux launcher and the app source on GitHub. Use the upstream
server and Studio instead of carrying a separate inference implementation.
Pin the model downloads and keep profiles, uploads, and exports in local
storage. Review the upstream code and model licenses when packaging.
[Upstream source][source] · [Model files][weights]

[source]: https://github.com/Zyphra/ZONOS3-Mini
[studio]: https://github.com/Zyphra/ZONOS3-Mini/blob/main/studio/README.md
[ggml]: https://github.com/Zyphra/ZONOS3-Mini/blob/main/servers/ggml/README.md
[speaker]: https://github.com/Zyphra/ZONOS3-Mini/blob/a50e14117d99181ba7f28047b451ba03ba1a09a9/servers/ggml/src/spk-encoder-cli.cpp
[api]: https://github.com/Zyphra/ZONOS3-Mini/blob/main/servers/api/openapi.yaml
[features]: https://github.com/Zyphra/ZONOS3-Mini/blob/main/docs/features.md
[weights]: https://huggingface.co/Zyphra/ZONOS3-Mini/tree/main/gguf
