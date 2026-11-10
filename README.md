# ears-metal

**Voice understanding on Apple Silicon, native C++20 + Metal 4.1.** `ears` runs LAION's Humaneness Ears Medium (a
Whisper Small encoder with multitask heads) as one binary with no Python. One pass per clip returns:

- **Voice quality:** AudioBox Aesthetics (production quality, production complexity, content enjoyment and usefulness),
  DNSMOS (signal, background, overall, P.808), background noise and recording quality.
- **Emotion and delivery:** 40 emotion intensities, 57 voice, register and style dimensions, arousal and valence,
  genuineness.
- **Vocal bursts:** 53 classes including laughter, breath, six kinds of sigh, crying and sobs, as 20 ms occupancy and
  as timed events with their top 3 classes.
- **Speaker:** a 128-d timbre vector and a 250-d speaker vector, plus speaking rate in characters per second.

Results on an M5 Max:

- **15x faster than the PyTorch release on the same Mac:** 3.8 ms per 5 s clip end to end (decode, resample, log-mel,
  model, JSON), against 58 ms for the official code on CPU and 22.5 ms on MPS. A 4,800-clip corpus in about 20 s.
- **Same answers as the reference:** on 24 corpus clips across six shows, identical burst regions and event spans, the
  same top class on all 155 events, speaker vectors at cosine 0.9999998 or higher, and the 192 scores within 0.0035
  standardized units of PyTorch fp32 (mean 0.0003).
- **Drop-in output:** one JSON object per clip with the keys of the release's `inference.py`.
- **Simple to deploy:** one binary, one metallib, the release weights byte-identical, and a 73 KB metadata file.

Use it to score and filter voice data for TTS and ASR training, find laughs and breaths, label emotion and delivery,
group speakers by voice, and check recording quality before or after cleaning with
[melband-metal](https://github.com/Fornace/melband-metal) and [reuse-metal](https://github.com/Fornace/reuse-metal).

## Install

On a Fornace Mac, through the model registry (binary, metallib and weights, BLAKE3-verified):

```bash
cd ~/works/repos/fornace-models && ./install.sh ears
~/Models/ears-current/bin/ears analyze clip.wav
```

From source (macOS 27+, Xcode 27, Apple Silicon):

```bash
make
R=https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/ears-20261107/models
mkdir -p models && curl -L -o models/model.safetensors $R/model.safetensors \
  && curl -L -o models/ears-meta.safetensors $R/ears-meta.safetensors
build/ears analyze clip.wav
```

## Use

```bash
ears analyze IN.wav [IN2.wav ...] [--list FILES.txt] [--event-threshold 0.5] [--frame-threshold 0.5]
                    [--max-events 32] [--include-frame-probabilities] [--weights W] [--meta M]
```

- **Input:** WAV, 0.1 to 30 s, any sample rate, PCM 16/24/32-bit or float. Channels are averaged and the audio is
  resampled to 16 kHz exactly as the release does (`scipy.signal.resample_poly`).
- **Output:** one JSON line per file on stdout, in input order: `scores_raw`, `scores_training_z`, `scores_z` (192
  named scores), `characters_per_second`, `estimated_burst_count`, `orange_timbre_128d`, `orange_identity_250d`,
  `binary_burst_regions`, `burst_event_proposals` (start, end, onset probability, top 3 classes), plus `file`.
  A file that cannot be read gets `{"file": ..., "error": ...}` and the run continues.
- **Many files:** pass them all in one call or with `--list`. The weights load once; reading, GPU and CPU work overlap.
- **Weights lookup:** `--weights`, then `$EARS_WEIGHTS`, then `../models/model.safetensors` next to the binary, then
  `~/Models/ears-current/models/model.safetensors`; `ears-meta.safetensors` is read from the same folder.

Score names follow the release: `audiobox:PQ`, `dnsmos:OVRL`, `eiv_extra:Background_Noise`, `emo_Amusement`,
`vn_RCQL_reg` and so on. For corpus labels, rank each score within your own clips: `scores_z` is relative to the
model's training audio.

```bash
ears analyze --list clips.txt > ears.jsonl
jq -r '[.file, .scores_raw["audiobox:PQ"], .scores_raw["dnsmos:BAK_raw"]] | @tsv' ears.jsonl | sort -k2 -n | head
```

## How it works

- **Audio front (CPU):** WAV decode, channel average, `resample_poly` with the same float32 Kaiser filter and
  alignment as SciPy (137 dB against it), parallel across output blocks.
- **Log-mel (Metal):** reflect-padded 400-point frames, periodic Hann, an exact 201-bin DFT, the release's own 80-band
  filterbank, log10, clip to max - 8, scale; identical to the transformers torch path.
- **Encoder (Metal 4.1):** the two Whisper convolutions run as GEMMs over padded row-major maps, then 12 pre-norm
  transformer layers: `matmul2d` cooperative-tensor GEMMs with fused bias, GELU, position and residual epilogues, and a
  flash-attention kernel (12 heads of 64). fp16 operands, fp32 accumulation, fp32 residual stream and statistics.
- **Pooling and frame head (Metal):** per-layer means, final mean, min, max and std; the frame head's 7-tap convolution
  as a GEMM; occupancy, onset and duration logits per 20 ms frame.
- **Clip heads (CPU, fp32 through Accelerate):** the layer-mixture routes, the 192-score head, timbre, speaker and
  speaking-rate heads, event proposals and the 53-class event head, in the release's arithmetic.
- **Pipeline:** clip i+1 is read and resampled while the GPU encodes clip i and the CPU finishes clip i-1, through two
  output slots on one `MTL4CommandQueue`.

## Verify

```bash
P=path/to/python-with-torch-transformers   # e.g. the release's requirements.txt
$P -I tools/ears_reference.py UPSTREAM_DIR clip.wav taps.safetensors ref.json   # PyTorch fp32 taps + upstream JSON
build/ears taps taps.safetensors clip.wav     # SNR per stage: resample, mel, convs, 12 layers, pooling, heads, events
build/ears analyze clip.wav > native.jsonl && python3 tools/compare_json.py native.jsonl ref.json
build/ears profile taps.safetensors           # encode and head timings, GPU time per kernel
$P -I tools/upstream_bench.py UPSTREAM_DIR bench.json clip1.wav clip2.wav ...   # PyTorch CPU / MPS timings
```

## Files

| Path | What |
|---|---|
| `kernels/ears.metal` | all kernels (MSL 4.1) |
| `src/ears.cpp` | weight packing, the encoder dispatch sequence, the CPU heads and event decoding |
| `src/audio.cpp` | WAV to mono 16 kHz, `resample_poly` |
| `src/main.cpp` | CLI, JSON, the pipelined batch loop, parity and profile commands |
| `src/gpu.cpp` | Metal 4 host: MTL4 queue, residency set, argument table, parameter ring, split `commit()` and `wait()` |
| `host/` | shared host files, git subtree of `Fornace/metal-audio-host`: mmap safetensors and WAV I/O (its `gpu` is not built here) |
| `tools/pack_meta.py` | builds `ears-meta.safetensors` (filterbank, score statistics, names) from the release |
| `tools/ears_reference.py`, `tools/compare_json.py`, `tools/upstream_bench.py` | reference taps, JSON comparison, PyTorch timings |
| `third_party/metal-cpp` | Apple metal-cpp (macOS 27.0.1), Apache-2.0 |

## The family

Four native Metal 4.1 speech tools, installed the same way and covered by one team skill, `fornace-speech`.

| Tool | Does | Repo | Install |
|---|---|---|---|
| kim-vocals (`melband`) | vocals and dialogue out of a mix | [melband-metal](https://github.com/Fornace/melband-metal) | `./install.sh kim-vocals` |
| reuse-laughter (`reuse`) | speech restoration that keeps laughs and breaths | [reuse-metal](https://github.com/Fornace/reuse-metal) | `./install.sh reuse-laughter` |
| orukeet | transcription with word times, SRT and VTT, diarization, VAD | [orukeet-metal](https://github.com/Fornace/orukeet-metal) | `./install.sh orukeet` |
| ears (`ears`) | voice quality, emotion, vocal bursts, speaker vectors | [ears-metal](https://github.com/Fornace/ears-metal) | `./install.sh ears` |

## Weights and credit

[`ears-20261107`](https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/ears-20261107/release.json) on Cloudflare R2:
`model.safetensors` is byte-identical to `laion/humaneness-ears-base-medium` at revision `81850697` (`medium/`), by
Christoph Schuhmann and LAION, CC BY 4.0. This project converts it to fp16 GPU layouts at load and runs it natively;
`ears-meta.safetensors` repackages the release's filterbank, normalisation tables and names. Whisper's original code
and weights are MIT.
