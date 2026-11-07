# ears-metal handoff

State on 2026-11-07: first release `ears-20261107`. Port of `laion/humaneness-ears-base-medium` revision `81850697`
(`medium/`: Whisper Small encoder, 12 layers, width 768, 97.1M parameters, fp32 safetensors, SHA-256
`00f30de0f7d656d2a1e86bdc629673ff8b576532e1263b02bcebdfc2763e54f1`, equal to the Hugging Face LFS id).

## What runs where

| Stage | Where | Notes |
|---|---|---|
| WAV, mono, `resample_poly` | CPU | float32 Kaiser(5) filter as SciPy casts it, double accumulation; 137 dB vs SciPy |
| log-mel | Metal `mel_power`, `mel_out` | torch path of `WhisperFeatureExtractor` (transformers 5.22.2): `torch.stft` centre/reflect, periodic Hann, last frame dropped, filterbank recomputed at load (the config copy is its transpose to 1e-9), log10, max - 8, (x + 4) / 4 |
| conv1, conv2 | Metal `gemm_gelu`, `gemm_gelu_pos` | GEMMs over padded maps with overlapping A rows (lda < K); stride 2 by lda = 2 * 768; mel padded to an even frame count with a zero frame, as upstream |
| 12 layers | Metal | LN -> fused QKV (k bias zero) -> flash attention (scale 0.125 folded, exact) -> out proj + residual -> LN -> fc1 GELU -> fc2 + residual; each layer writes its own fp32 output (kept for the per-layer means and event-local means) |
| pooling | Metal `stats` | layer means (12 x 768); final mean, min, max, two-pass std clamped at 1e-8 |
| frame head | Metal | LN, Linear 768->384 GELU into a 3-row padded map, 7-tap conv as GEMM, `frame_tail` (1x1 conv, 3-tap proposal conv) |
| clip heads, events | CPU, Accelerate fp32 | `LayerMixture` per family, score/timbre/identity/CPS heads, onset peak picking (stable sort, 3-frame suppression, half-to-even rounding of expm1 durations), event-local means in double, 53-way head |

Single clip per GPU pass, one command buffer, barriers between dependent dispatches. Two output slots let `analyze`
run clip i-1's heads while the GPU encodes clip i; a prefetch thread reads clip i+1.

## Parity (24 corpus clips, six shows)

The set lives in `~/works/artifacts/ears-metal/parity-20261107/`: `pick24.txt` (clip paths in
`~/works/scratch/anime-corpus/clips`), `upstream/p*.json` (upstream `inference.py` results, same order),
`native24.jsonl` (this release), `upstream_bench.json`. Re-check:
`build/ears analyze --list pick24.txt > n.jsonl && python3 tools/compare_json.py n.jsonl upstream/p{0..23}.json`.

`tools/compare_json.py` against upstream `inference.py` on CPU fp32:
- burst regions identical 24/24, event spans identical 24/24, top-1 class 155/155;
- standardized scores: max error 3.54e-3, mean 2.7e-4; raw scores max 4.7e-3; CPS max 2.5e-3;
- timbre and identity cosine >= 0.9999998.

Per stage (`ears taps`, clip p0): resample 137 dB, mel 73.9, conv1 69.7, layers 72.9 -> 61.6, final 63.4,
pooled 71.3, scores 71.4, timbre 66.3, identity 67.0, event probabilities 85.3 dB.

Yardsticks from the same clips (`tools/upstream_bench.py`, scores vs CPU fp32): PyTorch MPS fp32 max 1.2e-5;
PyTorch bf16 autocast (the release's CUDA path) max 3.5e-2 and rel-L2 6.0e-3. The native fp16-operand path sits
between them, 10x inside the release's own GPU recipe.

## Speed (M5 Max, under fornace-gpu-lock)

| Run | Per file (24 clips, mean 5.8 s) |
|---|---|
| upstream `Predictor.predict`, CPU 6 threads | 58.1 ms |
| upstream `Predictor.predict`, MPS | 22.5 ms |
| upstream model only, CPU 6 threads / MPS | 55 / 17.6 ms |
| `ears analyze`, single loop | 7.4 ms |
| + parallel resample | 6.4 ms |
| + pipelined slots and prefetch (current) | 3.8 ms |

`ears profile`: 5.15 s clip (257 tokens) encode 3.0 ms, heads 0.6 ms; 12.15 s clip (607 tokens) encode 4.7 ms.
The GPU pass carries about 1.7 ms of fixed dispatch cost at these sizes.

## Next

- Pack several short clips into one GPU pass (segment table for attention and pooling, per-segment front, gap rows
  zeroed before the frame convolution). Expected about 2x on 5 s clips, where the pass is dispatch-bound.
- If a closer fp32 match is ever needed: split-fp16 GEMMs (hi/lo operands, three products) on the encoder.
