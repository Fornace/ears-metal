#!/usr/bin/env python3
"""Time the upstream PyTorch release on the same clips, and measure how far its own reduced-precision path moves
the outputs (the yardstick for native parity).

  python -I tools/upstream_bench.py UPSTREAM_DIR OUT.json CLIP.wav [CLIP.wav ...]

Per configuration: cpu fp32 (the release's CPU path), cpu with bf16 autocast (what the release runs on CUDA),
mps fp32. Reports seconds per clip (median of 3 passes after a warm-up) and, against cpu fp32, the max abs and
rel-L2 error of the standardized scores.
"""
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

up, out_path, clips = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
sys.path.insert(0, str(up))
from inference import Predictor, read_audio  # noqa: E402

feats = []
p0 = Predictor(up, 'medium', 'cpu', threads=1)
for c in clips:
    wave, _ = read_audio(c)
    f = p0.extractor([wave], sampling_rate=16000, padding='longest', truncation=True, max_length=480000,
                     return_attention_mask=True, return_tensors='np')
    mel, mask = f['input_features'].astype(np.float32), f['attention_mask'].astype(np.int64)
    if mel.shape[-1] % 2:
        mel, mask = np.pad(mel, ((0, 0), (0, 0), (0, 1))), np.pad(mask, ((0, 0), (0, 1)))
    feats.append((torch.from_numpy(mel), torch.from_numpy(mask)))


def run(device, autocast, threads):
    torch.set_num_threads(threads)
    m = p0.model.to(device)
    scores, times = [], []
    ctx = (lambda: torch.autocast('cpu', dtype=torch.bfloat16)) if autocast else nullcontext
    for rep in range(4):
        t0 = time.perf_counter()
        res = []
        for mel, mask in feats:
            with torch.inference_mode(), ctx():
                o = m(mel.to(device), mask.to(device), predict_events=True, event_threshold=.5, max_pred_events=32)
                res.append(o['scores'][0].float().cpu().numpy())
        if device == 'mps':
            torch.mps.synchronize()
        if rep:
            times.append((time.perf_counter() - t0) / len(feats))
        scores = res
    m.to('cpu')
    return statistics.median(times), scores


report = {}
ref = None
for name, dev, ac, th in (('cpu_fp32_6t', 'cpu', False, 6), ('cpu_fp32_all', 'cpu', False, torch.get_num_threads() or 8),
                          ('cpu_bf16_autocast', 'cpu', True, 6), ('mps_fp32', 'mps', False, 1)):
    if dev == 'mps' and not torch.backends.mps.is_available():
        continue
    t, s = run(dev, ac, th)
    if ref is None:
        ref = s
    err = [np.abs(a - b).max() for a, b in zip(s, ref)]
    rel = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(s, ref)]
    report[name] = {'s_per_clip': t, 'scores_max_abs_vs_cpu_fp32': float(max(err)), 'scores_rel_l2_vs_cpu_fp32': float(max(rel))}
    print(name, report[name], flush=True)
report['clips'] = clips
report['torch'] = torch.__version__
Path(out_path).write_text(json.dumps(report, indent=1))
