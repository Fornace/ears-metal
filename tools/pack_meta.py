#!/usr/bin/env python3
"""Pack the upstream JSON tables the binary needs into one safetensors file (no JSON parser at runtime).

  python3 -I tools/pack_meta.py UPSTREAM_DIR OUT.safetensors

mel_filters [80, 201] is the matrix WhisperFeatureExtractor builds at load (float64 -> float32, as its torch path
casts it); the copy in preprocessor_config.json is its transpose to 1e-9;
score/display statistics from training_normalization.json and display_normalization.json; score and class names
as newline-joined UTF-8 (U8 tensors). Null display statistics become NaN and print as null.
"""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

up, out = Path(sys.argv[1]), sys.argv[2]
pre = json.loads((up / 'medium' / 'preprocessor_config.json').read_text())
norm = json.loads((up / 'training_normalization.json').read_text())
disp = json.loads((up / 'display_normalization.json').read_text())
classes = json.loads((up / 'classes.json').read_text())['names']
names = norm['score_names']
assert names == [t['name'] for t in disp['targets']], 'display and training target orders differ'
assert (pre['n_fft'], pre['hop_length'], pre['feature_size'], pre['sampling_rate']) == (400, 160, 80, 16000)


def stat(t, key):
    v = t[key]
    return np.nan if v is None or (key == 'std' and v == 0) else v


f32 = lambda x: np.ascontiguousarray(np.asarray(x, dtype=np.float32))
f64 = lambda x: np.ascontiguousarray(np.asarray(x, dtype=np.float64))  # decoding runs in float64, as upstream
u8 = lambda xs: np.frombuffer('\n'.join(xs).encode('utf-8'), dtype=np.uint8).copy()
from transformers import WhisperFeatureExtractor  # noqa: E402
mel = WhisperFeatureExtractor.from_pretrained(up / 'medium', local_files_only=True).mel_filters.astype(np.float32)  # [201, 80]
tensors = {
    'mel_filters': f32(mel.T),                                # [80, 201]
    'score_mean': f64(norm['score_mean']), 'score_std': f64(norm['score_std']),
    'display_median': f64([stat(t, 'median') for t in disp['targets']]),
    'display_std': f64([stat(t, 'std') for t in disp['targets']]),
    'cps_norm': f64([norm['cps_mean'], norm['cps_std']]),
    'score_names': u8(names), 'class_names': u8(classes),
}
assert tensors['mel_filters'].shape == (80, 201), tensors['mel_filters'].shape
save_file(tensors, out, metadata={'source': 'laion/humaneness-ears-base-medium', 'scores': str(len(names)),
                                  'classes': str(len(classes))})
print(out, {k: v.shape for k, v in tensors.items()})
