#!/usr/bin/env python3
"""PyTorch fp32 reference for the native port: run the upstream Humaneness Ears code on one clip and save every
stage as safetensors taps, plus the upstream JSON result.

  python -I tools/ears_reference.py UPSTREAM_DIR IN.wav TAPS.safetensors [RESULT.json]

UPSTREAM_DIR holds the upstream release (model.py, inference.py, *.json, medium/). Runs on CPU in fp32, as the
release's own CPU path does.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import save_file

up, wav, taps_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
result_path = sys.argv[4] if len(sys.argv) > 4 else None
sys.path.insert(0, str(up))
from inference import Predictor, read_audio  # noqa: E402

torch.manual_seed(0)
p = Predictor(up, 'medium', 'cpu', threads=8)
m, enc = p.model, p.model.encoder

taps = {}
hooks = [enc.conv1.register_forward_hook(lambda mod, i, o: taps.__setitem__('conv1', F.gelu(o)[0].T.contiguous())),
         enc.conv2.register_forward_hook(lambda mod, i, o: taps.__setitem__('conv2', F.gelu(o)[0].T.contiguous())),
         enc.layer_norm.register_forward_hook(lambda mod, i, o: taps.__setitem__('final', o[0].float()))]
for li, layer in enumerate(enc.layers):
    hooks.append(layer.register_forward_hook(lambda mod, i, o, li=li: taps.__setitem__(f'layer{li}', (o[0] if isinstance(o, tuple) else o)[0])))

wave, duration = read_audio(wav)
features = p.extractor([wave], sampling_rate=16000, padding='longest', truncation=True, max_length=480000,
                       return_attention_mask=True, return_tensors='np')
mel = features['input_features'].astype(np.float32)
mask = features['attention_mask'].astype(np.int64)
if mel.shape[-1] % 2:
    mel = np.pad(mel, ((0, 0), (0, 0), (0, 1)))
    mask = np.pad(mask, ((0, 0), (0, 1)))
with torch.inference_mode():
    out = m(torch.from_numpy(mel), torch.from_numpy(mask), predict_events=True, event_threshold=.5, max_pred_events=32)

h = taps['final']
n = h.shape[0]
mean = h.mean(0)
pooled = torch.cat((mean, h.amin(0), h.amax(0), ((h - mean).square().mean(0)).clamp_min(1e-8).sqrt()))
layer_means = torch.stack([taps[f'layer{i}'].float().mean(0) for i in range(len(enc.layers))])

arr = lambda t: np.ascontiguousarray(t.detach().float().cpu().numpy())
save = {'wave16k': wave.astype(np.float32), 'mel': np.ascontiguousarray(mel[0].T), 'mel_mask': mask[0].astype(np.int32),
        'pooled': arr(pooled), 'layer_means': arr(layer_means),
        'scores': arr(out['scores'][0]), 'timbre': arr(out['timbre'][0]), 'identity': arr(out['identity'][0]),
        'cps': arr(out['cps']), 'frame': arr(out['frame'][0]), 'onset': arr(out['onset'][0]),
        'log_duration': arr(out['log_duration'][0]),
        'event_starts': out['predicted_event_starts'][0].numpy().astype(np.int32),
        'event_ends': out['predicted_event_ends'][0].numpy().astype(np.int32),
        'event_valid': out['predicted_event_valid'][0].numpy().astype(np.int32),
        'event_class': arr(out['event_class'][0])}
for k, v in taps.items():
    save[k] = arr(v)
save_file(save, taps_path, metadata={'source': wav, 'duration_s': repr(duration), 'tokens': str(n)})
for hk in hooks:
    hk.remove()
if result_path:
    Path(result_path).write_text(json.dumps(p.predict(wav), indent=1, allow_nan=False))
print(f'{wav}: {duration:.3f} s, mel {mel.shape[-1]} frames, {n} tokens, '
      f'{int(save["event_valid"].sum())} events -> {taps_path}')
