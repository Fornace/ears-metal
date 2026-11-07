#!/usr/bin/env python3
"""Compare `ears analyze` JSONL against upstream inference.py results for the same clips.

  python3 tools/compare_json.py NATIVE.jsonl REF0.json [REF1.json ...]   (refs in the same order as the JSONL lines)

Per clip: worst error of the standardized scores (scores_training_z), raw scores and CPS; cosine of the speaker
vectors; whether burst regions and event spans are identical; agreement of each event's top class.
"""
import json
import sys

import numpy as np

native = [json.loads(line) for line in open(sys.argv[1])]
refs = [json.load(open(p)) for p in sys.argv[2:]]
assert len(native) == len(refs), (len(native), len(refs))
rows = []
for nat, ref in zip(native, refs):
    keys = list(ref['scores_raw'])
    z = np.abs(np.array([nat['scores_training_z'][k] - ref['scores_training_z'][k] for k in keys]))
    raw = np.abs(np.array([nat['scores_raw'][k] - ref['scores_raw'][k] for k in keys]))
    cos = lambda a, b: float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))
    span = lambda e: (round(e['start_s'], 3), round(e['end_s'], 3))
    ev_same = [span(e) for e in nat['burst_event_proposals']] == [span(e) for e in ref['burst_event_proposals']]
    top = [a['top3_classes'][0]['label'] == b['top3_classes'][0]['label']
           for a, b in zip(nat['burst_event_proposals'], ref['burst_event_proposals'])] if ev_same else []
    rows.append({'file': nat['file'].rsplit('/', 1)[-1], 'z_max': z.max(), 'z_mean': z.mean(), 'raw_max': raw.max(),
                 'cps': abs(nat['characters_per_second'] - ref['characters_per_second']),
                 'timbre_cos': cos(nat['orange_timbre_128d'], ref['orange_timbre_128d']),
                 'identity_cos': cos(nat['orange_identity_250d'], ref['orange_identity_250d']),
                 'regions': nat['binary_burst_regions'] == ref['binary_burst_regions'], 'events': ev_same,
                 'n_events': len(ref['burst_event_proposals']), 'top1': f'{sum(top)}/{len(top)}' if ev_same else '-'})
for r in rows:
    print(f"{r['file'][:44]:44s} z max {r['z_max']:.2e} mean {r['z_mean']:.1e}  raw max {r['raw_max']:.2e}  cps {r['cps']:.1e}  "
          f"cos t {r['timbre_cos']:.7f} i {r['identity_cos']:.7f}  regions {'=' if r['regions'] else 'DIFF'}  "
          f"events {r['n_events']:2d} {'=' if r['events'] else 'DIFF'} top1 {r['top1']}")
print(f"clips {len(rows)}: standardized-score error max {max(r['z_max'] for r in rows):.2e}, mean {np.mean([r['z_mean'] for r in rows]):.1e}; "
      f"raw max {max(r['raw_max'] for r in rows):.2e}; cps max {max(r['cps'] for r in rows):.1e}; "
      f"min cosine timbre {min(r['timbre_cos'] for r in rows):.7f} identity {min(r['identity_cos'] for r in rows):.7f}; "
      f"regions identical {sum(r['regions'] for r in rows)}/{len(rows)}; event spans identical {sum(r['events'] for r in rows)}/{len(rows)}")
