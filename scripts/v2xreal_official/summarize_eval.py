"""Figure 2: class-mean AP of the retrained baselines on the official V2X-Real protocol.

Reads eval.yaml files written by the official V2X-Real inference tool
(opencood/tools/inference.py) and prints per-class AP and class-mean AP (vehicle, pedestrian,
truck) at IoU 0.3 / 0.5 / 0.7.

Usage:
  python scripts/v2xreal_official/summarize_eval.py <run dir or eval.yaml> [...]
  python scripts/v2xreal_official/summarize_eval.py results/v2x-real_official/*_ap.yaml
Expected mAP@0.5: V2X-ViT run 1 40.3, run 2 39.0, F-Cooper 37.0, Attention fusion 36.9, Late fusion 21.0
"""
import os
import sys

import yaml

for arg in sys.argv[1:]:
    p = os.path.join(arg, 'eval.yaml') if os.path.isdir(arg) else arg
    y = yaml.safe_load(open(p))
    classes = [c for c in y if isinstance(y[c], dict)]
    row = []
    for th in (0.3, 0.5, 0.7):
        aps = {c: y[c][th]['ap'] for c in classes if th in y[c]}
        row.append((th, 100 * sum(aps.values()) / len(aps), aps))
    per = ', '.join(f'{c} {100 * v:.1f}' for c, v in row[1][2].items())
    print(f'{os.path.basename(os.path.dirname(p)) or p}: mAP@0.3={row[0][1]:.1f}  mAP@0.5={row[1][1]:.1f}  '
          f'mAP@0.7={row[2][1]:.1f}   (AP@0.5 per class: {per})   [{p}]')
