"""Figure 3: partners within the 70 m communication range, per frame, on the V2X-Real validation split.

Geometry only (yaml poses), CPU. For every frame the ego is the lowest-id vehicle (roadside units
have negative ids and infra: true). Every other agent whose LiDAR pose lies within 70 m (2D) of
the ego counts as a partner.

Expected output on lidar128/val (717 frames):
  agents in range (ego included): {1: 195, 2: 239, 3: 113, 4: 170}
  -> partners 0: 27.2%, 1: 33.3%, 2: 15.8%, 3: 23.7%; frames with a roadside unit in range: 43.0%

Usage: python scripts/v2xreal_data/partner_histogram.py --data_dir "$DATA_ROOT/v2x-real/lidar128/val"
"""
import argparse
import collections
import glob
import math
import os

import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument('--data_dir', required=True)
ap.add_argument('--comm_range', type=float, default=70.0)
opt = ap.parse_args()
ROOT, COMM = opt.data_dir, opt.comm_range

cavcnt = collections.Counter(); infra_in = 0; tot = 0; n_agents = []
for sc in sorted(os.listdir(ROOT)):
    scd = os.path.join(ROOT, sc)
    ags = [a for a in os.listdir(scd) if os.path.isdir(os.path.join(scd, a))]
    frames = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(scd, ags[0], '*.yaml')))
    for fr in frames:
        poses, infra = {}, {}
        for a in ags:
            yf = os.path.join(scd, a, fr + '.yaml')
            if not os.path.exists(yf): continue
            y = yaml.safe_load(open(yf)); poses[a] = y['lidar_pose']; infra[a] = bool(y.get('infra', False))
        vehs = [a for a in poses if not infra[a]]
        if not vehs: continue
        ego = sorted(vehs, key=lambda x: int(x))[0]; ex, ey = poses[ego][0], poses[ego][1]
        inrange = [a for a in poses if a != ego and math.hypot(poses[a][0] - ex, poses[a][1] - ey) <= COMM]
        tot += 1; cavcnt[1 + len(inrange)] += 1; infra_in += int(any(infra[a] for a in inrange))
        n_agents.append(1 + len(inrange))

print('frames:', tot)
print(f'agents within comm_range={COMM:g} m (ego included):', dict(sorted(cavcnt.items())))
for k, v in sorted(cavcnt.items()):
    print(f'  partners={k - 1}: {v} frames ({100 * v / tot:.1f}%)')
print(f'frames with >= 1 partner: {100 * sum(v for k, v in cavcnt.items() if k > 1) / tot:.1f}%')
print(f'frames with a roadside unit in range: {100 * infra_in / tot:.1f}%')
print(f'mean agents in range: {np.mean(n_agents):.2f}')
