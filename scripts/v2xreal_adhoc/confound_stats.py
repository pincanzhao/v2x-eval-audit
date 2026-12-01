"""Section 5.2: why the partner-poor / partner-rich comparison is confounded (yaml only, CPU).

For every frame (ego = lowest-id vehicle) that has a roadside unit within 70 m, the frame is
partner-poor if no other vehicle is within 70 m, partner-rich otherwise (same rule as
stratified_gain.py, but computed from the clean ground-truth poses in the yaml files).
Reported per stratum: number of frames, median number of GT objects inside the 76.8 m window,
median (over frames) of the per-frame MEAN object distance, median (over frames) of the per-frame
share of objects beyond 50 m, class mix, and the per-scenario stratum counts.

The paper's "41.9 m vs 29.7 m" and "37% vs 11% beyond 50 m" are these medians on the validation split.

Usage: python scripts/v2xreal_adhoc/confound_stats.py --data_dir "$DATA_ROOT/v2x-real/lidar128/val"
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

stats = {'sparse': collections.defaultdict(list), 'dense': collections.defaultdict(list)}
scen_comp = collections.defaultdict(lambda: {'sparse': 0, 'dense': 0})
cls_mix = {'sparse': collections.Counter(), 'dense': collections.Counter()}
for sc in sorted(os.listdir(ROOT)):
    scd = os.path.join(ROOT, sc)
    ags = [a for a in os.listdir(scd) if os.path.isdir(os.path.join(scd, a))]
    frames = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(scd, ags[0], '*.yaml')))
    for fr in frames:
        metas = {}
        for a in ags:
            yf = os.path.join(scd, a, fr + '.yaml')
            if os.path.exists(yf):
                metas[a] = yaml.safe_load(open(yf))
        vehs = [a for a in metas if not bool(metas[a].get('infra', False))]
        infras = [a for a in metas if bool(metas[a].get('infra', False))]
        if not vehs: continue
        ego = sorted(vehs, key=lambda x: int(x))[0]
        ex, ey = metas[ego]['lidar_pose'][0], metas[ego]['lidar_pose'][1]

        def inr(a):
            return math.hypot(metas[a]['lidar_pose'][0] - ex, metas[a]['lidar_pose'][1] - ey) <= COMM
        veh_coop = [a for a in vehs if a != ego and inr(a)]
        infra_in = [a for a in infras if inr(a)]
        if not infra_in: continue
        st = 'sparse' if len(veh_coop) == 0 else 'dense'
        objs = metas[ego].get('vehicles', {}) or {}
        rng = []
        for oid, ob in objs.items():
            dx = ob['location'][0] - ex; dy = ob['location'][1] - ey
            if abs(dx) < 76.8 and abs(dy) < 76.8:
                rng.append(math.hypot(dx, dy))
                cls_mix[st][ob.get('obj_type', '?')] += 1
        stats[st]['n_gt'].append(len(rng))
        if rng:
            stats[st]['mean_range'].append(float(np.mean(rng)))
            stats[st]['frac_far50'].append(float(np.mean(np.array(rng) > 50)))
        scen_comp[sc][st] += 1

print('stratum |  N  | GT/frame (med) | mean obj range (med) | frac obj >50m (med)')
for st in ('sparse', 'dense'):
    s = stats[st]
    print(f'{st:7s} | {len(s["n_gt"]):3d} | {np.median(s["n_gt"]):14.1f} | {np.median(s["mean_range"]):20.1f} | '
          f'{np.median(s["frac_far50"]):19.2f}')
print('\nclass mix (top 5):')
for st in ('sparse', 'dense'):
    tot = sum(cls_mix[st].values())
    print(f'  {st}: ' + ', '.join(f'{k}:{100 * v / tot:.0f}%' for k, v in cls_mix[st].most_common(5)))
print('\nscenario composition (sparse/dense frames per scenario):')
for sc, d in scen_comp.items():
    print(f'  {sc}: sparse={d["sparse"]:3d} dense={d["dense"]:3d}')
both = [sc for sc, d in scen_comp.items() if d['sparse'] >= 10 and d['dense'] >= 10]
print(f'\nscenarios with >= 10 frames in BOTH strata: {len(both)} -> {both}')
