"""Section 6.2: official-protocol V2X-Real test split, stratified by partners in range (0 / 1 / 2+).

Partners are counted from the clean yaml poses with the model config's comm_range (default 70 m),
using the dataset's own scenario ordering so that strata align with the evaluated frames.
Per-stratum multi-class AP is computed exactly as in the official inference tool.

Setting that produced the paper's numbers
  model : configs/v2x-real/v2xvit_run1.yaml (official V2X-Real code, 60 epochs), its final checkpoint
  data  : the V2X-Real test split as loaded by the official dataset class (1,253 frames)
Expected output: stratum counts {0: 7, 1: 351, 2+: 895}; mAP@0.5 = 0.385 (1 partner), 0.413 (2+).
The 0-partner stratum (7 frames) is too small to summarise.

Run from the patched official V2X-Real checkout:
  PYTHONPATH=$V2XREAL_DIR python scripts/v2xreal_official/stratified_eval.py \
      --model_dir <run dir> --test_dir "$DATA_ROOT/v2x-real/lidar128/test"
"""
import argparse
import math
import os
from collections import Counter

import torch
import yaml
from torch.utils.data import DataLoader

import opencood.data_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils, inference_utils
from opencood.utils import eval_utils
from opencood.hypes_yaml import yaml_utils

parser = argparse.ArgumentParser()
parser.add_argument('--model_dir', required=True)
parser.add_argument('--test_dir', required=True)
parser.add_argument('--tmp_dir', default='/tmp')
opt = parser.parse_args()

cfg = os.path.join(opt.model_dir, 'config.yaml')
try:
    hypes = yaml_utils.load_yaml(cfg, None)
except TypeError:
    hypes = yaml_utils.load_yaml(cfg)
hypes['validate_dir'] = opt.test_dir
COMM = float(hypes.get('comm_range', 70))

ds = build_dataset(hypes, visualize=False, train=False)
strata = []
for _i, scen in ds.scenario_database.items():
    cavs = list(scen.keys()); ego = cavs[0]
    ts_keys = [k for k, v in scen[ego].items() if isinstance(v, dict) and 'yaml' in v]
    for t in ts_keys:
        ey = yaml.safe_load(open(scen[ego][t]['yaml']))
        ex, eyy = ey['lidar_pose'][0], ey['lidar_pose'][1]
        n = 0
        for c in cavs:
            if c == ego: continue
            ent = scen[c].get(t) if hasattr(scen[c], 'get') else None
            if not (isinstance(ent, dict) and 'yaml' in ent) or not os.path.exists(ent['yaml']): continue
            p = yaml.safe_load(open(ent['yaml']))['lidar_pose']
            if math.hypot(p[0] - ex, p[1] - eyy) <= COMM: n += 1
        strata.append('0coop' if n == 0 else ('1coop' if n == 1 else '2+coop'))

print('dataset len:', len(ds), 'strata len:', len(strata), flush=True)
assert len(ds) == len(strata), 'ordering mismatch'
print('stratum counts:', dict(Counter(strata)), flush=True)

dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=ds.collate_batch_test, num_workers=4)
model = train_utils.create_model(hypes)
device = torch.device('cuda')
_, model = train_utils.load_saved_model(opt.model_dir, model)
model.to(device).eval()


def new_stat():
    return {c: {t: {'tp': [], 'fp': [], 'gt': 0} for t in [0.3, 0.5, 0.7]}
            for c in opencood.data_utils.SUPER_CLASS_MAP.keys()}


stats = {k: new_stat() for k in ('0coop', '1coop', '2+coop')}
for i, batch_data in enumerate(dl):
    with torch.no_grad():
        batch_data = train_utils.to_device(batch_data, device)
        pred_box_tensor, pred_score, gt_box_tensor, gt_label_tensor = \
            inference_utils.inference_intermediate_fusion(batch_data, model, ds)
        rs = stats[strata[i]]
        for class_id, class_name in enumerate(rs.keys()):
            class_id += 1
            for iou_threshold in rs[class_name].keys():
                kp = pred_score[:, -1] == class_id
                kg = gt_label_tensor == class_id
                eval_utils.caluclate_tp_fp(pred_box_tensor[kp, ...], pred_score[kp, 0],
                                           gt_box_tensor[kg, ...], rs[class_name], iou_threshold)

for k in ('0coop', '1coop', '2+coop'):
    print(f'===== STRATUM {k} =====', flush=True)
    try:
        eval_utils.eval_final_results(stats[k], opt.tmp_dir)
    except Exception as e:
        print(f'  (stratum {k} summary failed: {e})', flush=True)
