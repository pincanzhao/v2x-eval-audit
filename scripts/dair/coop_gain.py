"""Section 6.1: value of the roadside unit on real DAIR-V2X (+7.1 AP@0.5, car class).

The same trained model is evaluated with all agents (vehicle + roadside unit) and ego-only
(the roadside unit's BEV features zeroed before fusion).

Setting that produced the paper's numbers
  model : configs/coalign/dair_resplit49_baseline_posenoise.yaml (trained with 0.2 m / 0.2 deg pose
          noise, roadside pose clean), best-validation checkpoint (epoch 17 in our run)
  data  : the held-out split of resplit49 (config test_dir = dair_heldout.json, 1,387 frames),
          pose noise OFF. The loop stops after --max_frames frames; the paper used 1,201
          (the original script stopped at index 1,200), i.e. the first 1,201 of 1,387 frames.
Expected output (AP@0.5): full 0.756 / egoonly 0.685

Run from the patched CoAlign checkout:
  PYTHONPATH=$COALIGN_DIR python scripts/dair/coop_gain.py --model_dir <run dir>
"""
import argparse
import types

import torch
from torch.utils.data import DataLoader

from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils, inference_utils
from opencood.utils import eval_utils
from opencood.utils.transformation_utils import normalize_pairwise_tfm

ap = argparse.ArgumentParser()
ap.add_argument('--model_dir', required=True)
ap.add_argument('--max_frames', type=int, default=1201)
ap.add_argument('--tmp_dir', default='/tmp')
opt = ap.parse_args()

hypes = load_yaml(opt.model_dir.rstrip('/') + '/config.yaml', None)
hypes['noise_setting']['add_noise'] = False
hypes['validate_dir'] = hypes['test_dir']
ds = build_dataset(hypes, visualize=False, train=False)
dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=ds.collate_batch_test, num_workers=4)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(opt.model_dir, model)
model = model.cuda().eval()


def fwd(self, dd, _mode):
    bd = {'voxel_features': dd['processed_lidar']['voxel_features'],
          'voxel_coords': dd['processed_lidar']['voxel_coords'],
          'voxel_num_points': dd['processed_lidar']['voxel_num_points'],
          'record_len': dd['record_len']}
    bd = self.pillar_vfe(bd); bd = self.scatter(bd)
    _, _, H0, W0 = bd['spatial_features'].shape
    naff = normalize_pairwise_tfm(dd['pairwise_t_matrix'], H0, W0, self.voxel_size[0])
    bd = self.backbone(bd); sf = bd['spatial_features_2d']
    if getattr(self, 'shrink_flag', False): sf = self.shrink_conv(sf)
    rl = dd['record_len']; n = int(rl[0])
    if _mode == 'egoonly':
        sf = sf.clone()
        for j in range(1, n): sf[j] = 0
    fused = self.fusion_net(sf, rl, naff)
    out = {'cls_preds': self.cls_head(fused), 'reg_preds': self.reg_head(fused)}
    if getattr(self, 'use_dir', False): out['dir_preds'] = self.dir_head(fused)
    return out


for mode in ['full', 'egoonly']:
    model.forward = types.MethodType(lambda s, d, m=mode: fwd(s, d, m), model)
    rs = {t: {'tp': [], 'fp': [], 'gt': 0, 'score': []} for t in (0.3, 0.5, 0.7)}
    n_used = 0
    for i, data in enumerate(dl):
        d = train_utils.to_device(data, torch.device('cuda'))
        with torch.no_grad():
            r = inference_utils.inference_intermediate_fusion(d, model, ds)
        for iou in (0.3, 0.5, 0.7):
            eval_utils.caluclate_tp_fp(r['pred_box_tensor'], r['pred_score'], r['gt_box_tensor'], rs, iou)
        n_used = i + 1
        if i >= opt.max_frames - 1:
            break
    _, ap50, ap70 = eval_utils.eval_final_results(rs, opt.tmp_dir, 'dair_' + mode)
    print(f'DAIR-V2X {mode:8s} frames={n_used}  AP@0.5={ap50:.3f}  AP@0.7={ap70:.3f}', flush=True)
