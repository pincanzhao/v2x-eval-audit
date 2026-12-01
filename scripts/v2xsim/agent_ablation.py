"""Table 1, rows 1-3 (agent ablation) and the >30 m result of Section 4.1 (V2X-Sim).

One trained model is evaluated three ways:
  full    : all agents
  noinfra : the roadside unit's BEV feature map is zeroed before fusion
  egoonly : every non-ego feature map is zeroed before fusion
AP is reported for all objects, for objects < 30 m and for objects >= 30 m from the ego.

Setting that produced the paper's numbers
  model : configs/coalign/v2xsim_baseline_posenoise.yaml (trained WITH 0.2 m / 0.2 deg pose noise,
          roadside pose kept clean); weights = best-validation checkpoint (epoch 25 in our run)
  data  : V2X-Sim internal validation split (500 frames; the config's validate_dir), pose noise OFF
  frames: the loop stops after --max_frames frames (500 = the whole validation split)
Expected output (AP@0.5): full 0.948 / noinfra 0.947 / egoonly 0.884;
                          >=30 m: full 0.706 / noinfra 0.694 / egoonly 0.675.

Run from the patched CoAlign checkout:
  PYTHONPATH=$COALIGN_DIR python scripts/v2xsim/agent_ablation.py --model_dir <run dir>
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
ap.add_argument('--max_frames', type=int, default=500)
ap.add_argument('--tmp_dir', default='/tmp')
opt = ap.parse_args()

torch.manual_seed(0)
hypes = load_yaml(opt.model_dir.rstrip('/') + '/config.yaml', None)
hypes['noise_setting']['add_noise'] = False
ds = build_dataset(hypes, visualize=False, train=False)          # train=False -> validate_dir
dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=ds.collate_batch_test, num_workers=2)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(opt.model_dir, model)    # loads the best-validation checkpoint
model = model.cuda().eval()


def fwd(self, dd, _mode='full'):
    bd = {'voxel_features': dd['processed_lidar']['voxel_features'], 'voxel_coords': dd['processed_lidar']['voxel_coords'],
          'voxel_num_points': dd['processed_lidar']['voxel_num_points'], 'record_len': dd['record_len']}
    bd = self.pillar_vfe(bd); bd = self.scatter(bd); _, _, H0, W0 = bd['spatial_features'].shape
    naff = normalize_pairwise_tfm(dd['pairwise_t_matrix'], H0, W0, self.voxel_size[0])
    bd = self.backbone(bd); sf = bd['spatial_features_2d']
    if getattr(self, 'shrink_flag', False): sf = self.shrink_conv(sf)
    if getattr(self, 'compression', False): sf = self.naive_compressor(sf)
    rl = dd['record_len']; n = int(rl[0]); im = dd.get('infra_mask')
    infra_idx = int(torch.argmax(im[:n])) if (im is not None and im[:n].sum() > 0) else -1
    if _mode != 'full':
        sf = sf.clone()
        if _mode == 'noinfra' and infra_idx >= 0: sf[infra_idx] = 0
        if _mode == 'egoonly':
            for j in range(1, n): sf[j] = 0
    fused = self.fusion_net(sf, rl, naff)
    out = {'cls_preds': self.cls_head(fused), 'reg_preds': self.reg_head(fused)}
    if getattr(self, 'use_dir', False): out['dir_preds'] = self.dir_head(fused)
    return out


def center_dist(box):  # (M,8,3) corners -> (M,) xy distance of the box centre from the ego
    if box is None or len(box) == 0: return None
    c = box.mean(1); return torch.sqrt(c[:, 0] ** 2 + c[:, 1] ** 2)


def filt(pred, score, gt, lo, hi):
    pd = center_dist(pred); gd = center_dist(gt)
    p = pred[(pd >= lo) & (pd < hi)] if pd is not None else pred
    s = score[(pd >= lo) & (pd < hi)] if pd is not None else score
    g = gt[(gd >= lo) & (gd < hi)] if gd is not None else gt
    return p, s, g


BINS = {'all': (0, 1e9), 'near<30': (0, 30), 'far>=30': (30, 1e9)}
for mode in ['full', 'noinfra', 'egoonly']:
    model.forward = types.MethodType(lambda s, d, m=mode: fwd(s, d, m), model)
    rs = {b: {t: {'tp': [], 'fp': [], 'gt': 0, 'score': []} for t in (0.3, 0.5, 0.7)} for b in BINS}
    for i, data in enumerate(dl):
        d = train_utils.to_device(data, torch.device('cuda'))
        with torch.no_grad(): r = inference_utils.inference_intermediate_fusion(d, model, ds)
        for b, (lo, hi) in BINS.items():
            p, s, g = filt(r['pred_box_tensor'], r['pred_score'], r['gt_box_tensor'], lo, hi)
            for iou in (0.3, 0.5, 0.7): eval_utils.caluclate_tp_fp(p, s, g, rs[b], iou)
        if i >= opt.max_frames - 1: break
    line = f'MODE={mode:8s}'
    for b in BINS:
        _, ap50, ap70 = eval_utils.eval_final_results(rs[b], opt.tmp_dir, f'{mode}_{b}')
        line += f'  | {b}: AP50={ap50:.3f} AP70={ap70:.3f}'
    print(line, flush=True)
