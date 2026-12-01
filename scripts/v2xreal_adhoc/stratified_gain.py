"""Section 5.2 / Table 2: marginal gain of the roadside unit in partner-poor vs partner-rich frames
(V2X-Real, AD-HOC protocol: classes merged, 76.8 m window).

Only frames with at least one roadside unit within comm_range (70 m) of the ego are used.
  partner-poor ("sparse"): no other connected VEHICLE within range (the roadside unit is the only partner)
  partner-rich ("dense") : at least one other connected vehicle within range
The roadside unit's marginal gain = AP(full) - AP(noinfra) on the same model, per stratum.

IMPORTANT (protocol detail not stated in the paper): this script leaves the model config's
noise_setting untouched. The configs have add_noise: true (0.2 m / 0.2 deg Gaussian pose noise on
every agent, not seeded), so the Table 2 numbers were measured WITH test-time pose noise, and the
stratum sizes can differ by a frame or two between runs (we observed 123 vs 124 partner-poor frames).
Use --no_pose_noise for a noise-free evaluation (not what the paper reports).

Runs behind Table 2 (data_dir -> model):
  val          -> subset-trained model (adhoc_subset, best epoch 17)   sparse 123 / dense 185
  test         -> subset-trained model                                 sparse 172 / dense 768
  test_paired  -> subset-trained model                                 sparse  68 / dense  76
  test         -> fully trained model (adhoc_full, best epoch 17)      sparse 174 / dense 767
  test_paired  -> fully trained model                                  sparse  68 / dense  76

Run from the patched CoAlign checkout:
  PYTHONPATH=$COALIGN_DIR python scripts/v2xreal_adhoc/stratified_gain.py \
      --model_dir <run dir> --data_dir "$DATA_ROOT/v2x-real/lidar128/val"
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
ap.add_argument('--data_dir', required=True, help='lidar128/val, lidar128/test or lidar128/test_paired')
ap.add_argument('--no_pose_noise', action='store_true')
ap.add_argument('--tmp_dir', default='/tmp')
opt = ap.parse_args()

hypes = load_yaml(opt.model_dir.rstrip('/') + '/config.yaml', None)
hypes['validate_dir'] = opt.data_dir
if opt.no_pose_noise:
    hypes['noise_setting']['add_noise'] = False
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
    if _mode == 'noinfra':
        im = dd.get('infra_mask')
        if im is not None:
            sf = sf.clone()
            for j in range(n):
                if int(im[j]) == 1: sf[j] = 0
    fused = self.fusion_net(sf, rl, naff)
    out = {'cls_preds': self.cls_head(fused), 'reg_preds': self.reg_head(fused)}
    if getattr(self, 'use_dir', False): out['dir_preds'] = self.dir_head(fused)
    return out


MODES = ('full', 'noinfra', 'egoonly')
RS = {st: {m: {t: {'tp': [], 'fp': [], 'gt': 0, 'score': []} for t in (0.3, 0.5, 0.7)} for m in MODES}
      for st in ('sparse', 'dense')}
counts = {'sparse': 0, 'dense': 0, 'skipped': 0}
for i, data in enumerate(dl):
    d = train_utils.to_device(data, torch.device('cuda'))
    ego = d['ego']
    n = int(ego['record_len'][0]); im = ego.get('infra_mask')
    if im is None:
        counts['skipped'] += 1; continue
    n_infra = int(im[:n].sum()); n_veh_coop = (n - 1) - n_infra
    if n_infra == 0:
        counts['skipped'] += 1; continue          # no roadside unit in range: infra marginal undefined
    st = 'sparse' if n_veh_coop == 0 else 'dense'
    counts[st] += 1
    for mode in MODES:
        model.forward = types.MethodType(lambda s, dd_, m=mode: fwd(s, dd_, m), model)
        with torch.no_grad():
            r = inference_utils.inference_intermediate_fusion(d, model, ds)
        for iou in (0.3, 0.5, 0.7):
            eval_utils.caluclate_tp_fp(r['pred_box_tensor'], r['pred_score'], r['gt_box_tensor'], RS[st][mode], iou)

print(f"frames: sparse(no veh coop, infra-only)={counts['sparse']}  dense(veh+infra)={counts['dense']}  "
      f"skipped(no infra in range)={counts['skipped']}", flush=True)
for st in ('sparse', 'dense'):
    line = f'[{st:6s}]'
    for mode in MODES:
        _, ap50, ap70 = eval_utils.eval_final_results(RS[st][mode], opt.tmp_dir, f'{st}_{mode}')
        line += f'  {mode}: AP@0.5={ap50:.3f} AP@0.7={ap70:.3f} |'
    print(line, flush=True)
