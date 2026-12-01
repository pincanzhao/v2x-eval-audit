"""Section 5.1: cooperation gain on V2X-Real under the AD-HOC protocol (+1.6 AP, 19.4 -> 21.0).

Ad-hoc protocol = the CoAlign pipeline with all classes merged into one and a symmetric 76.8 m
evaluation window (configs/coalign/v2xreal_adhoc_*.yaml). The model is evaluated with all agents,
with the roadside units' features zeroed (noinfra), and ego-only.

Setting that produced the paper's numbers
  model : configs/coalign/v2xreal_adhoc_subset.yaml, i.e. trained on the 12 scenes of train1.zip
          only ("subset-trained"); weights = net_epoch_bestval_at17.pth (best validation epoch 17)
  data  : the config's test_dir, which points to the V2X-Real VALIDATION split (717 frames),
          pose noise OFF; --max_frames 1201 covers the whole split
Expected output (AP@0.5): full 0.210 / noinfra 0.201 / egoonly 0.194

Run from the patched CoAlign checkout:
  PYTHONPATH=$COALIGN_DIR python scripts/v2xreal_adhoc/coop_gain.py --model_dir <run dir>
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
    elif _mode == 'noinfra':
        im = dd.get('infra_mask')
        if im is not None:
            sf = sf.clone()
            for j in range(n):
                if int(im[j]) == 1: sf[j] = 0
    fused = self.fusion_net(sf, rl, naff)
    out = {'cls_preds': self.cls_head(fused), 'reg_preds': self.reg_head(fused)}
    if getattr(self, 'use_dir', False): out['dir_preds'] = self.dir_head(fused)
    return out


for mode in ['full', 'noinfra', 'egoonly']:
    model.forward = types.MethodType(lambda s, d, m=mode: fwd(s, d, m), model)
    rs = {t: {'tp': [], 'fp': [], 'gt': 0, 'score': []} for t in (0.3, 0.5, 0.7)}
    for i, data in enumerate(dl):
        d = train_utils.to_device(data, torch.device('cuda'))
        with torch.no_grad():
            r = inference_utils.inference_intermediate_fusion(d, model, ds)
        for iou in (0.3, 0.5, 0.7):
            eval_utils.caluclate_tp_fp(r['pred_box_tensor'], r['pred_score'], r['gt_box_tensor'], rs, iou)
        if i >= opt.max_frames - 1:
            break
    _, ap50, ap70 = eval_utils.eval_final_results(rs, opt.tmp_dir, 'v2xreal_' + mode)
    print(f'V2X-Real (ad-hoc) {mode:8s}  AP@0.5={ap50:.3f}  AP@0.7={ap70:.3f}', flush=True)
