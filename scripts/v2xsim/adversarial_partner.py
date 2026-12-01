"""Table 1, rows 4-6 (corrupted partner, oracle removal, two trust gates) on V2X-Sim.

Inference only. The attacker is the first non-ego, non-infrastructure agent. Its BEV feature map
receives additive zero-mean Gaussian noise with standard deviation ATT_EPS x (its own feature std),
ATT_EPS = 3.0. The attack is untargeted and not optimised against the detector.
Modes:
  __clean__ : no attack (reference)
  none      : attack, no defence
  ego       : soft trust gate; residual = 1 - best-shift cosine alignment to the EGO feature map
  infra     : the same gate, but aligned to the ROADSIDE UNIT feature map
  oracle    : the known attacker's features are zeroed

Setting that produced the paper's numbers
  model : configs/coalign/v2xsim_baseline_posenoise.yaml, best-validation checkpoint
  data  : V2X-Sim validation split (500 frames), pose noise OFF; --max_frames 1000 covers all of it
Expected output (AP@0.5): clean 0.948 / none 0.941 / ego 0.737 / infra 0.815 / oracle 0.939

Run from the patched CoAlign checkout:
  PYTHONPATH=$COALIGN_DIR python scripts/v2xsim/adversarial_partner.py --model_dir <run dir>
"""
import argparse
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils, inference_utils
from opencood.utils import eval_utils
from opencood.models.sub_modules.torch_transformation_utils import warp_affine_simple
from opencood.utils.transformation_utils import normalize_pairwise_tfm


def cost_volume(fj, fa, r):
    """Cosine-similarity correlation of two (C,H,W) maps over shifts in [-r, r]^2 -> ((2r+1)^2, H, W)."""
    C, H, W = fj.shape
    fj_n = F.normalize(fj, dim=0)
    fa_n = F.normalize(fa, dim=0)
    fa_pad = F.pad(fa_n[None], (r, r, r, r))[0]
    cv = []
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            shifted = fa_pad[:, dy:dy + H, dx:dx + W]
            cv.append((fj_n * shifted).sum(0, keepdim=True))
    return torch.cat(cv, dim=0)

ap = argparse.ArgumentParser()
ap.add_argument('--model_dir', required=True)
ap.add_argument('--att_eps', type=float, default=3.0)
ap.add_argument('--max_frames', type=int, default=1000)
ap.add_argument('--tmp_dir', default='/tmp')
opt = ap.parse_args()
ATT_EPS = opt.att_eps

torch.manual_seed(0); np.random.seed(0)
hypes = load_yaml(opt.model_dir.rstrip('/') + '/config.yaml', None)
hypes['noise_setting']['add_noise'] = False
ds = build_dataset(hypes, visualize=False, train=False)
dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=ds.collate_batch_test, num_workers=2)
model = train_utils.create_model(hypes); _, model = train_utils.load_saved_model(opt.model_dir, model)
model = model.cuda().eval()


def gate_weights(sf2d, rl, naff, im, mode, attacker):
    N = sf2d.shape[0]; H, W = sf2d.shape[-2:]; w = sf2d.new_ones(N)
    n = int(rl[0])
    if n < 2 or mode == 'none': return w
    warp = warp_affine_simple(sf2d[:n], naff[0, 0, :n], (H, W))
    infra_idx = int(torch.argmax(im[:n])) if (im is not None and im[:n].sum() > 0) else 0
    if mode == 'oracle':
        if attacker is not None: w[attacker] = 0.0
        return w
    ref = warp[infra_idx] if mode == 'infra' else warp[0]
    resid = []
    idxs = [j for j in range(n) if j != 0 and (mode != 'infra' or j != infra_idx)]
    for j in idxs:
        cv = cost_volume(warp[j], ref, 3); resid.append(float(1.0 - cv.amax(0).mean()))
    if not idxs: return w
    r = torch.tensor(resid, device=sf2d.device)
    T = max(float(r.std()) * 0.5, 1e-3)               # soft down-weighting of the outlier
    wj = torch.exp(-(r - r.min()) / T)
    for k, j in enumerate(idxs): w[j] = wj[k]
    return w


def forward_def(self, data_dict, _mode='none', _attacker=[None]):
    rl = data_dict['record_len']
    bd = {'voxel_features': data_dict['processed_lidar']['voxel_features'],
          'voxel_coords': data_dict['processed_lidar']['voxel_coords'],
          'voxel_num_points': data_dict['processed_lidar']['voxel_num_points'], 'record_len': rl}
    bd = self.pillar_vfe(bd); bd = self.scatter(bd)
    _, _, H0, W0 = bd['spatial_features'].shape
    naff = normalize_pairwise_tfm(data_dict['pairwise_t_matrix'], H0, W0, self.voxel_size[0])
    bd = self.backbone(bd); sf = bd['spatial_features_2d']
    if getattr(self, 'shrink_flag', False): sf = self.shrink_conv(sf)
    if getattr(self, 'compression', False): sf = self.naive_compressor(sf)
    im = data_dict.get('infra_mask'); n = int(rl[0])
    infra_idx = int(torch.argmax(im[:n])) if (im is not None and im[:n].sum() > 0) else 0
    cand = [j for j in range(1, n) if j != infra_idx]
    att = cand[0] if cand else None; _attacker[0] = att
    if att is not None and _mode != '__clean__':
        sf = sf.clone(); sf[att] = sf[att] + ATT_EPS * sf[att].std() * torch.randn_like(sf[att])
    if _mode not in ('none', '__clean__'):
        w = gate_weights(sf, rl, naff, im, _mode, att); sf = sf * w.view(-1, 1, 1, 1)
    fused = self.fusion_net(sf, rl, naff)
    out = {'cls_preds': self.cls_head(fused), 'reg_preds': self.reg_head(fused)}
    if getattr(self, 'use_dir', False): out['dir_preds'] = self.dir_head(fused)
    return out


for mode in ['__clean__', 'none', 'ego', 'infra', 'oracle']:
    model.forward = types.MethodType(lambda s, d, m=mode: forward_def(s, d, m), model)
    rs = {t: {'tp': [], 'fp': [], 'gt': 0, 'score': []} for t in (0.3, 0.5, 0.7)}
    for i, data in enumerate(dl):
        d = train_utils.to_device(data, torch.device('cuda'))
        with torch.no_grad():
            r = inference_utils.inference_intermediate_fusion(d, model, ds)
        for iou in (0.3, 0.5, 0.7):
            eval_utils.caluclate_tp_fp(r['pred_box_tensor'], r['pred_score'], r['gt_box_tensor'], rs, iou)
        if i >= opt.max_frames - 1: break
    _, ap50, ap70 = eval_utils.eval_final_results(rs, opt.tmp_dir, 'def_' + mode)
    print(f'DEFENSE={mode:10s}  AP@0.5={ap50:.3f}  AP@0.7={ap70:.3f}', flush=True)
