"""Trust-score AUROC in Section 4.3 (0.785 roadside-anchored; 0.685 -> 0.651 ego-anchored).

Inference only, no training. Note the perturbation here differs from adversarial_partner.py:
  - per-agent BEV features of the trained baseline are warped to the ego frame with CLEAN poses;
  - ONE vehicle (the "attacker") gets a large SE(2) shift of its feature map
    (normalised translation 0.25 in x and y), i.e. a spatially misaligned / spoofed partner;
  - ego degradation is simulated by shifting the EGO reference feature map by e in {0, 0.1, 0.25, 0.5}.
Trust residual of agent j = 1 - best-shift cosine alignment (cost volume, radius 3) to a reference
(ego feature map vs roadside-unit feature map). AUROC: how well the residual ranks the attacker above
the honest vehicles.

Setting that produced the paper's numbers
  model : configs/coalign/v2xsim_baseline_posenoise.yaml, best-validation checkpoint
  data  : V2X-Sim validation split, frames with >= 3 agents and a roadside unit; first 200 such frames
Expected output: infra-anchored 0.785 at every level; ego-anchored 0.685 (e=0), 0.678, 0.651 (e=0.25), 0.654

Run from the patched CoAlign checkout:
  PYTHONPATH=$COALIGN_DIR python scripts/v2xsim/trust_auroc.py --model_dir <run dir>
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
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
ap.add_argument('--max_samples', type=int, default=200)
opt = ap.parse_args()

torch.manual_seed(0); np.random.seed(0)
hypes = load_yaml(opt.model_dir.rstrip('/') + '/config.yaml', None)
hypes['noise_setting']['add_noise'] = False            # clean poses; controlled shifts are injected below
hypes['validate_dir'] = hypes['root_dir'].replace('train', 'val')
ds = build_dataset(hypes, visualize=False, train=False)
dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=ds.collate_batch_test, num_workers=2)
model = train_utils.create_model(hypes); _, model = train_utils.load_saved_model(opt.model_dir, model)
model = model.cuda().eval()
vox = hypes['preprocess']['args']['voxel_size'][0]


def feats_of(data):
    bd = {'voxel_features': data['processed_lidar']['voxel_features'],
          'voxel_coords': data['processed_lidar']['voxel_coords'],
          'voxel_num_points': data['processed_lidar']['voxel_num_points'],
          'record_len': data['record_len']}
    bd = model.pillar_vfe(bd); bd = model.scatter(bd)
    _, _, H0, W0 = bd['spatial_features'].shape
    naff = normalize_pairwise_tfm(data['pairwise_t_matrix'], H0, W0, vox)
    bd = model.backbone(bd); f = bd['spatial_features_2d']
    if getattr(model, 'shrink_flag', False): f = model.shrink_conv(f)
    return f, naff


def shift_affine(dev, dx, dy):
    M = torch.eye(3, device=dev); M[0, 2] = dx; M[1, 2] = dy; return M


def resid(fj, ref, r=3):
    cv = cost_volume(fj, ref, r)
    return float(1.0 - cv.amax(0).mean())


R_ATT = 0.25
EGO_LEVELS = [0.0, 0.1, 0.25, 0.5]
res = {('ego', e): [] for e in EGO_LEVELS}; res.update({('infra', e): [] for e in EGO_LEVELS})
lab = []; N = 0
for data in dl:
    d = train_utils.to_device(data['ego'], torch.device('cuda'))
    rl = d['record_len']; n = int(rl[0]); im = d.get('infra_mask')
    if n < 3 or im is None or int(im.sum()) == 0: continue
    with torch.no_grad():
        f, naff = feats_of(d); H, W = f.shape[-2:]
        ego_f = warp_affine_simple(f[:n], naff[0, 0, :n], (H, W))
        infra_idx = int(torch.argmax(im[:n]))
        veh = [j for j in range(1, n) if j != infra_idx]
        if not veh: continue
        att = veh[N % len(veh)]
        adv = ego_f.clone()
        adv[att:att + 1] = warp_affine_simple(ego_f[att:att + 1], shift_affine(f.device, R_ATT, R_ATT)[None, :2], (H, W))
        infra_ref = adv[infra_idx]
        for e in EGO_LEVELS:
            ego_ref = adv[0] if e == 0 else warp_affine_simple(adv[0:1], shift_affine(f.device, e, -e)[None, :2], (H, W))[0]
            for j in veh:
                res[('ego', e)].append(resid(adv[j], ego_ref))
                res[('infra', e)].append(resid(adv[j], infra_ref))
        lab.extend([1 if j == att else 0 for j in veh])
    N += 1
    if N >= opt.max_samples: break


def auroc(scores, labels):
    s = np.array(scores); y = np.array(labels)
    if y.sum() == 0 or y.sum() == len(y): return float('nan')
    order = np.argsort(-s); y = y[order]
    tps = np.cumsum(y); fps = np.cumsum(1 - y)
    tpr = tps / y.sum(); fpr = fps / (len(y) - y.sum())
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


print(f'frames used: {N}, candidate agents: {len(lab)}, attackers: {int(np.sum(lab))}')
print(f'{"ego_degrade":>11} | {"ego-anchored":>12} | {"infra-anchored":>14} | {"infra-ego":>9}')
for e in EGO_LEVELS:
    ae = auroc(res[('ego', e)], lab); ai = auroc(res[('infra', e)], lab)
    print(f'{e:>11.2f} | {ae:>12.3f} | {ai:>14.3f} | {ai - ae:>+9.3f}')
