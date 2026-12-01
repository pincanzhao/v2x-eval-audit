"""Visibility analysis of Section 4.1 (geometry only, no model, CPU).

For V2X-Sim frames with a roadside unit (RSU) and >= 2 vehicles, the ego is the first vehicle.
LiDAR points of every agent are transformed to the ego frame and rasterised. Three numbers are
reported as medians over frames:

  (A) 3D voxels (0.4 m, |x|,|y| < 32 m, -3 m < z < 2 m) occupied by LiDAR returns that ONLY the RSU
      observes, as a share of all occupied voxels                         -> "infra-unique occupancy"
  (B) the same in BEV cells (0.4 m, 64 m x 64 m), as a share of all occupied BEV cells
  (C) BEV cells covered by ground-truth object footprints (box centre +/- half size + 0.3 m)
      that lie in the RSU-only region, as a share of all GT-footprint cells -> "share of object area"

The paper's "23 to 25% of the monitored area" corresponds to (A)/(B) and "5.8% of the area occupied
by labelled objects" to (C). Note that (A)/(B) measure LiDAR-occupied space, not the whole area.

Setting that produced the paper's numbers: V2X-Sim validation split with the RSU added
($DATA_ROOT/v2xsim_resplit_rsu/v2xsim_val.pkl), first 150 frames (--max_frames 150).

Usage: python scripts/v2xsim/visibility_share.py --info_pkl "$DATA_ROOT/v2xsim_resplit_rsu/v2xsim_val.pkl"
"""
import argparse
import pickle

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--info_pkl', required=True)
ap.add_argument('--max_frames', type=int, default=150)
opt = ap.parse_args()

RES = 0.4; XY = 32.0; ZLO, ZHI = -3.0, 2.0
NX = int(2 * XY / RES); NZ = int((ZHI - ZLO) / RES); H = NX


def load_pts(p):
    a = np.fromfile(p, dtype=np.float32)
    return a.reshape((-1, 5))[:, :3] if a.size % 5 == 0 else a.reshape((-1, 4))[:, :3]


def to_ego(pts, pose, ei):
    h = np.concatenate([pts, np.ones((len(pts), 1), np.float32)], 1)
    return (ei @ (pose @ h.T)).T[:, :3]


def vox3d(pts):
    m = (np.abs(pts[:, 0]) < XY) & (np.abs(pts[:, 1]) < XY) & (pts[:, 2] > ZLO) & (pts[:, 2] < ZHI); q = pts[m]
    ix = ((q[:, 0] + XY) / RES).astype(np.int32); iy = ((q[:, 1] + XY) / RES).astype(np.int32)
    iz = ((q[:, 2] - ZLO) / RES).astype(np.int32)
    return set(map(int, ix * NX * NZ + iy * NZ + iz))


def bev(pts):
    g = np.zeros((H, H), bool)
    m = (np.abs(pts[:, 0]) < XY) & (np.abs(pts[:, 1]) < XY); q = pts[m]
    g[((q[:, 0] + XY) / RES).astype(np.int32), ((q[:, 1] + XY) / RES).astype(np.int32)] = True
    return g


def box_gt(boxes_glob, ei):
    g = np.zeros((H, H), bool)
    if boxes_glob is None or len(boxes_glob) == 0: return g
    b = np.asarray(boxes_glob, np.float32)
    c = np.concatenate([b[:, :3], np.ones((len(b), 1), np.float32)], 1)
    ce = (ei @ c.T).T[:, :3]
    for k in range(len(b)):
        x, y = ce[k, 0], ce[k, 1]; r = max(b[k, 3] / 2, b[k, 4] / 2) + 0.3
        if abs(x) > XY + r or abs(y) > XY + r: continue
        x0 = int((x - r + XY) / RES); x1 = int((x + r + XY) / RES); y0 = int((y - r + XY) / RES); y1 = int((y + r + XY) / RES)
        g[max(0, x0):min(H, x1 + 1), max(0, y0):min(H, y1 + 1)] = True
    return g


d = pickle.load(open(opt.info_pkl, 'rb'))
A, B, Cc = [], [], []
for e in d[:opt.max_frames]:
    idxs = sorted(int(k.split('_')[-1]) for k in e if k.startswith('lidar_path_'))
    if 0 not in idxs: continue
    vehs = [i for i in idxs if i != 0]
    if len(vehs) < 2: continue
    ego = vehs[0]; other = [i for i in vehs if i != ego]
    try:
        ei = np.linalg.inv(np.asarray(e[f'lidar_pose_{ego}'], np.float32))
        P = {a: to_ego(load_pts(e[f'lidar_path_{a}']), np.asarray(e[f'lidar_pose_{a}'], np.float32), ei) for a in idxs}
    except Exception:
        continue
    # (A) 3D voxels
    occ = {a: vox3d(P[a]) for a in idxs}
    veh_occ = set().union(*[occ[a] for a in other]) if other else set()
    allc = veh_occ | occ[0]; gt3 = occ[ego] | allc
    if len(gt3) >= 50:
        A.append(len(occ[0] - occ[ego] - veh_occ) / len(gt3))
    # (B) BEV cells
    bo = {a: bev(P[a]) for a in idxs}
    veh_b = np.logical_or.reduce([bo[a] for a in other]) if other else np.zeros((H, H), bool)
    gtb = bo[ego] | veh_b | bo[0]
    iu_b = bo[0] & (~bo[ego]) & (~veh_b)
    if gtb.sum() >= 50 and iu_b.sum() >= 5:
        B.append(iu_b.sum() / gtb.sum())
    # (C) GT object footprints
    GT = box_gt(e.get(f'labels_{ego}', {}).get('gt_boxes_global'), ei)
    if GT.sum() >= 20:
        Cc.append((GT & iu_b).sum() / GT.sum())

print(f'frames used: A={len(A)} B={len(B)} C={len(Cc)}')
print(f'(A) RSU-only share of occupied 3D voxels   : median={np.median(A):.3f}')
print(f'(B) RSU-only share of occupied BEV cells   : median={np.median(B):.3f}')
print(f'(C) RSU-only share of GT object footprints : median={np.median(Cc):.3f}')
