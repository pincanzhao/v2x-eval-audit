"""Add the roadside unit (RSU, agent id_0) back to the re-split V2X-Sim info files.

The scene-level split files contain only vehicles (lidar_path_1..N). Raw V2X-Sim 2.0 also
contains the RSU as LIDAR_TOP_id_0 (static, elevated, no pose error). For every frame this
script adds:
    lidar_path_0 : the RSU LiDAR sweep (derived from a vehicle path, id_K -> id_0; checked on disk)
    lidar_pose_0 : RSU sensor-to-global 4x4 pose, from the raw nuScenes-style database
                   (ego_pose composed with calibrated_sensor)
    labels_0     : union of all vehicles' ground-truth boxes (global frame), de-duplicated by
                   object id. This is an approximation of what the RSU sees; non-ego labels only
                   enter the ground-truth union, which is range-filtered around the ego anyway.
    has_rsu      : True
Frames whose RSU sweep or pose cannot be found keep has_rsu = False.

Usage:
  python data_prep/v2xsim_add_rsu.py --v2xsim_root /path/to/V2X-Sim-2 \
      --src "$DATA_ROOT/v2xsim_resplit" --out "$DATA_ROOT/v2xsim_resplit_rsu"
(--v2xsim_root must contain v2.0/sample_data.json, calibrated_sensor.json, ego_pose.json)
"""
import argparse
import json
import os
import pickle

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--v2xsim_root", required=True)
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
opt = ap.parse_args()
RAW = os.path.join(opt.v2xsim_root, "v2.0")
os.makedirs(opt.out, exist_ok=True)


def load(f):
    return json.load(open(os.path.join(RAW, f)))


def quat2R(q):
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = [v / np.sqrt(n) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat(tr, q):
    M = np.eye(4)
    M[:3, :3] = quat2R(q)
    M[:3, 3] = tr
    return M


print("[1/3] building RSU (id_0) global pose lookup from the raw database ...")
sd = load("sample_data.json")
cs = {r["token"]: r for r in load("calibrated_sensor.json")}
ep = {r["token"]: r for r in load("ego_pose.json")}
rsu_pose = {}
for r in sd:
    fn = r.get("filename", "")
    if "LIDAR_TOP_id_0/" in fn and fn.endswith(".pcd.bin"):
        c = cs.get(r["calibrated_sensor_token"])
        e = ep.get(r["ego_pose_token"])
        if c and e:
            rsu_pose[os.path.basename(fn)] = mat(e["translation"], e["rotation"]) @ mat(c["translation"], c["rotation"])
print(f"      {len(rsu_pose)} RSU poses")


def veh_indices(entry):
    return sorted(int(k.split("_")[-1]) for k in entry if k.startswith("lidar_path_"))


def augment(entry):
    idxs = veh_indices(entry)
    if not idxs:
        return None
    vpath = entry[f"lidar_path_{idxs[0]}"]
    base = os.path.basename(vpath)
    rsu_path = vpath.replace(f"LIDAR_TOP_id_{idxs[0]}", "LIDAR_TOP_id_0")
    if base not in rsu_pose or not os.path.exists(rsu_path):
        return None
    oid2 = {}
    for k in idxs:
        lab = entry[f"labels_{k}"]
        for oid, box, nm, tok in zip(lab["gt_object_ids"], lab["gt_boxes_global"],
                                     lab["gt_names"], lab["gt_boxes_token"]):
            oid2[int(oid)] = (box, nm, tok)
    if oid2:
        ids = np.array(sorted(oid2))
        boxes = np.stack([oid2[i][0] for i in ids])
        names = np.array([oid2[i][1] for i in ids])
        toks = np.array([oid2[i][2] for i in ids])
    else:
        ids = np.zeros((0,), int); boxes = np.zeros((0, 10))
        names = np.zeros((0,), object); toks = np.zeros((0,), object)
    e = dict(entry)
    e["lidar_path_0"] = rsu_path
    e["lidar_pose_0"] = rsu_pose[base]
    e["labels_0"] = {"gt_names": names, "gt_boxes_token": toks, "gt_boxes_global": boxes, "gt_object_ids": ids}
    e["has_rsu"] = True
    return e


print("[2/3] augmenting splits ...")
for split in ["train", "val", "test", "heldout", "cal"]:
    p = os.path.join(opt.src, f"v2xsim_{split}.pkl")
    if not os.path.exists(p):
        continue
    d = pickle.load(open(p, "rb"))
    out, nrsu = [], 0
    for entry in d:
        a = augment(entry)
        if a is not None:
            out.append(a); nrsu += 1
        else:
            e = dict(entry); e["has_rsu"] = False; out.append(e)
    pickle.dump(out, open(os.path.join(opt.out, f"v2xsim_{split}.pkl"), "wb"))
    print(f"      {split}: {len(out)} frames, RSU added to {nrsu} ({100 * nrsu / max(1, len(out)):.1f}%)")
print("[3/3] done ->", opt.out)
