"""Drop frames whose point clouds, calibration files or cooperative label are missing on disk.

Run after dair_resplit49.py. Overwrites the split files in place.

Usage:
  python data_prep/dair_filter_splits.py --dair_root /path/to/cooperative-vehicle-infrastructure \
      --split_dir "$DATA_ROOT/dair_v2x_resplit49"
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--dair_root", required=True)
ap.add_argument("--split_dir", required=True)
opt = ap.parse_args()
ROOT, OUT = opt.dair_root, opt.split_dir

coop = json.load(open(ROOT + "/cooperative/data_info.json"))
m = {}
for e in coop:
    vid = e["vehicle_pointcloud_path"].split("/")[-1].replace(".pcd", "")
    iid = e["infrastructure_pointcloud_path"].split("/")[-1].replace(".pcd", "")
    m[vid] = (iid, e["vehicle_pointcloud_path"], e["infrastructure_pointcloud_path"], e["cooperative_label_path"])


def ok(vid):
    if vid not in m:
        return False
    iid, vp, ip, lp = m[vid]
    reqs = [ROOT + "/" + vp, ROOT + "/" + ip,
            ROOT + "/vehicle-side/calib/lidar_to_novatel/" + vid + ".json",
            ROOT + "/vehicle-side/calib/novatel_to_world/" + vid + ".json",
            ROOT + "/infrastructure-side/calib/virtuallidar_to_world/" + iid + ".json",
            ROOT + "/" + lp]
    return all(os.path.exists(x) for x in reqs)


for name in ["dair_train", "dair_val", "dair_trainval", "dair_heldout", "dair_cal", "dair_test"]:
    p = OUT + "/" + name + ".json"
    fr = json.load(open(p))
    kept = [f for f in fr if ok(f)]
    json.dump(kept, open(p, "w"))
    print(name, len(kept), "/", len(fr), "kept")
