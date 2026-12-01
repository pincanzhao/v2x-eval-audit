"""Scene-level re-split of V2X-Sim 2.0 used in the paper.

Input : the CoAlign info files v2xsim_infos_{train,val,test}.pkl (released with CoAlign).
Output: v2xsim_{train,val,heldout,cal,test}.pkl and SPLIT_MANIFEST.txt.

All 100 scenes (10,000 frames) are pooled and re-split by scene:
  odd-numbered scenes  -> train pool (50); the last 5 of them form the internal validation set
  even-numbered scenes -> held-out pool (50); every second held-out scene forms the test set
Resulting sizes: train 45 scenes / 4,500 frames, val 5 / 500, test 25 / 2,500.
The exact scene ids are in data_prep/splits/v2xsim_resplit/SPLIT_MANIFEST.txt.

The released info files store LiDAR paths with the CoAlign authors' prefix. This script
rewrites that prefix to your local V2X-Sim root (the folder that contains sweeps/ and v2.0/).

Usage:
  python data_prep/v2xsim_resplit.py --info_dir /path/to/coalign_v2xsim_infos \
      --v2xsim_root /path/to/V2X-Sim-2 --out "$DATA_ROOT/v2xsim_resplit"
"""
import argparse
import os
import pickle
import re
from collections import defaultdict

CO_PREFIX = "/GPFS/rhome/yifanlu/workspace/dataset/v2xsim2-complete"

ap = argparse.ArgumentParser()
ap.add_argument("--info_dir", required=True, help="folder with v2xsim_infos_{train,val,test}.pkl")
ap.add_argument("--v2xsim_root", required=True, help="local V2X-Sim 2.0 root (contains sweeps/)")
ap.add_argument("--out", required=True)
opt = ap.parse_args()
os.makedirs(opt.out, exist_ok=True)


def localise(entry):
    e = dict(entry)
    for k in list(e):
        if str(k).startswith("lidar_path_"):
            e[k] = e[k].replace(CO_PREFIX, opt.v2xsim_root.rstrip("/"))
    return e


def scene_of(entry):
    for k in entry:
        if str(k).startswith("lidar_path_"):
            m = re.search(r"scene_(\d+)_", entry[k])
            if m:
                return int(m.group(1))
    raise RuntimeError("no scene id")


pool = []
for split in ["train", "val", "test"]:
    pool.extend(localise(e) for e in pickle.load(open(os.path.join(opt.info_dir, f"v2xsim_infos_{split}.pkl"), "rb")))
print(f"pooled {len(pool)} frames")

by_scene = defaultdict(list)
for e in pool:
    by_scene[scene_of(e)].append(e)
scenes = sorted(by_scene.keys())
print(f"{len(scenes)} scenes")

heldout_scenes = scenes[1::2]      # 50 even-numbered scenes
trainpool_scenes = scenes[0::2]    # 50 odd-numbered scenes
val_scenes = trainpool_scenes[-5:]
train_scenes = trainpool_scenes[:-5]
cal_scenes = heldout_scenes[0::2]
test_scenes = heldout_scenes[1::2]


def dump(name, ss):
    fr = [e for s in ss for e in by_scene[s]]
    p = os.path.join(opt.out, f"{name}.pkl")
    pickle.dump(fr, open(p, "wb"))
    print(f"  {p}: {len(fr)} frames / {len(ss)} scenes")


dump("v2xsim_train", train_scenes)
dump("v2xsim_val", val_scenes)
dump("v2xsim_heldout", heldout_scenes)
dump("v2xsim_cal", cal_scenes)
dump("v2xsim_test", test_scenes)

with open(os.path.join(opt.out, "SPLIT_MANIFEST.txt"), "w") as f:
    f.write(f"TRAIN ({len(train_scenes)}): {train_scenes}\n")
    f.write(f"INTERNAL_VAL ({len(val_scenes)}): {val_scenes}\n")
    f.write(f"HELDOUT ({len(heldout_scenes)}): {heldout_scenes}\n")
    f.write(f"  CAL ({len(cal_scenes)}): {cal_scenes}\n")
    f.write(f"  TEST ({len(test_scenes)}): {test_scenes}\n")
print(open(os.path.join(opt.out, "SPLIT_MANIFEST.txt")).read())
