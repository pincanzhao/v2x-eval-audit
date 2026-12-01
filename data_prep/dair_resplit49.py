"""Scene-level (batch_id) re-split of DAIR-V2X-C used in the paper ("resplit49").

  TRAIN        : 46 scenes   (checkpoint selection uses the internal validation set below)
  INTERNAL VAL :  3 mid-sized training scenes (>= 60 cooperative frames each)
  HELDOUT      : 25 scenes, 1,387 frames; never used for training or checkpoint selection.
                 The 25 smallest scenes with >= 20 cooperative frames are held out.
The DAIR-V2X results in the paper are evaluated on HELDOUT (dair_heldout.json).

The exact frame lists we used are shipped in data_prep/splits/dair_resplit49/ (after the
file-existence filter in dair_filter_splits.py). Running this script and then the filter on a
complete DAIR-V2X-C copy should reproduce them; compare with the shipped files.

Usage:
  python data_prep/dair_resplit49.py --dair_root /path/to/cooperative-vehicle-infrastructure \
      --out "$DATA_ROOT/dair_v2x_resplit49"
"""
import argparse
import json
import os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--dair_root", required=True, help="DAIR-V2X-C cooperative-vehicle-infrastructure folder")
ap.add_argument("--out", required=True)
opt = ap.parse_args()
ROOT, OUT = opt.dair_root, opt.out
os.makedirs(OUT, exist_ok=True)

veh = json.load(open(f"{ROOT}/vehicle-side/data_info.json"))
v2b = {e["pointcloud_path"].split("/")[-1].replace(".pcd", ""): int(e["batch_id"]) for e in veh}
coop = json.load(open(f"{ROOT}/cooperative/data_info.json"))
coop_ids = [e["vehicle_image_path"].split("/")[-1].replace(".jpg", "") for e in coop]

by_scene = defaultdict(list)
for cid in coop_ids:
    by_scene[v2b[cid]].append(cid)
for s in by_scene:
    by_scene[s] = sorted(by_scene[s])
scenes = sorted(by_scene.keys())
print(f"{len(coop_ids)} coop frames over {len(scenes)} scenes")

usable = [s for s in scenes if len(by_scene[s]) >= 20]
usable_sorted = sorted(usable, key=lambda s: len(by_scene[s]))
N_HELDOUT = 25
heldout_scenes = sorted(usable_sorted[:N_HELDOUT])
train_scenes = sorted([s for s in scenes if s not in set(heldout_scenes)])
assert len(heldout_scenes) == N_HELDOUT, len(heldout_scenes)
cal_scenes = heldout_scenes[0::2]
test_scenes = heldout_scenes[1::2]

val_candidates = sorted([s for s in train_scenes if len(by_scene[s]) >= 60], key=lambda s: len(by_scene[s]))
mid = len(val_candidates) // 2
val_scenes = sorted(val_candidates[mid - 1:mid + 2])
train_only = sorted([s for s in train_scenes if s not in set(val_scenes)])


def dump(name, ss):
    fr = [fid for s in ss for fid in by_scene[s]]
    p = f"{OUT}/{name}.json"
    json.dump(fr, open(p, "w"))
    print(f"  {p}: {len(fr)} frames / {len(ss)} scenes")


dump("dair_train", train_only)
dump("dair_val", val_scenes)
dump("dair_trainval", train_scenes)
dump("dair_heldout", heldout_scenes)
dump("dair_cal", cal_scenes)
dump("dair_test", test_scenes)

assert not (set(train_scenes) & set(heldout_scenes)), "leak train/heldout"
assert all(len(by_scene[s]) >= 20 for s in heldout_scenes)
print("train scenes:", train_only)
print("val scenes:", val_scenes)
print("heldout scenes:", heldout_scenes)
