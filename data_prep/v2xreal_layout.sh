#!/usr/bin/env bash
# Build the V2X-Real folder layout used in the paper from the official LiDAR-128 archives
# (train1.zip ... train4.zip, val.zip, test.zip, downloaded from the V2X-Real website).
#
#   $DATA_ROOT/v2x-real/lidar128/train/<scene>          all 48 training scenes (6,282 frames)
#   $DATA_ROOT/v2x-real/lidar128/val/<scene>            6 validation scenes (717 frames)
#   $DATA_ROOT/v2x-real/lidar128/test/<scene>           14 test scenes
#   $DATA_ROOT/v2x-real/lidar128/train1_subset/<scene>  symlinks: the 12 scenes of train1.zip
#                                                       (1,829 frames; the "subset-trained" model)
#   $DATA_ROOT/v2x-real/lidar128/test_paired/<scene>    symlink: the one test scene that contains
#                                                       both partner-poor and partner-rich frames
#
# Usage: bash data_prep/v2xreal_layout.sh /path/to/v2xreal_zips "$DATA_ROOT"
set -euo pipefail
ZIPS=${1:?folder with train1.zip ... test.zip}
OUT=${2:?DATA_ROOT}/v2x-real/lidar128
mkdir -p "$OUT/train" "$OUT/train1_subset" "$OUT/test_paired"

for z in train1 train2 train3 train4; do
  unzip -q -n "$ZIPS/$z.zip" -d "$OUT/train"      # these archives hold <scene>/... at top level
done
unzip -q -n "$ZIPS/val.zip" -d "$OUT"              # creates $OUT/val/<scene>
unzip -q -n "$ZIPS/test.zip" -d "$OUT"             # creates $OUT/test/<scene>

# training subset = the scenes contained in train1.zip
for s in $(unzip -Z1 "$ZIPS/train1.zip" | cut -d/ -f1 | sort -u); do
  ln -sfn "$OUT/train/$s" "$OUT/train1_subset/$s"
done
ln -sfn "$OUT/test/2023-04-03-18-28-32_22_0" "$OUT/test_paired/2023-04-03-18-28-32_22_0"

echo "train scenes:        $(ls "$OUT/train" | wc -l)   (expected 48)"
echo "train1_subset scenes: $(ls "$OUT/train1_subset" | wc -l)   (expected 12)"
echo "val scenes:          $(ls "$OUT/val" | wc -l)   (expected 6)"
echo "test scenes:         $(ls "$OUT/test" | wc -l)   (expected 14)"
