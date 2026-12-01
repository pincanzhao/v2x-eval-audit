#!/usr/bin/env bash
# Build every data split used in the paper under $DATA_ROOT.
set -euo pipefail
: "${DATA_ROOT:?source run/env.sh first}"; : "${AUDIT_DIR:?}"
cd "$AUDIT_DIR"

# V2X-Sim 2.0: scene-level re-split, then add the roadside unit (agent id_0)
python data_prep/v2xsim_resplit.py --info_dir "$V2XSIM_INFO_DIR" --v2xsim_root "$V2XSIM_ROOT" \
    --out "$DATA_ROOT/v2xsim_resplit"
python data_prep/v2xsim_add_rsu.py --v2xsim_root "$V2XSIM_ROOT" \
    --src "$DATA_ROOT/v2xsim_resplit" --out "$DATA_ROOT/v2xsim_resplit_rsu"

# DAIR-V2X-C: the configs expect the dataset at $DATA_ROOT/dair_v2x/cooperative-vehicle-infrastructure
mkdir -p "$DATA_ROOT/dair_v2x"
[ -e "$DATA_ROOT/dair_v2x/cooperative-vehicle-infrastructure" ] || \
    ln -s "$DAIR_ROOT" "$DATA_ROOT/dair_v2x/cooperative-vehicle-infrastructure"
# We ship the exact frame lists used in the paper. To regenerate them instead, run
#   data_prep/dair_resplit49.py and data_prep/dair_filter_splits.py, then compare.
mkdir -p "$DATA_ROOT/dair_v2x_resplit49"
cp data_prep/splits/dair_resplit49/*.json "$DATA_ROOT/dair_v2x_resplit49/"

# V2X-Real (LiDAR-128 archives): train / val / test, the train1 subset and the paired test scene
bash data_prep/v2xreal_layout.sh "$V2XREAL_ZIPS" "$DATA_ROOT"
