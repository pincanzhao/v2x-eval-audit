#!/usr/bin/env bash
# Train the models used in the paper (one GPU each; run them one at a time or in parallel).
# Usage: bash run/10_train.sh <name>      where <name> is one of the keys below, or "all".
# Checkpoints land in <checkout>/opencood/logs/<config name>_<timestamp>/.
#
# No global random seed is set by either training script, so a re-run will not be bit-identical.
# Our two independent V2X-ViT runs on the official protocol differ by 1.3 mAP@0.5 (40.3 vs 39.0).
set -euo pipefail
: "${COALIGN_DIR:?source run/env.sh first}"; : "${V2XREAL_DIR:?}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

coalign() {  # CoAlign-derived pipeline: V2X-Sim, DAIR-V2X, V2X-Real ad-hoc protocol
  (cd "$COALIGN_DIR" && PYTHONPATH="${CV2_STUB:+$CV2_STUB:}$COALIGN_DIR" \
     python opencood/tools/train.py -y "opencood/hypes_yaml/audit/$1.yaml")
}
official() {  # official V2X-Real code: official protocol
  (cd "$V2XREAL_DIR" && PYTHONPATH="${CV2_STUB:+$CV2_STUB:}$V2XREAL_DIR" \
     python opencood/tools/train.py --hypes_yaml "opencood/hypes_yaml/audit/$1.yaml")
}

case "${1:?name or all}" in
  v2xsim_baseline)      coalign v2xsim_baseline_posenoise ;;      # Table 1, Section 4 probes, Fig 1 (solid line)
  dair_baseline)        coalign dair_resplit49_baseline_posenoise ;;  # Section 6.1 (+7.1)
  v2xreal_adhoc_subset) coalign v2xreal_adhoc_subset ;;           # Section 5.1 (+1.6), Table 2 "subset"
  v2xreal_adhoc_full)   coalign v2xreal_adhoc_full ;;             # Table 2 "fully trained", 30 epochs, batch 6
  v2xreal_v2xvit_run1)  official v2xvit_run1 ;;                   # Fig 2, Section 6.2
  v2xreal_v2xvit_run2)  official v2xvit_run2 ;;                   # Fig 2 caption: second run (39.0)
  v2xreal_fcooper)      official fcooper ;;
  v2xreal_attfuse)      official attfuse ;;
  v2xreal_late)         official late ;;
  all) for n in v2xsim_baseline dair_baseline v2xreal_adhoc_subset v2xreal_adhoc_full \
                v2xreal_v2xvit_run1 v2xreal_v2xvit_run2 v2xreal_fcooper v2xreal_attfuse v2xreal_late; do
         bash "$0" "$n"; done ;;
  *) echo "unknown model: $1"; exit 1 ;;
esac
