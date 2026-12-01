#!/usr/bin/env bash
# Reproduce every number in the paper from trained models. Each block prints the values to compare
# with results/EXPECTED.md. Run dirs are found automatically (latest <name>_<timestamp> under
# opencood/logs/); override any of them with the RUN_* variables below.
#
# Usage: bash run/20_evaluate.sh [finding1|finding2|finding3|figures|all]
set -euo pipefail
: "${DATA_ROOT:?source run/env.sh first}"; : "${COALIGN_DIR:?}"; : "${V2XREAL_DIR:?}"; : "${AUDIT_DIR:?}"
L=$DATA_ROOT/v2x-real/lidar128

latest() { ls -dt "$1/opencood/logs/$2"_*/ 2>/dev/null | head -1 | sed 's#/$##'; }
RUN_V2XSIM_BASELINE=${RUN_V2XSIM_BASELINE:-$(latest "$COALIGN_DIR" v2xsim_rsu_v2xvit_withnoise)}
RUN_DAIR=${RUN_DAIR:-$(latest "$COALIGN_DIR" dair_resplit49_v2xvit_noise)}
RUN_ADHOC_SUBSET=${RUN_ADHOC_SUBSET:-$(latest "$COALIGN_DIR" v2xreal_pointpillar_v2xvit)}
RUN_ADHOC_FULL=${RUN_ADHOC_FULL:-$(latest "$COALIGN_DIR" v2xreal_v2xvit_fullclean)}
RUN_OFF_V2XVIT1=${RUN_OFF_V2XVIT1:-$(latest "$V2XREAL_DIR" point_pillar_v2xvit)}
RUN_OFF_V2XVIT2=${RUN_OFF_V2XVIT2:-$(latest "$V2XREAL_DIR" vc_v2xvit_s2)}
RUN_OFF_FCOOPER=${RUN_OFF_FCOOPER:-$(latest "$V2XREAL_DIR" vc_fcooper)}
RUN_OFF_ATTFUSE=${RUN_OFF_ATTFUSE:-$(latest "$V2XREAL_DIR" vc_attfuse)}
RUN_OFF_LATE=${RUN_OFF_LATE:-$(latest "$V2XREAL_DIR" vc_late)}

PY_CO="${CV2_STUB:+$CV2_STUB:}$COALIGN_DIR"
PY_OFF="${CV2_STUB:+$CV2_STUB:}$V2XREAL_DIR"
co()  { (cd "$COALIGN_DIR" && PYTHONPATH="$PY_CO" python "$@"); }
off() { (cd "$V2XREAL_DIR" && PYTHONPATH="$PY_OFF" python "$@"); }

finding1() {   # Section 4, V2X-Sim
  echo "== Table 1 rows 1-3 and >30 m (validation split, 500 frames)"
  co "$AUDIT_DIR/scripts/v2xsim/agent_ablation.py" --model_dir "$RUN_V2XSIM_BASELINE"
  echo "== Table 1 rows 4-6: corrupted partner and trust gates (validation split)"
  co "$AUDIT_DIR/scripts/v2xsim/adversarial_partner.py" --model_dir "$RUN_V2XSIM_BASELINE"
  echo "== Section 4.3: trust-score AUROC (validation split, 200 frames)"
  co "$AUDIT_DIR/scripts/v2xsim/trust_auroc.py" --model_dir "$RUN_V2XSIM_BASELINE"
  echo "== Section 4.1: visibility analysis (validation split, first 150 frames; CPU)"
  python "$AUDIT_DIR/scripts/v2xsim/visibility_share.py" --info_pkl "$DATA_ROOT/v2xsim_resplit_rsu/v2xsim_val.pkl"
  echo "== Figure 1: pose-noise sweep (test split, 2,500 frames)"
  co opencood/tools/inference_w_noise.py --model_dir "$RUN_V2XSIM_BASELINE" --fusion_method intermediate
  python "$AUDIT_DIR/scripts/v2xsim/pose_sweep_table.py" "$RUN_V2XSIM_BASELINE"
}

finding2() {   # Section 5, V2X-Real
  echo "== Section 5.1: ad-hoc protocol cooperation gain (validation split)"
  co "$AUDIT_DIR/scripts/v2xreal_adhoc/coop_gain.py" --model_dir "$RUN_ADHOC_SUBSET"
  echo "== Table 2 (ad-hoc protocol; test-time pose noise as in the paper)"
  co "$AUDIT_DIR/scripts/v2xreal_adhoc/stratified_gain.py" --model_dir "$RUN_ADHOC_SUBSET" --data_dir "$L/val"
  co "$AUDIT_DIR/scripts/v2xreal_adhoc/stratified_gain.py" --model_dir "$RUN_ADHOC_SUBSET" --data_dir "$L/test"
  co "$AUDIT_DIR/scripts/v2xreal_adhoc/stratified_gain.py" --model_dir "$RUN_ADHOC_SUBSET" --data_dir "$L/test_paired"
  co "$AUDIT_DIR/scripts/v2xreal_adhoc/stratified_gain.py" --model_dir "$RUN_ADHOC_FULL" --data_dir "$L/test"
  co "$AUDIT_DIR/scripts/v2xreal_adhoc/stratified_gain.py" --model_dir "$RUN_ADHOC_FULL" --data_dir "$L/test_paired"
  echo "== Section 5.2: confound statistics (CPU)"
  python "$AUDIT_DIR/scripts/v2xreal_adhoc/confound_stats.py" --data_dir "$L/val"
  python "$AUDIT_DIR/scripts/v2xreal_adhoc/confound_stats.py" --data_dir "$L/test"
}

official_test_eval() {  # $1 run dir, $2 fusion method; evaluates on the TEST split
  python - "$1/config.yaml" "$L/test" <<'EOF'
import re, sys
p, test = sys.argv[1], sys.argv[2]
t = open(p).read()
t = re.sub(r'^validate_dir:.*$', f'validate_dir: "{test}"', t, flags=re.M)
open(p, 'w').write(t)
EOF
  off opencood/tools/inference.py --model_dir "$1" --fusion_method "$2"
}

finding3() {   # Section 6
  echo "== Section 6.1: DAIR-V2X (held-out split, first 1,201 frames)"
  co "$AUDIT_DIR/scripts/dair/coop_gain.py" --model_dir "$RUN_DAIR"
  echo "== Section 6.2: official protocol, test split stratified by partners"
  off "$AUDIT_DIR/scripts/v2xreal_official/stratified_eval.py" --model_dir "$RUN_OFF_V2XVIT1" --test_dir "$L/test"
}

figures() {
  echo "== Figure 2: official protocol, test split"
  official_test_eval "$RUN_OFF_V2XVIT1" intermediate
  official_test_eval "$RUN_OFF_V2XVIT2" intermediate
  official_test_eval "$RUN_OFF_FCOOPER" intermediate
  official_test_eval "$RUN_OFF_ATTFUSE" intermediate
  official_test_eval "$RUN_OFF_LATE" late
  python "$AUDIT_DIR/scripts/v2xreal_official/summarize_eval.py" \
      "$RUN_OFF_V2XVIT1" "$RUN_OFF_V2XVIT2" "$RUN_OFF_FCOOPER" "$RUN_OFF_ATTFUSE" "$RUN_OFF_LATE"
  echo "== Figure 3: partners within 70 m, validation split (CPU)"
  python "$AUDIT_DIR/scripts/v2xreal_data/partner_histogram.py" --data_dir "$L/val"
}

case "${1:-all}" in
  finding1) finding1 ;; finding2) finding2 ;; finding3) finding3 ;; figures) figures ;;
  all) finding1; finding2; finding3; figures ;;
  *) echo "usage: $0 [finding1|finding2|finding3|figures|all]"; exit 1 ;;
esac
