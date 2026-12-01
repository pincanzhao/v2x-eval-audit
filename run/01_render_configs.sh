#!/usr/bin/env bash
# Copy the configs into the two checkouts, replacing the <DATA_ROOT> placeholder.
set -euo pipefail
: "${DATA_ROOT:?source run/env.sh first}"; : "${COALIGN_DIR:?}"; : "${V2XREAL_DIR:?}"; : "${AUDIT_DIR:?}"
render() {  # $1 source dir, $2 destination dir
  mkdir -p "$2"
  for f in "$1"/*.yaml; do
    python - "$f" "$2/$(basename "$f")" <<'EOF'
import os, sys
src, dst = sys.argv[1], sys.argv[2]
open(dst, 'w').write(open(src).read().replace('<DATA_ROOT>', os.environ['DATA_ROOT'].rstrip('/')))
EOF
  done
}
render "$AUDIT_DIR/configs/coalign" "$COALIGN_DIR/opencood/hypes_yaml/audit"
render "$AUDIT_DIR/configs/v2x-real" "$V2XREAL_DIR/opencood/hypes_yaml/audit"
echo "configs written to opencood/hypes_yaml/audit/ in both checkouts"
