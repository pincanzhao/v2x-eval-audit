#!/usr/bin/env bash
# Fetch the two upstream codebases at the exact commits used in the paper, apply our patches and
# build their Cython extension. Upstream code is NOT redistributed in this repository: it is
# obtained from the original authors and remains under their licenses.

set -euo pipefail
: "${COALIGN_DIR:?source run/env.sh first}"; : "${V2XREAL_DIR:?}"; : "${AUDIT_DIR:?}"
COALIGN_COMMIT=64d1987affe4fb881c439cc498c30ab01bec67e8
V2XREAL_COMMIT=2b8acd5c15b22fdb47326e30b8805e172d9b1259
P=$AUDIT_DIR/patches

if [ ! -d "$COALIGN_DIR/.git" ]; then git clone https://github.com/yifanlu0227/CoAlign.git "$COALIGN_DIR"; fi
git -C "$COALIGN_DIR" checkout -q "$COALIGN_COMMIT"
git -C "$COALIGN_DIR" apply "$P/coalign/01-audit-core.patch"
git -C "$COALIGN_DIR" apply "$P/coalign/02-noise-sweep.patch"

if [ ! -d "$V2XREAL_DIR/.git" ]; then git clone https://github.com/ucla-mobility/V2X-Real.git "$V2XREAL_DIR"; fi
git -C "$V2XREAL_DIR" checkout -q "$V2XREAL_COMMIT"
git -C "$V2XREAL_DIR" apply "$P/v2x-real/01-numpy2-compat.patch"

# Both codebases ship a package called `opencood`; do not pip-install them into one environment.
# We select one at a time through PYTHONPATH (see the run/ scripts).
(cd "$COALIGN_DIR" && python opencood/utils/setup.py build_ext --inplace)
(cd "$V2XREAL_DIR" && python opencood/utils/setup.py build_ext --inplace)
echo "done: CoAlign @ ${COALIGN_COMMIT:0:7}, V2X-Real @ ${V2XREAL_COMMIT:0:7}"
