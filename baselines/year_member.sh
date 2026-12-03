#!/bin/bash
# One member of the anneal kit's one-year reading (gate 1 v3, gate 3 v4, the WSP run's own measurement), unchanged code:
# 2017 from the SFNO development export tree, 2020 from its retest tree (thresholds of 2019, as the WSP retest).
#   year_member.sh CAND.pt|original START SEED OUT.json
# Environment:
#   WSP_EXPORTS  the SFNO export directory written by anneal/export.py, holding dev/, retest/, cache/, cache_retest/
#                (default: $WSP_ROOT/exports/sfno)
#   WSP_ROOT     project root, used only for the default of WSP_EXPORTS
#   PYTHON       interpreter with the model environment (default: python3)
set -eu
if [ -z "${WSP_EXPORTS:-}" ]; then
  : "${WSP_ROOT:?set WSP_EXPORTS (or WSP_ROOT) to locate the SFNO export trees}"
  WSP_EXPORTS=$WSP_ROOT/exports/sfno
fi
E=$WSP_EXPORTS
PY=${PYTHON:-python3}
C=$1; S=$2; SEED=$3; OUT=$4
case "$OUT" in /*) ;; *) OUT=$PWD/$OUT ;; esac
case "$C" in original|/*) ;; *) C=$PWD/$C ;; esac
if [ "${S:0:4}" = 2020 ]; then T=$E/retest; CA=$E/cache_retest; else T=$E/dev; CA=$E/cache; fi
if [ "$C" = original ]; then WHAT=--original; else WHAT="$(dirname "$C") --built"; fi
cd /tmp
LLMA_ROOT=$T ANNEAL_CACHE=$CA PYTHONDONTWRITEBYTECODE=1 "$PY" "$T/anneal/kit.py" panel $WHAT --short 0 \
  --year "$S" --year-steps 1460 --year-members $((SEED + 1)) --year-seeds "$SEED" --out "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
