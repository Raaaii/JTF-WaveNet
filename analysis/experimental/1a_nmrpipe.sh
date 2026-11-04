#!/usr/bin/env bash
# STAGE 1a: Bruker raw data -> phased FIDs (NMRPipe).
#
#   bash analysis/experimental/1a_nmrpipe.sh FIRST LAST        e.g.  bash 1a_nmrpipe.sh 300 328
#
# Reads    data/raw/experimental/bruker/<n>/            (the Bruker experiment folders, with 'ser'; NOT in git)
# Writes   data/raw/experimental/phased_fids/<n>/fid_phased.fid
# NMRPipe commands: nmrpipe/fid.com (Bruker -> pipe format) and nmrpipe/process.com (phasing; edit p0 / p1 there).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RAW_DIR="$REPO/data/raw/experimental/bruker"
PROC_DIR="$REPO/data/raw/experimental/phased_fids"
NMRPIPE_DIR="$HERE/nmrpipe"

FIRST="${1:?usage: bash 1a_nmrpipe.sh FIRST LAST}"
LAST="${2:?usage: bash 1a_nmrpipe.sh FIRST LAST}"

mkdir -p "$PROC_DIR"

for i in $(seq "$FIRST" "$LAST"); do
  SRC="$RAW_DIR/$i"
  DST="$PROC_DIR/$i"

  if [[ -d "$SRC" ]]; then
    echo "==> Processing $i"
    mkdir -p "$DST"
    rsync -a "$SRC/" "$DST/"
    cp "$NMRPIPE_DIR/fid.com" "$NMRPIPE_DIR/process.com" "$DST/"
    (
      cd "$DST"
      tcsh "./fid.com"
      tcsh "./process.com"
    )
  else
    echo "[SKIP] Missing dir: $SRC"
  fi
done

echo "Done. Phased FIDs are in: $PROC_DIR/<n>/fid_phased.fid   (next: python 1b_organize_fids.py)"
