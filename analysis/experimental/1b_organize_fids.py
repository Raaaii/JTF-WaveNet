#!/usr/bin/env python3
"""
STAGE 1b: collect the phased FIDs as  <fids_dir>/vd<n>/fid_phased.fid  (the layout 2_predict.py reads).

    python analysis/experimental/1b_organize_fids.py                   # experiments from analysis/config.json (processing -> experiments)
    python analysis/experimental/1b_organize_fids.py --first 210 --last 238

Reads  processing -> phased_dir   (data/raw/experimental/phased_fids/<n>/fid_phased.fid)
Writes processing -> fids_dir     (data/raw/experimental/organized_fids_300-329/vd<n>/fid_phased.fid); existing files are never overwritten (--overwrite)
The high-field reference FID (hf.fid) must be copied into fids_dir by hand.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import load_cfg


def main():
    cfg = load_cfg("processing")
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=cfg["experiments"][0])
    ap.add_argument("--last", type=int, default=cfg["experiments"][1])
    ap.add_argument("--overwrite", action="store_true", help="replace organized FIDs that already exist")
    args = ap.parse_args()

    source_root, target_root = Path(cfg["phased_dir"]), Path(cfg["fids_dir"])
    if not source_root.is_dir():
        raise SystemExit(
            f"No phased FIDs found: {source_root} does not exist.\n"
            f"They are written by stage 1a (bash 1a_nmrpipe.sh {args.first} {args.last}), which needs the Bruker raw data in {cfg['bruker_dir']}.\n"
            f"If the organized FIDs already exist ({target_root}), you can go straight to stage 2 (python 2_predict.py).")

    copied = skipped = missing = 0
    for i in range(args.first, args.last + 1):
        src = source_root / str(i) / "fid_phased.fid"
        dst = target_root / f"vd{i}" / "fid_phased.fid"
        if not src.is_file():
            print(f"[MISSING] {src}")
            missing += 1
        elif dst.exists() and not args.overwrite:
            print(f"[SKIP] already organized: {dst}   (--overwrite to replace)")
            skipped += 1
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"Copied: {src} -> {dst}")
            copied += 1
    print(f"\n{copied} copied, {skipped} skipped (already there), {missing} missing, in {target_root}")


if __name__ == "__main__":
    main()
