#!/usr/bin/env python3
"""
FIT STAGE of the experimental analysis.

The R1 fits of this analysis are the SAVED results of the published analysis (shipped in
data/experimental/fitting/). This stage does NOT run a new fit: it copies those results, unchanged,
into a NEW run folder and records exactly what was used. The figure scripts then read that run folder.

Why no new fit: the peak-model fit (fitting.py of the original analysis, not in this repository) was run with settings that were edited
by hand over time, so a new fit does not reproduce the saved numbers. See README.md ("About the fit results").

    python 4_fit.py                      # -> outputs/experimental/fitting/runs/<timestamp>/
    python 4_fit.py --results-dir <dir>  # use your own <set>/global_fit_summary/*.csv instead of the shipped ones
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import copy_fit_results, load_cfg, new_dir, sha256, user_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--results-dir", default=None,
                    help="folder with <set>/global_fit_summary/*.csv (default: the shipped saved results)")
    args = ap.parse_args()

    cfg = load_cfg("fitting", args.config)
    src = user_path(args.results_dir) if args.results_dir else cfg["fit_results_dir"]
    shipped = src == cfg["fit_results_dir"]

    run = new_dir(Path(cfg["runs_dir"]))
    print(f"[RUN] {run}")
    print("[FIT] Using the SAVED fit results" + (" (shipped with the repository)" if shipped else f" from {src}") +
          ".\n      No new fit is performed: the files are copied unchanged into this run folder.")

    copied = copy_fit_results(src, run / "fit_results", decays=True)
    manifest = {
        "stage": "fit",
        "mode": "saved results copied unchanged (no new fit)",
        "source": str(src),
        "shipped_reference_data": shipped,
        "created": datetime.now().isoformat(timespec="seconds"),
        "files": {str(f.relative_to(run / "fit_results")): sha256(f) for f in copied},
    }
    (run / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    (run / "FIT_LOG.txt").write_text(
        "Fit stage: saved fit results were copied unchanged; no new fit was performed.\n"
        f"Source: {src}\nFiles: {len(copied)} (sha256 in MANIFEST.json)\n")
    sets = sorted({f.relative_to(run / "fit_results").parts[0] for f in copied if f.parent != run / "fit_results"})
    for s in sets:
        n = sum(1 for f in copied if f.relative_to(run / "fit_results").parts[0] == s)
        print(f"  [copied] {s}: {n} files (R1 tables + per-window fit parameters)")
    print(f"\nDone. Make the figures from this run:\n  python 5_plot_r1_figures.py all --run {run} --save --no-show")


if __name__ == "__main__":
    main()
