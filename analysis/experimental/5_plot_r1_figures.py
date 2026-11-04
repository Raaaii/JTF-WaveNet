#!/usr/bin/env python3
"""
Draw the experimental fit figures.
them their data folder and saves every figure they draw as an SVG.

    python 5_plot_r1_figures.py --list                           # all figures and their file names
    python 5_plot_r1_figures.py all                              # every figure -> saved as SVG in a new folder
    python 5_plot_r1_figures.py final_figure                     # one figure
    python 5_plot_r1_figures.py profiles sigma_correlation       # several
    python 5_plot_r1_figures.py final_figure --show              # saved AND opened in a window
    python 5_plot_r1_figures.py final_figure --show --no-save    # only look at it, write nothing
    python 5_plot_r1_figures.py all --run <run folder from 4_fit.py>

Data: the saved fit results (shipped), or <run>/fit_results with --run.
Output: a NEW folder  figures_<timestamp>/  (inside the run with --run, otherwise in out_dir) with one clearly named
.svg per figure (see --list for the names) and the table the scripts write (tables/). Nothing is overwritten.
The scripts work on a temporary copy of the data, so the shipped files are never opened for writing.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
import shutil
import tempfile
from pathlib import Path

import matplotlib

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
HERE = Path(__file__).resolve().parent
from lib.common import copy_fit_results, expand_merged_300, load_cfg, new_dir, user_path

# selection name -> (script, what it shows, [file name of each figure the script draws, in order])
# 210 = the 150 ms sample, 300 = the 30 ms sample ("R1 @ 150 ms" / "R1 @ 30 ms" in the plots).
FIGURES = {
    "final_figure": ("figure.py",
        "Final figure: R1 correlation 210 vs 300 (raw, predicted) and sigma comparison",
        ["final_figure"]),
    "profiles": ("all_profiles.py",
        "NMRD profiles (R1 vs field) of every peak: raw and predicted (reconstructed) panels, one figure per sample",
        ["profiles_210_raw_and_predicted", "profiles_300_raw_and_predicted"]),
    "r1_correlation": ("both_r1_correlations.py",
        "R1 correlation 210 vs 300: raw (a) and predicted (b)",
        ["r1_correlation_210_vs_300_raw_and_predicted"]),
    "r1_correlation_raw_details": ("pred_r1_correlation.py",
        "R1 correlation 210 vs 300 of the RAW fits: all peaks, log-log with MPD bands, per peak, residual histogram (+ merged csv)",
        ["r1_correlation_210_vs_300_raw_all_peaks", "r1_correlation_210_vs_300_raw_loglog_MPD_bands",
         "r1_correlation_210_vs_300_raw_per_peak", "r1_correlation_210_vs_300_raw_residual_histogram"]),
    "r1_correlation_supplementary": ("sup_r1.py",
        "Supplementary R1 correlation 210 vs 300: raw and predicted (linear + log-log), then per peak raw, per peak predicted",
        ["r1_correlation_supplementary_raw_and_predicted_linear_loglog", "r1_correlation_supplementary_raw_per_peak",
         "r1_correlation_supplementary_predicted_per_peak"]),
    "sigma_correlation": ("all_sigma_corr.py",
        "Correlation of the R1 fit errors sigma(R1): raw vs predicted, 210 and 300",
        ["sigma_correlation_raw_and_predicted"]),
    "sigma_correlation_supplementary": ("sup_sigma.py",
        "Supplementary sigma(R1) comparison, raw vs predicted",
        ["sigma_correlation_supplementary"]),
}


def run_one(name: str, work: Path, out: Path | None, show: bool) -> int:
    script = HERE / "original_scripts" / FIGURES[name][0]
    file_names = FIGURES[name][2]
    import matplotlib.pyplot as plt

    counter = [0]
    real_show = plt.show

    def hook(*a, **k):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            counter[0] += 1
            if out is not None:
                stem = file_names[counter[0] - 1] if counter[0] <= len(file_names) else f"{name}_{counter[0]}"
                fig.savefig(out / f"{stem}.svg")
        if show:
            real_show(*a, **k)
        plt.close("all")

    # some scripts also write png files themselves: only SVG is saved
    from matplotlib.figure import Figure
    real_savefig = Figure.savefig

    def svg_only(self, fname, *a, **k):
        if str(fname).lower().endswith((".png", ".pdf", ".jpg", ".jpeg", ".tif", ".tiff")):
            return None
        return real_savefig(self, fname, *a, **k)

    Figure.savefig = svg_only
    plt.show = hook
    matplotlib.rc_file_defaults()     # every script starts from clean matplotlib settings, like a fresh run
    plt.close("all")
    cwd = os.getcwd()
    os.chdir(work)
    sys.argv = [str(script)]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        os.chdir(cwd)
        Figure.savefig = real_savefig
        plt.show = real_show
        plt.close("all")
    return counter[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="figure name(s) or 'all' (see --list)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="run folder from 4_fit.py (default: the shipped saved results)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--show", action="store_true", help="also open every figure in a window")
    ap.add_argument("--no-save", action="store_true", help="do not write files (use together with --show)")
    ap.add_argument("--save", action="store_true", help=argparse.SUPPRESS)      # old options: saving is the default,
    ap.add_argument("--no-show", action="store_true", help=argparse.SUPPRESS)   # windows only with --show
    args = ap.parse_args()
    save, show = not args.no_save, args.show and not args.no_show

    if args.list or not args.names:
        print("Figures:")
        for k, (s, d, files) in FIGURES.items():
            print(f"  {k}\n      {d}\n      files: {', '.join(files)}")
        return
    names = list(FIGURES) if "all" in args.names else args.names
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise SystemExit(f"Unknown figure(s): {unknown}. See --list.")
    if not save and not show:
        raise SystemExit("--no-save only makes sense together with --show")
    if not show:
        matplotlib.use("Agg")

    cfg = load_cfg("fitting", args.config)
    if args.run:
        run = user_path(args.run)
        src, parent = run / "fit_results", run
        if not src.is_dir():
            raise SystemExit(f"{run} is not a run folder made by 4_fit.py (no fit_results/ inside)")
    else:
        run, src, parent = None, cfg["fit_results_dir"], Path(cfg["out_dir"])

    out = new_dir(parent, "figures_") if save else None
    tmp = tempfile.TemporaryDirectory()
    work = Path(tmp.name)
    copy_fit_results(src, work)                       # scripts work on a temporary copy, never on the shipped files
    expand_merged_300(work)                           # 300_predictions: rebuild the table the scripts read (config.json "tables")
    (work / "correlation_plots").mkdir(exist_ok=True)  # some scripts write their csv here
    if out:
        print(f"[SAVE] {out}")

    for n in names:
        print(f"[FIGURE] {n}: {FIGURES[n][1]}")
        k = run_one(n, work, out, show)
        print(f"         {k} figure(s)")
    if out:                                           # tables the scripts wrote (e.g. the merged R1 table)
        tables = sorted((work / "correlation_plots").glob("*.csv"))
        if tables:
            (out / "tables").mkdir()
            for t in tables:
                shutil.copy2(t, out / "tables" / t.name)
    tmp.cleanup()


if __name__ == "__main__":
    main()
