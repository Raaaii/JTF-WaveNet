#!/usr/bin/env python3
"""
LOOK BEFORE YOU INTEGRATE: one spectrum, the peak windows and the baseline that will be subtracted.

Top: the full spectrum with every molecule's window marked.
Bottom: one zoom per molecule: the baseline (dashed straight line through the grey edge bands),
the area that will be integrated (shaded) and its value.


    python 3_preview_integration.py --predictions-dir <your folder>              # first experiment, first delay
    python 3_preview_integration.py --predictions-dir <your folder> --experiment 312 --delay-index 3 --kind raw
    python 3_preview_integration.py --window 3.0 3.4 --baseline-points 30        # try another window (shipped example data)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import (add_data_args, apply_data_args, find_array, load_cfg, load_ppm_axis, make_ft, make_ft_pt,
                    new_dir, predict_delay_tags, read_fields)

# same colours as figure.py: histidine green, alanine purple
NAMED = {"histidine": (0.4, 0.75, 0.4), "alanine": (0.6, 0.4, 0.85)}
EXTRA = [(0.4, 0.6, 0.85), (0.85, 0.55, 0.40)]


def fit_baseline(x, y, n):
    coeffs = np.polyfit(np.concatenate((x[:n], x[-n:])), np.concatenate((y[:n], y[-n:])), 1)
    return np.polyval(coeffs, x)


def make_preview(cfg, spectrum, ppm_axis, molecules, title):
    """spectrum: complex spectrum on the 2x ppm grid; ppm_axis: matching (increasing-index) ppm values."""
    names = list(molecules)
    fig = plt.figure(figsize=(3.2 * max(len(names), 2), 5.6), layout="constrained")
    gs = fig.add_gridspec(2, len(names))
    fig.suptitle(title, fontsize=9)

    ax_full = fig.add_subplot(gs[0, :])
    ax_full.plot(ppm_axis, spectrum.real, color="0.25", lw=0.8)
    ax_full.set_xlim(ppm_axis.max(), ppm_axis.min())
    ax_full.set_xlabel("$^1$H (ppm)")
    ax_full.set_ylabel("Intensity (a.u.)")
    ax_full.set_title("Full spectrum, integration windows shaded", loc="left", fontsize=8)
    ax_full.spines[["top", "right"]].set_visible(False)

    for i, mol in enumerate(names):
        lo, hi = molecules[mol]["window_ppm"]
        n = int(molecules[mol]["baseline_points"])
        color = NAMED.get(mol, EXTRA[i % len(EXTRA)])
        ax_full.axvspan(lo, hi, color=color, alpha=0.3, lw=0)
        ax_full.text((lo + hi) / 2, ax_full.get_ylim()[1], mol, color=color, ha="center", va="top", fontsize=7)

        sel = (ppm_axis < hi) & (ppm_axis > lo)
        ax = fig.add_subplot(gs[1, i])
        if 2 * n > sel.sum():
            ax.text(0.5, 0.5, f"baseline_points = {n} is too large\nfor a window of {sel.sum()} points",
                    ha="center", va="center", transform=ax.transAxes, fontsize=8, color="crimson")
            ax.set_axis_off()
            continue
        x, y = ppm_axis[sel], spectrum[sel]
        base = fit_baseline(x, y, n)
        area = np.sum(y - base)
        ax.axvspan(x[:n].max(), x[:n].min(), color="0.85", lw=0, label=f"baseline points ({n} per edge)")
        ax.axvspan(x[-n:].max(), x[-n:].min(), color="0.85", lw=0)
        ax.fill_between(x, base.real, y.real, color=color, alpha=0.35, lw=0, label="integrated area")
        ax.plot(x, y.real, color=color, lw=1.2, label="spectrum")
        ax.plot(x, base.real, "k--", lw=0.9, label="baseline")
        ax.set_xlim(hi, lo)
        ax.set_xlabel("ppm")
        ax.set_title(f"{mol}: {lo}–{hi} ppm\nintegral = {abs(area):.1f}", loc="left", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.set_ylabel("Intensity (a.u.)")
            ax.legend(frameon=False, fontsize=6, loc="upper right")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    add_data_args(ap)
    ap.add_argument("--experiment", type=int, default=None, help="experiment number (default: 'experiment' in config.json)")
    ap.add_argument("--delay-index", type=int, default=0, help="which delay (0 = first)")
    ap.add_argument("--kind", choices=["pred", "raw"], default="pred", help="model prediction or shuttled input")
    ap.add_argument("--molecule", default=None, help="only this molecule")
    ap.add_argument("--window", type=float, nargs=2, metavar=("LOW", "HIGH"), default=None,
                    help="custom ppm window (replaces the molecules)")
    ap.add_argument("--baseline-points", type=int, default=None)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")

    cfg = apply_data_args(load_cfg("integration", args.config), args)
    exp = args.experiment or int(cfg["experiment"])
    molecules = {args.molecule: cfg["molecules"][args.molecule]} if args.molecule else dict(cfg["molecules"])
    if args.window:
        molecules = {"custom window": {"window_ppm": args.window,
                                       "baseline_points": args.baseline_points or 40}}
    elif args.baseline_points:
        molecules = {m: {**v, "baseline_points": args.baseline_points} for m, v in molecules.items()}

    kind_file = "pred" if args.kind == "pred" else "nf"
    path = find_array(cfg["predictions_dir"], kind_file, exp, args.delay_index, predict_delay_tags(cfg))
    if path is None:
        raise SystemExit(f"{kind_file}_vd{exp}_... (delay {args.delay_index}) not found in {cfg['predictions_dir']}")
    data = np.load(path)
    spectrum = make_ft_pt(data, cfg) if args.kind == "pred" else make_ft(data, cfg)
    ppm_axis = np.flip(load_ppm_axis(cfg))
    field = read_fields(cfg["fields_file"]).get(exp, float("nan"))
    t = cfg["decay_times_s"][args.delay_index]

    fig = make_preview(cfg, spectrum, ppm_axis, molecules,
                       f"Experiment {exp} ({field:.3f} T), delay {args.delay_index} (t = {t} s), "
                       f"{'model prediction' if args.kind == 'pred' else 'shuttled input'}   [{path.name}]")
    if args.save:
        out = new_dir(Path(cfg["out_dir"]), "preview_")
        fig.savefig(out / "preview.svg")
        print(f"[SAVE] {out}")
    if not args.no_show:
        print("[SHOW] close the window to continue (add --save to write files)")
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
