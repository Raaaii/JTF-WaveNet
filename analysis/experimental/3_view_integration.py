#!/usr/bin/env python3
"""
See what the integration does, for one experiment (= one magnetic field).

For every delay it shows the peak window of the spectrum, the baseline that is subtracted
(dashed; grey bands = the points the baseline is fitted through) and the integrated area (shaded).
Underneath: the resulting decay curve with the exp(-R1 t) fit.

Nothing is written unless you pass --save, and then always into a new folder.
You can try other settings without touching config.json:

    python 3_view_integration.py                                   # experiment + molecule from config.json
    python 3_view_integration.py --molecule histidine --experiment 312
    python 3_view_integration.py --window 3.0 3.4 --baseline-points 30     # any ppm window you want to try
    python 3_view_integration.py --kind raw --predictions-dir <folder with pred_/nf_ .npy>
    python 3_view_integration.py --save --no-show
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from lmfit import Model

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import add_data_args, apply_data_args, load_cfg, load_ppm_axis, new_dir, predict_delay_tags, read_fields
import importlib.util

_spec = importlib.util.spec_from_file_location("integrate", Path(__file__).resolve().parent / "3_integrate.py")
_integrate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_integrate)                  # 3_integrate.py: the same integration code, so the view shows what is integrated
exp_decay, fit_baseline, load_spectra = _integrate.exp_decay, _integrate.fit_baseline, _integrate.load_spectra

COLORS = {"pred": (0.6, 0.4, 0.85), "raw": (0.4, 0.75, 0.4)}
NAMES = {"pred": "Model prediction", "raw": "Shuttled input (no ML)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    add_data_args(ap)
    ap.add_argument("--experiment", type=int, default=None, help="experiment number (default: 'experiment' in config.json)")
    ap.add_argument("--molecule", default=None, help="molecule from config.json (default: the first one)")
    ap.add_argument("--window", type=float, nargs=2, metavar=("LOW", "HIGH"), default=None, help="ppm window, overrides the molecule's")
    ap.add_argument("--baseline-points", type=int, default=None, help="points at each edge used for the baseline")
    ap.add_argument("--kind", choices=["pred", "raw", "both"], default="both")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")

    cfg = apply_data_args(load_cfg("integration", args.config), args)
    pred_dir = cfg["predictions_dir"]
    exp = args.experiment or int(cfg["experiment"])
    mol = args.molecule or next(iter(cfg["molecules"]))
    window = args.window or cfg["molecules"][mol]["window_ppm"]
    n_base = args.baseline_points or int(cfg["molecules"][mol]["baseline_points"])
    kinds = ["pred", "raw"] if args.kind == "both" else [args.kind]
    times = np.array(cfg["decay_times_s"])
    field = read_fields(cfg["fields_file"]).get(exp, float("nan"))

    spectra = load_spectra(pred_dir, exp, cfg, predict_delay_tags(cfg))
    if spectra is None:
        raise SystemExit(f"No complete pred_/nf_ files for experiment {exp} in {pred_dir}")

    ppm_axis = np.flip(load_ppm_axis(cfg))
    sel = (ppm_axis < window[1]) & (ppm_axis > window[0])
    ppm = ppm_axis[sel]
    if 2 * n_base > sel.sum():
        raise SystemExit(f"--baseline-points {n_base} is too large for a window of {sel.sum()} points")
    order = np.argsort(times)             # show delays in time order
    n = len(times)

    fig = plt.figure(figsize=(1.9 * n, 2.4 * len(kinds) + 3.2), layout="constrained")
    gs = fig.add_gridspec(len(kinds) + 1, n, height_ratios=[1] * len(kinds) + [1.3])
    fig.suptitle(f"Integration: experiment {exp} ({field:.3f} T), {mol if not args.window else 'custom window'} "
                 f"{window[0]}–{window[1]} ppm, baseline = {n_base} points per edge", fontsize=10)

    ax_dec = fig.add_subplot(gs[-1, : n // 2])
    ax_dec.set_xlabel("Delay (s)")
    ax_dec.set_ylabel("Integral (normalised)")

    for r, kind in enumerate(kinds):
        sums = []
        for col, k in enumerate(order):
            y = spectra[kind][k][sel]
            base = fit_baseline(ppm, y, n_base)
            sums.append(np.sum(y - base))
            ax = fig.add_subplot(gs[r, col])
            ax.axvspan(ppm[:n_base].max(), ppm[:n_base].min(), color="0.85", lw=0)
            ax.axvspan(ppm[-n_base:].max(), ppm[-n_base:].min(), color="0.85", lw=0)
            ax.fill_between(ppm, base.real, y.real, color=COLORS[kind], alpha=0.35, lw=0)
            ax.plot(ppm, y.real, color=COLORS[kind], lw=1)
            ax.plot(ppm, base.real, "k--", lw=0.8)
            ax.set_xlim(window[1], window[0])
            ax.set_title(f"t = {times[k]:.3f} s", fontsize=7)
            ax.tick_params(labelsize=6)
            if col == 0:
                ax.set_ylabel(NAMES[kind], fontsize=7)
            if r == len(kinds) - 1:
                ax.set_xlabel("ppm", fontsize=7)
        sums = np.array(sums)                      # in time order
        # fit exactly like 3_integrate.py: original delay order
        orig = np.empty_like(sums); orig[order] = sums
        norm = orig / np.max(orig)
        res = Model(exp_decay).fit(norm, Model(exp_decay).make_params(R1=7), t=times)
        tt = np.linspace(times.min(), times.max(), 200)
        ax_dec.scatter(times, np.abs(norm), color=COLORS[kind], edgecolor="k", s=30, zorder=2)
        ax_dec.plot(tt, exp_decay(tt, res.params["R1"].value), color=COLORS[kind], lw=2, zorder=1,
                    label=f"{NAMES[kind]}: R$_1$ = {res.params['R1'].value:.3f} s$^{{-1}}$")
    ax_dec.legend(frameon=False, fontsize=7)
    ax_dec.spines[["top", "right"]].set_visible(False)

    if args.save:
        out = new_dir(Path(cfg["out_dir"]), "integration_view_")
        fig.savefig(out / "integration.svg")
        print(f"[SAVE] {out}")
    if not args.no_show:
        print("[SHOW] close the window to continue (add --save to write files)")
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
