#!/usr/bin/env python3
"""Zoom on every peak of one FID, before and after FIDDLE, to tell baseline errors from phase distortion.

Each panel: real part only (before green, after purple). Read it like this:
  - phase distortion: antisymmetric (dispersive) tails, imaginary part of the peak grows, wings of opposite sign left and right;
  - baseline problem:  both wings shifted the same way (same sign, nonzero), imaginary part stays small.
The panel title gives the mean of the left and right wing (% of peak height) and the peak phase, before -> after.

    python 5_zoom_all_peaks.py [--experiment 300] [--delay 0] [--npeaks 24] [--no-show] [--no-save]
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import _finish, config, correct, mdir, method_key, parser, resolve_lambda, style
from lib.common import new_dir
from lib.deconvolution import read_fids, to_spectrum


GREEN, PURPLE = "#8fd19e", "#b79ce0"   # pastel


def wings(spec, ppm, i, half, gap):
    """Mean real value left/right of peak i (between gap and 2*gap points away), relative to the peak height."""
    h = spec.real[i]
    l, r = spec.real[max(i - 2 * gap, 0):max(i - gap, 1)], spec.real[i + gap:i + 2 * gap]
    return 100 * l.mean() / h, 100 * r.mean() / h


if __name__ == "__main__":
    ap = parser(__doc__, "fiddle")
    ap.add_argument("--experiment", type=int, default=300)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--npeaks", type=int, default=24, help="number of strongest peaks to show")
    ap.add_argument("--half-ppm", type=float, default=0.05, help="half width of each zoom (ppm)")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import find_peaks

    style(plt)
    key, cfg = method_key("fiddle", args), config(args)
    _, data, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{args.experiment}" / cfg["fid_name"])
    fid, ppm = data[args.delay], axis.ppm
    res, ref = correct(key, fid, axis, cfg, resolve_lambda(cfg, key))
    before, after = to_spectrum(fid), to_spectrum(res["corrected"])

    dppm = abs(ppm[1] - ppm[0])
    hw, gap = int(args.half_ppm / dppm), max(int(0.012 / dppm), 3)
    idx, _ = find_peaks(np.abs(before), height=np.abs(before).max() * 0.01, distance=max(int(0.03 / dppm), 1))
    idx = idx[np.argsort(-np.abs(before)[idx])][:args.npeaks]
    idx = idx[(idx > 2 * hw) & (idx < len(ppm) - 2 * hw)]
    idx = idx[np.argsort(ppm[idx])[::-1]]                      # left to right on the ppm axis

    nc = 4
    nr = int(np.ceil(len(idx) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.0 * nr), layout="constrained", squeeze=False)
    for a in axs.flat:
        a.axis("off")
    for a, i in zip(axs.flat, idx):
        a.axis("on")
        s = slice(i - hw, i + hw)
        h = before.real[i]
        for sp, col, lab in ((before, GREEN, "before"), (after, PURPLE, "after")):
            a.plot(ppm[s], sp.real[s] / h, color=col, lw=1.1, label=lab)
        a.axhline(0, color="0.7", lw=0.5)
        a.set(xlim=(ppm[i] + args.half_ppm, ppm[i] - args.half_ppm), ylim=(-0.25, 1.1), yticks=[])
    axs.flat[0].legend(frameon=False, fontsize=6, loc="upper left")
    out = None if args.no_save else new_dir(mdir(cfg, key), "zoom_")
    _finish(fig, plt, args, out, f"zoom_peaks_vd{args.experiment}_delay{args.delay}.svg")
