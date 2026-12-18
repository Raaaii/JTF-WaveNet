#!/usr/bin/env python3
"""Export every FIDDLE before/after figure of one experiment into one folder (real part only, before green, after purple, no titles).

    python 7_export_all_figures.py [--experiment 300] [--delay 0] [--dest ~/Desktop/fiddle_figures]

Files: 1_ whole spectrum at several y zooms; 2_ baseline zoom region by region; 3_ every relaxation delay stacked; 4_ peak zooms.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, correct, method_key, parser, resolve_lambda, style
from lib.deconvolution import read_fids, to_spectrum

GREEN, PURPLE = "#8fd19e", "#b79ce0"
REGIONS = [("empty_high", 11.8, 9.0), ("9.0-8.3", 9.0, 8.3), ("aromatic_8.3-6.8", 8.3, 6.8), ("6.8-4.2", 6.8, 4.2), ("4.2-3.0", 4.2, 3.0),
           ("3.0-1.7", 3.0, 1.7), ("alanine_1.7-0.8", 1.7, 0.8), ("empty_low", 0.8, -1.8)]


def draw(a, ppm, b, c, lim, ylim, legend=False):
    a.plot(ppm, b, color=GREEN, lw=0.8, label="before")
    a.plot(ppm, c, color=PURPLE, lw=0.8, label="after")
    a.axhline(0, color="0.7", lw=0.5)
    a.set(xlim=lim, ylim=ylim, yticks=[])
    if legend:
        a.legend(frameon=False, loc="upper right", ncol=2)


if __name__ == "__main__":
    ap = parser(__doc__, "fiddle")
    ap.add_argument("--experiment", type=int, default=300)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--dest", default="~/Desktop/fiddle_figures")
    ap.add_argument("--npeaks", type=int, default=24)
    args = ap.parse_args()
    import matplotlib.pyplot as plt
    from scipy.signal import find_peaks

    style(plt)
    dest = Path(args.dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    key, cfg = method_key("fiddle", args), config(args)
    _, data, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{args.experiment}" / cfg["fid_name"])
    ppm, lam = axis.ppm, resolve_lambda(cfg, key)

    def spectra(i):
        res, _ = correct(key, data[i], axis, cfg, lam)
        return to_spectrum(data[i]).real, to_spectrum(res["corrected"]).real

    def save(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(dest / f"{name}.{ext}", dpi=200)
        plt.close(fig)
        print("wrote", name)

    tag = f"vd{args.experiment}_delay{args.delay}"
    b, c = spectra(args.delay)
    top, full = b.max(), (ppm.max(), ppm.min())

    # 1. whole spectrum, several y zooms
    zooms = [("full", -0.1, 1.05), ("30pct", -0.1, 0.3), ("10pct", -0.05, 0.1), ("3pct", -0.03, 0.06), ("1pct", -0.01, 0.02)]
    fig, axs = plt.subplots(len(zooms), 1, figsize=(10, 2.6 * len(zooms)), layout="constrained", sharex=True)
    for a, (n, lo, hi) in zip(axs, zooms):
        draw(a, ppm, b, c, full, (lo * top, hi * top), legend=(n == "full"))
    axs[-1].set_xlabel("chemical shift (ppm)")
    save(fig, f"1_whole_spectrum_y_zooms_{tag}")

    # 2. baseline region by region (x zoomed, y at 3 % and 10 %)
    fig, axs = plt.subplots(len(REGIONS), 2, figsize=(11, 2.2 * len(REGIONS)), layout="constrained")
    for row, (n, hi_ppm, lo_ppm) in zip(axs, REGIONS):
        for a, (lo, hi) in zip(row, ((-0.03, 0.06), (-0.1, 0.3))):
            draw(a, ppm, b, c, (hi_ppm, lo_ppm), (lo * top, hi * top))
            a.set_ylabel(n.replace("_", " "), fontsize=7)
    axs[0, 0].legend(frameon=False, loc="upper right", ncol=2)
    save(fig, f"2_baseline_by_region_{tag}")

    # 3. every relaxation delay stacked (3 % zoom)
    n = len(data)
    fig, axs = plt.subplots(n, 1, figsize=(10, 2.0 * n), layout="constrained", sharex=True)
    for i, a in enumerate(np.atleast_1d(axs)):
        bi, ci = spectra(i)
        t = bi.max()
        draw(a, ppm, bi, ci, full, (-0.03 * t, 0.06 * t), legend=(i == 0))
        a.set_ylabel(f"delay {i}", fontsize=7)
    a.set_xlabel("chemical shift (ppm)")
    save(fig, f"3_all_delays_baseline_vd{args.experiment}")

    # 4. peak zooms (each normalised to the tallest raw point of its window)
    d = abs(ppm[1] - ppm[0])
    hw, half = int(0.05 / d), 0.05
    idx, _ = find_peaks(b, prominence=0.02 * top, distance=max(int(0.03 / d), 1))
    idx = idx[(idx > hw) & (idx < len(ppm) - hw)]
    idx = idx[np.argsort(-b[idx])][:args.npeaks]
    idx = idx[np.argsort(ppm[idx])[::-1]]
    nc, nr = 4, int(np.ceil(len(idx) / 4))
    fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.1 * nr), layout="constrained", squeeze=False)
    for a in axs.flat:
        a.axis("off")
    for a, i in zip(axs.flat, idx):
        a.axis("on")
        s = slice(i - hw, i + hw)
        h = b[s].max()
        draw(a, ppm[s], b[s] / h, c[s] / h, (ppm[i] + half, ppm[i] - half), (-0.25, 1.1))
    axs.flat[0].legend(frameon=False, fontsize=6, loc="upper left")
    save(fig, f"4_peak_zooms_{tag}")
    print("done:", dest)
