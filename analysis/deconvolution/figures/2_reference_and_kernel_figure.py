#!/usr/bin/env python3
"""SI figures for all approaches, one row each, same FID (default experiment 300, delay 0).
A: reference line with ideal fit | kernel magnitude | kernel phase.  B: whole spectrum | baseline at the most intense peak.

    python 2_reference_and_kernel_figure.py [--experiment 300] [--delay 0] [--no-show] [--no-save]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, correct, hf_line, is_hf, resolve_lambda
from lib.common import new_dir
from lib.deconvolution import read_fids, to_spectrum
from lib.deconvolution import measure_peak

KEYS = ["fiddle", "fiddle_hf", "phase_only", "rcrd_complex", "rcrd_phase"]
TITLE = {"fiddle": "FIDDLE", "fiddle_hf": "FIDDLE, HF width", "phase_only": "Phase-only", "rcrd_complex": "RCRD complex", "rcrd_phase": "RCRD phase only"}
COL_MEAS = (0.4, 0.75, 0.4)       # green: measured / before   (as in the main text)
COL_FIT = (0.6, 0.4, 0.85)        # purple: fit / after
GREY = "0.6"


def set_style(plt):
    for k, v in {"text.usetex": False, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "axes.titlesize": 8, "axes.labelsize": 8,
                 "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False}.items():
        plt.rcParams[k] = v


def colour_legend(leg):
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        t.set_color(h.get_color())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment", type=int, default=300)
    ap.add_argument("--delay", type=int, default=0, help="relaxation delay index (0-7); 0 = 0.003 s, the full spectrum")
    ap.add_argument("--tmax", type=float, default=0.5, help="time axis of the kernel panels, s")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_style(plt)
    cfg = config(args)
    _, data, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{args.experiment}" / cfg["fid_name"])
    fid, t, ppm = data[args.delay], axis.t, axis.ppm
    hf = hf_line(cfg, cfg["fids_dir"])
    res, ref = {}, {}
    for k in KEYS:
        try:
            lam = resolve_lambda(cfg, k)
        except SystemExit:
            print(f"[SKIP] {k}: lambda0 not chosen yet")
            continue
        res[k], ref[k] = correct(k, fid, axis, cfg, lam, hf if is_hf(k) else None)
    before = to_spectrum(fid)
    top = before.real.max()
    p0 = ppm[int(np.argmax(before.real))]                                   # most intense peak
    n = len(res)
    sel = t <= args.tmax
    dbl = cfg["check_peaks"]["alanine_doublet_1p47"]
    lines = [f"experiment {args.experiment}, delay index {args.delay}; most intense peak at {p0:.2f} ppm; HF line width {hf['width_hz']:.2f} Hz"]

    # ------------------------------------------------------------------ figure A: reference line and kernel
    figA, axs = plt.subplots(n, 3, figsize=(7.0, 1.25 * n + 0.2), layout="constrained")
    figA.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.03)
    for i, (k, r) in enumerate(res.items()):
        rf = ref[k]
        lo, hi = ppm[rf.mask].min(), ppm[rf.mask].max()
        view = (ppm > lo - 0.04) & (ppm < hi + 0.04)
        s = before.real[view].max()
        a = axs[i, 0]
        a.plot(ppm[view], before.real[view] / s, color=COL_MEAS, lw=3.0, label="measured")
        a.plot(ppm[rf.mask], to_spectrum(rf.ideal).real[rf.mask] / s, color=COL_FIT, lw=1.6, label="ideal fit")
        a.set_xlim(hi + 0.04, lo - 0.04)
        a.set_yticks([])
        a.set_ylabel("Intensity (a.u.)")
        a.set_title(f"({'abcde'[i]}) {TITLE[k]}", loc="left")
        if i == 0:
            colour_legend(a.legend(frameon=False, fontsize=7, loc="upper left"))
        c = r["correction"]
        b = axs[i, 1]
        b.axvspan(rf.n_reliable / axis.sw_hz, args.tmax, color="0.93", lw=0)
        b.axhline(1, color="0.7", lw=0.6)
        b.plot(t[sel], np.abs(c)[sel], color=COL_FIT, lw=2.0)
        b.set(xlim=(0, args.tmax), ylim=(0.4, 1.7))
        b.set_ylabel("|C(t)|")
        if i == 0:
            b.set_title("Kernel magnitude", loc="left")
        d = axs[i, 2]
        d.axvspan(rf.n_reliable / axis.sw_hz, args.tmax, color="0.93", lw=0)
        d.axhline(0, color="0.7", lw=0.6)
        d.plot(t[sel], np.unwrap(np.angle(c))[sel], color=COL_FIT, lw=2.0)
        d.set(xlim=(0, args.tmax), ylim=(-0.5, 0.55))
        d.set_ylabel("arg C(t) (rad)")
        if i == 0:
            d.set_title("Kernel phase", loc="left")
        for a_ in (a, b, d):
            a_.tick_params(labelbottom=(i == n - 1))
        if i == n - 1:
            a.set_xlabel("$^1$H (ppm)")
            b.set_xlabel("Time (s)")
            d.set_xlabel("Time (s)")
        mb, ma = measure_peak(fid, axis, dbl), measure_peak(r["corrected"], axis, dbl)
        lines.append(f"{TITLE[k]}: reference misfit {100 * rf.misfit:.0f} %, width {rf.params[3] / np.pi:.2f} Hz, reliable up to {rf.n_reliable / axis.sw_hz:.2f} s; "
                     f"1.47 ppm doublet misfit {100 * mb['misfit']:.0f} -> {100 * ma['misfit']:.0f} %, integral {100 * (ma['integral'] / mb['integral'] - 1):+.1f} %")

    # ------------------------------------------------------------------ figure B: whole spectrum and baseline
    figB, axs = plt.subplots(n, 2, figsize=(7.0, 1.2 * n + 0.2), layout="constrained", gridspec_kw={"width_ratios": [2.4, 1]})
    figB.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.03)
    for i, (k, r) in enumerate(res.items()):
        after = to_spectrum(r["corrected"])
        a = axs[i, 0]
        a.plot(ppm, before.real / top, color=COL_MEAS, lw=1.2, label="before")
        a.plot(ppm, after.real / top, color=COL_FIT, lw=1.0, label="after")
        a.set(xlim=(9.0, 0.5), ylim=(-0.05, 1.12), yticks=[])
        a.set_ylabel("Intensity (a.u.)")
        a.set_title(f"({'abcde'[i]}) {TITLE[k]}", loc="left")
        if i == 0:
            colour_legend(a.legend(frameon=False, fontsize=7, loc="upper center", ncol=2))
        z = axs[i, 1]
        v = (ppm > p0 - 0.4) & (ppm < p0 + 0.4)
        z.axhline(0, color="0.75", lw=0.6)
        z.plot(ppm[v], before.real[v] / top, color=COL_MEAS, lw=2.0)
        z.plot(ppm[v], after.real[v] / top, color=COL_FIT, lw=1.4)
        z.set(xlim=(p0 + 0.4, p0 - 0.4), ylim=(-0.07, 0.12), yticks=[])
        if i == 0:
            z.set_title(f"Baseline at {p0:.2f} ppm", loc="left")
        for a_ in (a, z):
            a_.tick_params(labelbottom=(i == n - 1))
        if i == n - 1:
            a.set_xlabel("$^1$H (ppm)")
            z.set_xlabel("$^1$H (ppm)")
    print("\n".join(lines))
    if not args.no_save:
        out = new_dir(Path(cfg["out_dir"]), "si_figure_")
        tag = f"vd{args.experiment}_delay{args.delay}"
        for fig, name in ((figA, "A_reference_and_kernel"), (figB, "B_whole_spectrum_and_baseline")):
            fig.savefig(out / f"si_{name}_{tag}.svg")
            fig.savefig(out / f"si_{name}_{tag}.png", dpi=200)
            fig.savefig(out / f"si_{name}_{tag}.pdf")
        (out / "summary.txt").write_text("\n".join(lines) + "\n")
        print(f"[SAVE] {out}")
    if not args.no_show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
