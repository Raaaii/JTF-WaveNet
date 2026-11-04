#!/usr/bin/env python3
"""
Experimental data: spectra, relaxation decays and R1 dispersion (ported from the original integration/figure.py of the analysis).

Panels
  (a) full spectrum: shuttled input vs model prediction, with the predicted +-sigma band
  (b) zoom on H-beta-alanine, (c) zoom on H-beta-histidine
  (d), (e) decay curves + exponential fits at three fields (alanine, histidine)
  (f) R1 dispersion, shuttled input (line) vs ML (points)
  (g) ML vs shuttled R1

By default it uses the data shipped in data/experimental/. Use --run to take decays and dispersion
from a run made by 3_integrate.py, and --spectra-dir to take the spectra of panels (a)-(c)
from your own 2_predict.py output. A figure is only written with --save, always into a NEW
folder figure_<timestamp>.

    python 5_plot_spectra_decays_r1.py                   # shipped data, interactive
    python 5_plot_spectra_decays_r1.py --save --no-show
    python 5_plot_spectra_decays_r1.py --run <run folder> --save --no-show
"""
import argparse
import glob
import os
import re
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import (user_path, find_array, load_cfg, load_ppm_axis, make_ft as _make_ft,
                    make_ft_pt as _make_ft_pt, new_dir, predict_delay_tags)

# ---------------------- Plot style ----------------------
plt.rcParams["text.usetex"] = False
plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.titlesize"] = 8
plt.rcParams["axes.labelsize"] = 8
plt.rcParams["xtick.labelsize"] = 8
plt.rcParams["ytick.labelsize"] = 8
plt.rcParams["legend.fontsize"] = 8
plt.rcParams["svg.fonttype"] = "none"

# ——— CONFIG (filled from config.json by apply_cfg) ———
CFG = None
POINTS = 512 * 8
SPECTRA_DIR = DECAYS_DIR = DISP_DIR = None
DELAY_MS = None
tag = 300          # experiment number
delay_indx = 0     # which delay index to plot
SIGMA_OFFSET = -5  # where to place the sigma band vertically

# palette (one colour per field)
_FIELD_COLORS = [(0.4, 0.75, 0.4), (0.6, 0.4, 0.85), (0.4, 0.6, 0.85)]
pastels_rgb = {}
COL_SHUTTLE = _FIELD_COLORS[0]   # shuttled / histidine series
COL_PRED = _FIELD_COLORS[1]      # predicted / alanine series
decay_panels = {}
fields = []
field_re = re.compile(r"_T([0-9]+(?:\.[0-9]+)?)T\.csv$", re.IGNORECASE)
HIS_ML = HIS_RAW = ALA_ML = ALA_RAW = None   # dispersion files


def apply_cfg(cfg, run, spectra_dir):
    global CFG, POINTS, SPECTRA_DIR, DECAYS_DIR, DISP_DIR, DELAY_MS, tag, delay_indx, SIGMA_OFFSET
    global pastels_rgb, COL_SHUTTLE, COL_PRED, decay_panels, fields, HIS_ML, HIS_RAW, ALA_ML, ALA_RAW
    CFG = cfg
    POINTS = int(cfg["points"])
    tag, delay_indx = int(cfg["experiment"]), int(cfg["delay_index"])
    fig = cfg["figure"]
    SIGMA_OFFSET = fig["sigma_offset"]
    SPECTRA_DIR = Path(spectra_dir) if spectra_dir else cfg["spectra_dir"]
    DECAYS_DIR = (run / "decays") if run else cfg["decays_dir"]
    DISP_DIR = (run / "dispersion") if run else cfg["dispersion_dir"]
    DELAY_MS = predict_delay_tags(cfg)
    fields = list(fig["fields_T"])
    pastels_rgb = dict(zip(fields, _FIELD_COLORS))
    decay_panels = {k: (title, str(Path(DECAYS_DIR) / f"pred_{mol}")) for k, (title, mol) in fig["decay_panels"].items()}
    HIS_ML, HIS_RAW = (str(Path(DISP_DIR) / f"histidine_{k}.csv") for k in ("pred", "raw"))
    ALA_ML, ALA_RAW = (str(Path(DISP_DIR) / f"alanine_{k}.csv") for k in ("pred", "raw"))


# ---------- helpers ----------
def colorize_legend(legend_obj):
    handles, texts = legend_obj.legend_handles, legend_obj.get_texts()
    for h, txt in zip(handles, texts):
        c = None
        if hasattr(h, "get_color"): c = h.get_color()
        if c is None and hasattr(h, "get_facecolor"):
            fc = np.array(h.get_facecolor()); c = tuple(fc[0]) if fc.ndim>1 else tuple(fc)
        if c is None and hasattr(h, "get_markerfacecolor"): c = h.get_markerfacecolor()
        if isinstance(c, (list, tuple, np.ndarray)): c = tuple(np.array(c).flatten())
        if c is not None: txt.set_color(c)

def make_ft_pt(spec_in, decay=1):
    return _make_ft_pt(spec_in, CFG, decay=decay)

def make_ft(inp, decay=1):
    return _make_ft(inp, CFG, decay=decay)

def parse_complex(s):
    s = s.strip()
    if s.startswith("(") and s.endswith(")"): s = s[1:-1]
    return complex(s)

def read_file(path):
    t, v = [], []
    with open(path) as f:
        for line in f:
            if "time" in line.lower(): continue
            parts = line.strip().split(",")
            if len(parts) < 2: continue
            ti = parse_complex(parts[0]).real
            yi = parse_complex(parts[1])
            t.append(ti); v.append(yi)
    t = np.array(t); y = np.abs(np.array(v))
    order = np.argsort(t)[::-1]
    return t[order], y[order]

def exp_decay(t, r1, a=1.0): return a * np.exp(-r1 * t)

def safe_loadtxt(path):
    if not os.path.isfile(path): return None
    try: return np.loadtxt(path, delimiter=',')
    except Exception: return None

# --- NEW: sigma utilities ---
def find_sigma_file(directory, experiment, index):
    return find_array(directory, "sigma", experiment, index, DELAY_MS)

def align_sigma_to_axis(sig, target_len):
    sig = np.asarray(sig).squeeze()
    if sig.ndim != 1: sig = sig.ravel()
    if len(sig) == target_len: return sig
    if len(sig) == POINTS:     # simple 2x pad match
        return np.repeat(sig, 2)
    # generic interpolation
    x_old = np.linspace(0, 1, len(sig))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, sig)

def add_sigma_band(ax, x, sigma_arr, color, offset=SIGMA_OFFSET, label=None):
    base = np.full_like(sigma_arr, float(offset))
    ax.fill_between(x, base - sigma_arr, base + sigma_arr, color=color, alpha=0.20,
                    linewidth=0, label=label)
    ax.plot(x, base, color=color, alpha=0.35, lw=0.8)  # baseline line for the band

# ——— Main ———
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="run folder from 3_integrate.py (decays + dispersion); default: shipped data")
    ap.add_argument("--spectra-dir", default=None, help="folder with nf_/pred_/sigma_ .npy for panels (a)-(c)")
    ap.add_argument("--save", action="store_true", help="write the SVG into a new figure_<timestamp> folder")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")

    cfg = load_cfg("integration", args.config)
    run = user_path(args.run) if args.run else None
    apply_cfg(cfg, run, user_path(args.spectra_dir) if args.spectra_dir else None)

    ppm_axis = load_ppm_axis(cfg)
    x = ppm_axis[::-1]  # display axis (decreasing)

    nf_path = find_array(SPECTRA_DIR, "nf", tag, delay_indx, DELAY_MS)
    pred_path = find_array(SPECTRA_DIR, "pred", tag, delay_indx, DELAY_MS)
    if nf_path is None or pred_path is None:
        raise SystemExit(f"nf_/pred_ files for experiment {tag}, delay {delay_indx} not found in {SPECTRA_DIR}")
    nf, pred = np.load(nf_path), np.load(pred_path)
    nf_ft   = make_ft(nf)
    pred_ft = make_ft_pt(pred)
    y_nf, y_pred = np.real(nf_ft), np.real(pred_ft)

    # --- load sigma (predicted) and align length to plotting axis
    sigma_path = find_sigma_file(SPECTRA_DIR, tag, delay_indx)
    sigma = None
    if sigma_path:
        try:
            raw_sigma = np.load(sigma_path)
            sigma = align_sigma_to_axis(raw_sigma, len(x))
        except Exception:
            sigma = None
            print(f"[WARN] Could not load/align sigma from {sigma_path}")

    # windows
    sel1 = (x < 1.6) & (x > 1.4)
    sel2 = (x < 7.65) & (x > 7.40)

    # ——— Mosaic (slightly shorter, tighter spacing) ———
    fig, axd = plt.subplot_mosaic(
        [["(a)", "(a)", "(b)", "(c)"],
         ["(d)", "(d)", "(e)", "(e)"],
         ["(f)", "(f)", "(g)", "(g)"]],
        figsize=(3.5, 5.5),  #  FULKL PAGE SIZEE X= 7 Y IS WHATEVER YOU WANT !!!!!
        gridspec_kw={"height_ratios": [1.15, 1.0, 0.92], "wspace": 0.04, "hspace": 0.045},
        layout="constrained",
    )
    fig.set_constrained_layout_pads(w_pad=0.01, h_pad=0.01, wspace=0.015, hspace=0.015)



    # --- (a) ---
    axA = axd["(a)"]
    axA.plot(x, y_nf,   label="Shuttled",  alpha=0.9, linewidth=4.0, color=COL_SHUTTLE)
    axA.plot(x, y_pred, label="Predicted", linewidth=2.0, color=COL_PRED)
    if sigma is not None:
        add_sigma_band(axA, x, sigma, COL_PRED, SIGMA_OFFSET, label="Pred. ±σ (offset -5)")

    axA.set_title("(a) Full spectrum", loc="left")
    axA.set_xlim(8.2, 6.8)
    axA.set_ylim(SIGMA_OFFSET - 2.5, 25)
    axA.set_xlabel("$^1$H (ppm)")
    axA.set_ylabel("Intensity (a.u.)")
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # NO LEGEND HERE


    # --- (b) ---
    axB = axd["(b)"]
    axB.plot(x[sel1], y_nf[sel1],   color=COL_SHUTTLE, lw=2.0)
    axB.plot(x[sel1], y_pred[sel1], color=COL_PRED,    lw=1.8)
    if sigma is not None:
        add_sigma_band(axB, x[sel1], sigma[sel1], COL_PRED, SIGMA_OFFSET)

    axB.set_title("(b) H-β-alanine", loc="left")
    axB.set_xlim(1.60, 1.40)
    axB.set_xlabel("ppm")
    axB.set_ylabel("a.u.")
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # NO LEGEND HERE

    # Increase space so legend does NOT overlap peaks
    fig.set_constrained_layout_pads(
        w_pad=0.01,
        h_pad=0.05,   # <<< INCREASED TOP SPACE
        wspace=0.015,
        hspace=0.04
    )

    # =============== FIXED (c) ===============
    axC = axd["(c)"]

    # Scale peak height to match panel (b)
    PEAK_SCALE_C = 6.0   # adjust until height ≈ 40

    y_nf_c   = y_nf[sel2]   * PEAK_SCALE_C
    y_pred_c = y_pred[sel2] * PEAK_SCALE_C
    sigma_c  = sigma[sel2]  * PEAK_SCALE_C/3 if sigma is not None else None

    axC.plot(x[sel2], y_nf_c,   color=COL_SHUTTLE, lw=2.0)
    axC.plot(x[sel2], y_pred_c, color=COL_PRED,    lw=1.8)

    axC.set_title("(c) H-β-histidine", loc="left")
    axC.set_xlim(7.65, 7.40)

    # Set height so peak appears ≈40 (same visual scale as panel (b))
    axC.set_ylim(-7, 45)

    # sigma band, rescaled the SAME WAY
    if sigma is not None:
        add_sigma_band(axC, x[sel2], sigma_c, COL_PRED, SIGMA_OFFSET)

    axC.set_xlabel("ppm")
    axC.set_ylabel("a.u.")
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)



    # =============== SHARED LEGEND ===============
    handles, labels = axA.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),  # <<< finally visible, no overlap
        ncol=3,
        frameon=False,
        fontsize=7
    )


    # ——— (d)/(e) decays, (f) dispersion, (g) correlation ———
    for panel_key, (mol, folder) in decay_panels.items():
        ax = axd[panel_key]
        if not os.path.isdir(folder):
            ax.text(0.5, 0.5, f"{folder} not found", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue

        # plot decays for each field
        for field in fields:
            best_file, best_diff = None, 1e9
            for fname in os.listdir(folder):
                m = field_re.search(fname)
                if not m:
                    continue
                try:
                    fval = float(m.group(1))
                except ValueError:
                    continue
                diff = abs(fval - field)
                if diff < best_diff:
                    best_diff, best_file = diff, os.path.join(folder, fname)
            if not best_file:
                continue

            t, y = read_file(best_file)
            mask = y > 0
            try:
                popt, _ = curve_fit(lambda tt, r1: exp_decay(tt, r1), t[mask], y[mask], p0=[1.0])
                r1 = popt[0]
            except Exception:
                r1 = np.nan

            t_fit = np.linspace(np.min(t), np.max(t), 200)
            color = pastels_rgb[field]
            ax.plot(t_fit, exp_decay(t_fit, r1), color=color, lw=2, zorder=0)
            ax.scatter(t, y, color=color, edgecolor="k", s=25, linewidth=0.3, zorder=1)

        ax.set_title(f"{panel_key} {mol}", loc="left")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Intensity (a.u.)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # --- INDIVIDUAL legend per figure ---
        field_handles = [
            Line2D([0], [0], color=pastels_rgb[f], lw=2, label=f"{f:.3f} T")
            for f in fields
        ]
        # Each legend: one column, 3 entries vertically
        leg_local = ax.legend(
            handles=field_handles,
            frameon=False,
            ncol=1,               # one column
            loc="upper right",
            bbox_to_anchor=(1.0, 1.0),
            fontsize=7,
        )
        colorize_legend(leg_local)


    axF = axd["(f)"]
    his_ml=safe_loadtxt(HIS_ML); his_noml=safe_loadtxt(HIS_RAW)
    ala_ml=safe_loadtxt(ALA_ML); ala_noml=safe_loadtxt(ALA_RAW)
    if all(arr is not None for arr in (his_ml, his_noml, ala_ml, ala_noml)):
        ln1, = axF.plot(his_noml[0], his_noml[1], color=COL_SHUTTLE, lw=2.0, label="H-β-histidine")
        axF.scatter(his_ml[0], his_ml[1], color=COL_SHUTTLE, s=20, marker='o', edgecolor='k', linewidth=0.5)

        ln2, = axF.plot(ala_noml[0], ala_noml[1], color=COL_PRED, lw=2.0, label="H-β-alanine")
        axF.scatter(ala_ml[0], ala_ml[1], color=COL_PRED, s=20, marker='o', edgecolor='k', linewidth=0.5)

        axF.set_xscale('log')
        axF.set_xlabel(r'Magnetic field $B_0$ (T)'); axF.set_ylabel(r'$R_1$ (s$^{-1}$)')
        legF = axF.legend(frameon=False, fontsize=7, loc='upper right'); colorize_legend(legF)
        axF.set_title("(f)Relaxation Rates", loc="left")
        axF.spines["top"].set_visible(False); axF.spines["right"].set_visible(False)
    else:
        axF.text(0.5, 0.5, "Dispersion data not found in int_data/", ha="center", va="center",
                 transform=axF.transAxes); axF.set_axis_off()

    axG = axd["(g)"]
    if all(arr is not None for arr in (his_ml, his_noml, ala_ml, ala_noml)):
        total_noml = np.hstack([his_noml[1], ala_noml[1]])
        total_ml   = np.hstack([his_ml[1],   ala_ml[1]])
        diff = np.abs(total_noml - total_ml)
        percent = np.mean(2 * diff / (total_noml + total_ml))
        x_vals = np.linspace(0.4, 10, 200)
        TOL_FRAC = 0.012  # 20% band around y = x
        x_vals = np.logspace(np.log10(0.4), np.log10(10), 400)   # match axis limits, log spacing
        y_lo  = (1.0 - TOL_FRAC) * x_vals
        y_hi  = (1.0 + TOL_FRAC) * x_vals
        axG.fill_between(x_vals, y_lo, y_hi, color='gray', alpha=0.15)
        # identity line on top
        # axG.plot(x_vals, x_vals, color='black', lw=1.2, zorder=3)

        axG.plot(x_vals, x_vals, color='black', lw=1.2)
        axG.scatter(his_noml[1], his_ml[1], color=COL_SHUTTLE, label='H-β-histidine',
                    s=20, edgecolor='k', linewidth=0.5)
        axG.scatter(ala_noml[1], ala_ml[1], color=COL_PRED, label='H-β-alanine' ,
                    s=20, edgecolor='k', linewidth=0.5)
        axG.set_xscale("log")
        axG.set_yscale("log")
        axG.set_xlim(0.4, 10); axG.set_ylim(0.4, 10)
        axG.set_xlabel(r'$R_1$ (s$^{-1}$), with vibrations')
        axG.set_ylabel(r'$R_1$ (s$^{-1}$), ML')
        axG.set_title("(g) ML vs Reference", loc="left")
        # axG.annotate(f'Mean % error: {percent*100:.1f}%',
        #              xy=(0.05, 0.70), xycoords='axes fraction',
        #              ha='left', va='top', fontsize=8, color='dimgray')
        legG = axG.legend(frameon=False, fontsize=7, loc='upper left'); colorize_legend(legG)
        axG.spines["top"].set_visible(False); axG.spines["right"].set_visible(False)
    else:
        axG.text(0.5, 0.5, "Correlation data not found in int_data/", ha="center", va="center",
                 transform=axG.transAxes); axG.set_axis_off()

    if args.save:
        out = new_dir(Path(run or cfg['out_dir']), 'figure_')
        fig.savefig(out / 'figure.svg', format='svg', bbox_inches='tight')
        print(f'[SAVE] {out}')
    if not args.no_show:
        print("[SHOW] close the window to continue (add --save to write files)")
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()
