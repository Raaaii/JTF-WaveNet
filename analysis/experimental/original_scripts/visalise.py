#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive viewer for NMR results.

(A) Components per delay (ALL peaks together) — one figure per (window, field):
    - grey dots: measured data
    - thin colored lines: each Lorentzian line for every peak
    - thick colored line per peak: sum of its lines
    - thick black line: sum of all peaks

(B) Decays — ONE figure per window with *all fields shown at once*:
    - many small subplots (auto grid), same overall figure size
    - each subplot contains decays of ALL peaks for that field
    - legend (small font) carries the field and peak labels with R1 ± σ
    - mono-exp overlay chosen by NEAREST field from r1_decay_fits_<run>.csv
      (legend adds "(fit @ X T)" if nearest field differs)

No CLI args. Reads config.json and io.out_root. Shows plots (does not save).
"""

import os
import re
import json
import csv
import math
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# ---------- PEAK → NUMBER ----------
PEAK_NUMBER = {
    "singlet_7p78": 1, "doublet_7p72": 2, "doublet_7p56": 3,
    "singlet_7p34": 4, "triplet_7p30": 5, "triplet_7p22": 6,
    "singlet_7p09": 7, "triplet_4p08": 8, "quartet_4p01": 9,
    "quartet_3p81": 10, "quartet_3p77": 11, "doublet_3p52": 12,
    "quartet_3p35": 13, "quartet_3p26": 14, "quartet_3p16": 15,
    "doublet_1p51": 16,
}


# ---------- Ensure interactive backend ----------
if not os.environ.get("MPLBACKEND"):
    for backend in ("TkAgg", "Qt5Agg"):
        try:
            matplotlib.use(backend)
            print(f"[INFO] Using Matplotlib backend: {backend}")
            break
        except Exception:
            continue
else:
    print(f"[INFO] MPLBACKEND preset: {os.environ['MPLBACKEND']}")

# ---------- Optional style ---------

# --- Make Unicode safe (disable LaTeX) ---
plt.rcParams["text.usetex"] = False
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 7,  # smaller legends
})

# ---------- Helpers ----------
def lorentzian_abs(ppm, A, x0, g):
    return A * (0.5 * g) ** 2 / ((ppm - x0) ** 2 + (0.5 * g) ** 2)

def binomial_coeffs(n):
    from math import comb
    return np.array([comb(n, k) for k in range(n + 1)], float)

def multiplet_line_positions(center_ppm, J_hz, n, spectrometer_MHz):
    if n == 0:
        return np.array([center_ppm])
    J_ppm = J_hz / spectrometer_MHz
    offsets = np.arange(-n/2.0, n/2.0 + 1e-12, 1.0)
    return center_ppm + offsets * J_ppm

def make_ppm_axis(fid_for_ppm, points):
    try:
        import nmrglue as ng
        dic, data = ng.pipe.read(fid_for_ppm)
        data = data[0, :points] if data.ndim > 1 else data[:points]
        uc = ng.pipe.make_uc(dic, data)
        ppm = uc.ppm_scale()
        return np.flip(np.linspace(ppm[0], ppm[-1], 2 * len(ppm))), True
    except Exception as e:
        print(f"[WARN] Could not create ppm axis from '{fid_for_ppm}': {e}")
        ppm = np.linspace(0, 10, 2 * points)
        return ppm, False

def parse_exp_dir_name(name):
    # "<run>__exp_(\d+)_T([0-9.]+)T__<window_label>_<min>_<max>"
    m = re.match(r".*__exp_(\d+)_T([0-9.]+)T__([^/]+)$", name)
    if not m:
        return None
    return int(m.group(1)), float(m.group(2)), m.group(3)

def normalize_window_label(folder_label):
    """
    Convert 'label_min_max' back to 'label' by stripping a trailing '_<num>_<num>'
    where numbers look like '3p80' etc.
    """
    parts = folder_label.split("_")
    if len(parts) >= 3:
        def looks_like_ppm(s):
            return bool(re.fullmatch(r"\d+p\d+|\d+", s))
        if looks_like_ppm(parts[-1]) and looks_like_ppm(parts[-2]):
            return "_".join(parts[:-2])
    return folder_label

def make_ft(spec_in, points, decay=1, is_shifted=True, acq_time=2.43712):
    """Match the fitter's FT pipeline."""
    arr = np.asarray(spec_in)
    if np.iscomplexobj(arr):
        spec = arr
    else:
        real = arr[:points, 0]
        imag = arr[:points, 1]
        spec = real + 1j * imag
    if is_shifted:
        spec = np.fft.ifftshift(spec)
    time = np.fft.ifft(spec)

    times = np.linspace(0.0, acq_time, len(time))
    window = np.exp(-decay * times)
    time_w = time * window
    padded = np.pad(time_w, (0, len(time)), mode="constant")
    spec_out = np.fft.fftshift(np.fft.fft(padded))
    return spec_out

def find_delay_indices_for(taus, vdlist, atol=1e-6):
    idxs = []
    for t in taus:
        idx = np.where(np.isclose(vdlist, t, atol=atol))[0]
        idxs.append(int(idx[0]) if len(idx) else None)
    return idxs

def load_window_data(exp, taus, cfg, ppm_axis_full, ppm_min, ppm_max):
    """Return list of measured windowed arrays (or None) for each tau."""
    io = cfg.get("io", {})
    points = int(io.get("points", 4096))
    vdlist = np.array(cfg.get("delays", {}).get("vdlist_s", []), float)

    # Where to read overlay data from:
    overlay_prefix = io.get("overlay_prefix", io.get("file_prefix", "210_239/"))
    overlay_tmpl   = io.get("overlay_name_template", "nf_vd{exp}_idx{idx}.npy")
    file_suffix    = io.get("file_suffix", ".npy")

    if vdlist.size == 0:
        print("[WARN] vdlist_s missing in config; cannot overlay measured data.")
        return None

    delay_indices = find_delay_indices_for(taus, vdlist)
    sel = (ppm_axis_full >= ppm_min) & (ppm_axis_full <= ppm_max)

    def _try_template(tmpl):
        data_list, missing = [], []
        for idx in delay_indices:
            if idx is None:
                data_list.append(None); continue
            fn = os.path.join(overlay_prefix, tmpl.format(exp=exp, idx=idx))
            if not fn.endswith(file_suffix):
                fn = fn + file_suffix
            if not os.path.exists(fn):
                data_list.append(None); missing.append(fn); continue
            try:
                raw = np.load(fn)
                spec_full = np.real(make_ft(raw, points=points))
                data_list.append(spec_full[sel])
            except Exception:
                data_list.append(None)
        return data_list, missing

    # 1st try: configured template
    data_per_delay, missing = _try_template(overlay_tmpl)

    # Fallback: swap between 'pred_vd' and 'nf_vd' if nothing found
    if all(d is None for d in data_per_delay):
        if "pred_vd" in overlay_tmpl:
            alt = overlay_tmpl.replace("pred_vd", "nf_vd")
        elif "nf_vd" in overlay_tmpl:
            alt = overlay_tmpl.replace("nf_vd", "pred_vd")
        else:
            alt = overlay_tmpl
        data_per_delay, missing2 = _try_template(alt)
        missing += missing2
        if any(d is not None for d in data_per_delay):
            print(f"[info] overlay fallback to template '{alt}'")
    if missing:
        print(f"[info] overlay missing {sum(1 for m in missing)}/{len(delay_indices)} files; e.g.:")
        for m in missing[:3]:
            print("   -", m)

    return data_per_delay

# ---------- Overlay index with NEAREST FIELD lookup ----------
def build_overlay_groups(decay_csv_path):
    """
    Returns dict: overlay_groups[(window, peak_label)] = list of dicts
    each with keys: field_T (float), R1_fit, R1_err, A0_fit.
    Sorted by field_T for fast nearest lookup.
    """
    groups = {}
    if not os.path.exists(decay_csv_path):
        return groups
    with open(decay_csv_path, "r") as f:
        rd = csv.DictReader(f)
        for r in rd:
            try:
                w = r["window"]
                p = r["peak_label"]
                fT = float(r["field_T"])
                R1 = float(r.get("R1_fit", r.get("R1", "nan")))
                R1e = float(r.get("R1_fit_err", r.get("R1_err", "nan")))
                A0 = float(r.get("A0_fit", r.get("A0", "nan")))
            except Exception:
                continue
            groups.setdefault((w, p), []).append({
                "field_T": fT, "R1_fit": R1, "R1_err": R1e, "A0_fit": A0
            })
    for key in groups:
        groups[key].sort(key=lambda d: d["field_T"])
    return groups

def nearest_overlay(groups, window_label, peak_label, field_value):
    """
    Returns (overlay_dict, used_field_T) for nearest field. If none, returns (None, None).
    """
    lst = groups.get((window_label, peak_label))
    if not lst:
        return None, None
    arr = np.array([d["field_T"] for d in lst], float)
    idx = int(np.argmin(np.abs(arr - field_value)))
    return lst[idx], float(arr[idx])

# ---------- Plotters ----------
def plot_components_all_peaks(ppm, delays, peaks_bundle, data_per_delay, title=""):
    """
    ONE figure per (field, window) that shows ALL peaks together across delays:
      - grey dots: measured data
      - thin colored lines: each Lorentzian line for every peak
      - thick colored line per peak: sum of its lines
      - thick black line: sum of all peaks
    """
    n = len(delays)
    ncols = 4
    nrows = max(1, math.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(2.4*ncols, 2.0*nrows + 0.6),
                             dpi=150, squeeze=False)

    for i, tau in enumerate(delays):
        r, c = divmod(i, ncols)
        ax = axes[r, c]

        peak_sums_this_delay = []

        # measured data first
        if data_per_delay is not None and i < len(data_per_delay) and data_per_delay[i] is not None:
            ax.plot(ppm, data_per_delay[i], ".", ms=1.7, color="0.25", alpha=0.85, label="data")

        # each peak
        for pk in peaks_bundle:
            xs = pk["xs"]
            A0s = pk["A0s"]
            g = pk["gamma"]
            R1 = pk["R1"]
            col = pk["color"]

            amps_t = A0s * np.exp(-R1 * tau)
            comps = [lorentzian_abs(ppm, A, x0, g) for A, x0 in zip(amps_t, xs)]
            for comp in comps:
                ax.plot(ppm, comp, lw=0.8, color=col, alpha=0.9)
            pk_sum = np.sum(comps, axis=0) if comps else np.zeros_like(ppm)
            ax.plot(ppm, pk_sum, "-", lw=1.1, color=col, alpha=0.95, label=pk["label"])
            peak_sums_this_delay.append(pk_sum)

        # overall sum
        if peak_sums_this_delay:
            total = np.sum(peak_sums_this_delay, axis=0)
            ax.plot(ppm, total, "-", lw=1.1, color="black", label="sum(all peaks)")

        ax.set_xlim(ppm.min(), ppm.max())
        ax.set_title(f"τ = {tau:g} s", fontsize=9)
        if i % ncols == 0:
            ax.set_ylabel("Intensity (a.u.)")
        ax.set_xlabel("ppm")
        if i == 0:
            ax.legend(frameon=False, fontsize=7, location="top right")

    # hide empty subplots
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    # overall title (keep minimal)
    fig.suptitle(title, fontsize=10)
    try:
        plt.tight_layout()
    except Exception:
        pass
    print(f"[SHOW] Components (all peaks): {title}")
    plt.show(block=True)
    plt.close(fig)
# def plot_decays_all_fields_one_figure(fields_bundle, group, base_label,
    #                                   peak_labels, peak_colors, overlay_groups):
    # """
    # ONE figure for the window that contains *all fields*.

    # - Field value shown ABOVE each subplot (small title).
    # - Per-subplot: ONLY "R1 ± σ" text lines in the upper-left, one per peak,
    #   colored to match that peak's curve. (No labels in the subplot.)
    # - One figure-level legend on the LEFT mapping peak label ↔ color (once).
    # """
    # if not fields_bundle:
    #     return

    # # Sort fields for reproducibility
    # fields_bundle = sorted(fields_bundle, key=lambda d: d["field"])
    # total = len(fields_bundle)

    # # --- fixed figure size (same for all windows) ---
    # FIG_W, FIG_H = 14.0, 6.5

    # # compact layout (up to 8 columns)
    # max_cols = 8
    # ncols = min(max_cols, total)
    # nrows = math.ceil(total / ncols)

    # fig, axes = plt.subplots(nrows, ncols, figsize=(FIG_W, FIG_H), squeeze=False)

    # # consistent y-range across all subplots
    # all_y = []
    # for fb in fields_bundle:
    #     for pk in fb["peaks"]:
    #         all_y.extend(list(np.asarray(pk.get("A_t_model", []), float)))
    # ymin = min(all_y) if all_y else 0.0
    # ymax = max(all_y) if all_y else 1.0
    # if not np.isfinite(ymin): ymin = 0.0
    # if not np.isfinite(ymax) or ymax <= ymin: ymax = ymin + 1.0

    # # Helper: nearest overlay
    # def _nearest_overlay(overlay_groups, base_label, peak_label, field_val):
    #     try:
    #         return globals()["nearest_overlay"](overlay_groups, base_label, peak_label, field_val)
    #     except Exception:
    #         return None, np.nan

    # # Draw each subplot
    # for i, fb in enumerate(fields_bundle):
    #     r, c = divmod(i, ncols)
    #     ax = axes[r, c]
    #     taus = np.asarray(fb["taus"], float)
    #     field = float(fb["field"])

    #     # Field value ABOVE plot (small)
    #     ax.set_title(f"B0 = {field:.3g} T", fontsize=8, pad=2)

    #     # Collect the numeric R1±σ lines (no labels here)
    #     r1_text_lines = []   # list of (color, "R1 ± σ")

    #     for j, pk in enumerate(fb["peaks"]):
    #         label = pk["label"]
    #         color = peak_colors[peak_labels.index(label) % len(peak_colors)]
    #         A_t = np.asarray(pk["A_t_model"], float)

    #         # scatter data
    #         ax.scatter(taus, A_t, s=10, alpha=0.95, color=color)

    #         # overlay nearest-field monoexp fit if available
    #         ov, used_field = _nearest_overlay(overlay_groups, base_label, label, field)
    #         if ov and np.isfinite(ov.get("R1_fit", np.nan)) and np.isfinite(ov.get("A0_fit", np.nan)):
    #             tfit = np.linspace(np.min(taus), np.max(taus), 200)
    #             ax.plot(tfit, ov["A0_fit"] * np.exp(-ov["R1_fit"] * tfit),
    #                     lw=1.0, alpha=0.95, color=color)
    #             r1_text_lines.append((color, f"{ov['R1_fit']:.3g} ± {ov['R1_err']:.2g}"))
    #         else:
    #             # no fit available at/near this field
    #             r1_text_lines.append((color, "—"))

    #     # Axes cosmetics
    #     ax.set_ylim(ymin, ymax)
    #     if r == nrows - 1:
    #         ax.set_xlabel("Delay τ (s)")
    #     if c == 0:
    #         ax.set_ylabel("A(τ)")

    #     # Put ONLY the numeric "R1 ± σ" lines in the top-left (colored)
    #     x0, y0 = 0.02, 0.98
    #     for k, (col, txt) in enumerate(r1_text_lines):
    #         ax.text(x0, y0 - 0.10 * k, txt, color=col, transform=ax.transAxes,
    #                 ha="left", va="top", fontsize=6)

    # # Turn off any empty axes cells
    # for j in range(total, nrows * ncols):
    #     r, c = divmod(j, ncols)
    #     axes[r, c].axis("off")

    # # One figure-level legend on the LEFT: peak label ↔ color (no numbers)
    # peak_handles = [plt.Line2D([0], [0], color=peak_colors[i % len(peak_colors)], lw=2)
    #                 for i, _ in enumerate(peak_labels)]
    # fig.legend(peak_handles, peak_labels,
    #            loc="upper right", bbox_to_anchor=(0.005, 0.5),
    #            frameon=False, fontsize=7, title=None)

    # # Tighten layout (be tolerant of small failures)
    # try:
    #     fig.tight_layout(rect=[0.06, 0.02, 1, 0.98])  # leave space at left for legend
    # except Exception:
    #     pass

    # print(f"[SHOW] Decays (all fields in one figure): {group} / {base_label}")
    # plt.show(block=True)
    # plt.close(fig)

def plot_decays_all_fields_one_figure(fields_bundle, group, base_label,
                                      peak_labels, peak_colors, overlay_groups):
    """
    FINAL VERSION:
        - width = 7 in
        - 4 columns per row
        - Arial 8
        - NO subplot legends
        - ONE GLOBAL LEGEND, horizontal, UPPER RIGHT
        - peak numbers instead of labels
        - centered global Y-axis label
    """

    if not fields_bundle:
        return

    # sort fields
    fields_bundle = sorted(fields_bundle, key=lambda d: d["field"])
    total = len(fields_bundle)

    # geometric layout
    FIG_W = 7.0
    ncols = 4
    nrows = math.ceil(total / ncols)
    FIG_H = 1.1 * nrows

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
    })

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(FIG_W, FIG_H),
                             squeeze=False)

    # --- global y-range ---
    all_y = []
    for fb in fields_bundle:
        for pk in fb["peaks"]:
            all_y += list(np.asarray(pk["A_t_model"], float))

    ymin = min(all_y) if all_y else 0.0
    ymax = max(all_y) if all_y else ymin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0

    def _nearest(groups, base_label, peak_label, field_val):
        try:
            return nearest_overlay(groups, base_label, peak_label, field_val)
        except Exception:
            return None, None

    # ----------- draw subplots -----------
    for i, fb in enumerate(fields_bundle):
        r, c = divmod(i, ncols)
        ax = axes[r, c]

        if r != nrows - 1:
            ax.set_xticklabels([])
        if c != 0:
            ax.set_yticklabels([])


        taus = np.asarray(fb["taus"], float)
        field = float(fb["field"])

        # field title
        ax.set_title(f"{field:.3g} T", fontsize=8, pad=2)

        # R1 text lines
        r1_lines = []

        for pk in fb["peaks"]:
            label = pk["label"]
            pnum = PEAK_NUMBER.get(label, label)
            color = peak_colors[peak_labels.index(label) % len(peak_colors)]
            A_t = np.asarray(pk["A_t_model"], float)
            ax.scatter(taus, A_t, s=8, color=color)

            ov, used_field = _nearest(overlay_groups, base_label, label, field)
            if ov:
                tfit = np.linspace(taus.min(), taus.max(), 200)
                ax.plot(tfit,
                        ov["A0_fit"] * np.exp(-ov["R1_fit"] * tfit),
                        lw=1.0, color=color)
                r1_lines.append((color, f"{pnum}: {ov['R1_fit']:.3g} ± {ov['R1_err']:.2g}"))
            else:
                r1_lines.append((color, f"{pnum}: —"))

        # limits
        # ax.set_ylim(ymin, ymax)
        ax.set_ylim(ymin - 0.1 * (ymax - ymin), ymax)

        if r == nrows - 1:
            ax.set_xlabel("τ (s)")
        ax.set_ylabel("")

        # add R1 text
        y0 = 0.98
        for k, (col, txt) in enumerate(r1_lines):
            ax.text(0.98,
                    y0 - 0.15 * k,
                    txt,
                    color=col,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=6)

    # ---- hide empty cells ----
    for j in range(total, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    # ---- GLOBAL LEGEND WITH PEAK NUMBERS ----
    legend_labels = [str(PEAK_NUMBER.get(lbl, lbl)) for lbl in peak_labels]
    handles = [
        plt.Line2D([0], [0],
                   color=peak_colors[i % len(peak_colors)], lw=2)
        for i, _ in enumerate(legend_labels)
    ]

    fig.legend(
        handles,
        legend_labels,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),    # <-- move it to upper RIGHT
        ncol=len(legend_labels),
        frameon= False       # <-- ALL in one line
    )

    # ---- global y-axis ----
    fig.text(
        0.04, 0.5, "A(τ)",
        rotation="vertical",
        va="center", ha="center",
        fontsize=8
    )

    # ---- layout ----
    fig.tight_layout(rect=[0.06, 0.00, 0.98, 0.96])

    print("[SHOW] Final decays plot (4 per row, global legend).")
    plt.show()


# ---------- Main ----------
def main():
    # Load config.json (no CLI)
    config_path = os.environ.get("FIT_CONFIG", "config.json")
    if not os.path.exists(config_path):
        print(f"[ERROR] Config not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r") as f:
        cfg = json.load(f)

    run_name = cfg.get("run_name", "run")
    io_cfg = cfg.get("io", {})
    out_root = io_cfg.get("out_root", "pred")
    fid_for_ppm = io_cfg.get("fid_for_ppm", "spectrum.ft")
    points = int(io_cfg.get("points", 4096))
    spectrometer_MHz = float(cfg.get("spectrometer_MHz", 600.0))

    print(f"[INFO] run_name={run_name}")
    print(f"[INFO] out_root={out_root}")
    print(f"[INFO] fid_for_ppm={fid_for_ppm}  points={points}")
    print(f"[INFO] spectrometer_MHz={spectrometer_MHz}")

    if not os.path.isdir(out_root):
        print(f"[ERROR] Output root not found: {out_root}")
        sys.exit(1)

    ppm_axis_full, ppm_ok = make_ppm_axis(fid_for_ppm, points)
    if not ppm_ok:
        print("[WARN] Using dummy ppm axis (spectrum.ft not readable).")

    # Config windows
    win_meta = {w["label"]: w for w in cfg.get("windows", [])}
    if not win_meta:
        print("[ERROR] No windows in config; nothing to plot.")
        sys.exit(1)

    # Mono-exp overlay (nearest-field lookup)
    decay_csv = os.path.join(out_root, "global_fit_summary", f"r1_decay_fits_{run_name}.csv")
    overlay_groups = build_overlay_groups(decay_csv)
    if overlay_groups:
        print(f"[INFO] Loaded mono-exp overlay entries: {sum(len(v) for v in overlay_groups.values())}")
    else:
        print(f"[WARN] No mono-exp overlay file found at {decay_csv}")

    # Discover fit folders and group by base window
    folders = [
        os.path.join(out_root, d) for d in os.listdir(out_root)
        if "__exp_" in d and os.path.isdir(os.path.join(out_root, d))
    ]
    print(f"[INFO] Found {len(folders)} fit folders under {out_root}")

    folders_by_base = {}
    for d in folders:
        parsed = parse_exp_dir_name(os.path.basename(d))
        if not parsed:
            continue
        _, _, folder_win_label = parsed
        base_label = normalize_window_label(folder_win_label)
        folders_by_base.setdefault(base_label, []).append(d)

    any_plots = False

    # consistent colors per-peak
    peak_palette = [
        "#7DAAE6", "#FF9DB0", "#7AD9A7", "#FFC078", "#B089C6",
        "#9FD0FF", "#F5B7C6", "#A8E6A1", "#F3A0DC", "#FFE680",
        "#8EC5F4", "#F2A6B8", "#95E0C0", "#FFBE9F", "#C8A9E8",
    ]

    for base_label in sorted(folders_by_base.keys()):
        meta = win_meta.get(base_label)
        if meta is None:
            for d in folders_by_base[base_label]:
                print(f"[SKIP] Window label not in config: {os.path.basename(d)} (base='{base_label}')")
            continue

        group = meta.get("group", "ungrouped")
        peaks = meta.get("peaks", [])
        peak_labels = [pk.get("label", f"peak{i}") for i, pk in enumerate(peaks)]
        ppm_min, ppm_max = float(meta["ppm_min"]), float(meta["ppm_max"])

        # Collect decays per field for the window (for the big figure)
        decays_fields_bundle = []  # each: {"field", "taus", "peaks":[{label,A_t_model}]}

        for d in sorted(folders_by_base[base_label]):
            parsed = parse_exp_dir_name(os.path.basename(d))
            if not parsed:
                print(f"[SKIP] Unrecognized folder name: {d}")
                continue
            exp, field, _folder_label = parsed

            pars_path = os.path.join(d, "fit_params.json")
            per_delay_csv = os.path.join(d, "per_delay_amplitudes.csv")
            if not os.path.exists(pars_path):
                print(f"[SKIP] Missing fit_params.json in {d}")
                continue
            if not os.path.exists(per_delay_csv):
                print(f"[SKIP] Missing per_delay_amplitudes.csv in {d}")
                continue

            with open(pars_path, "r") as f:
                pars = json.load(f)

            # load delays
            delays = []
            with open(per_delay_csv, "r") as f:
                rd = csv.reader(f)
                _ = next(rd, None)
                for row in rd:
                    if row:
                        delays.append(float(row[0]))
            if not delays:
                print(f"[SKIP] No delays in {per_delay_csv}")
                continue
            delays = np.array(delays, float)

            # ppm slice & gamma for components
            sel = (ppm_axis_full >= ppm_min) & (ppm_axis_full <= ppm_max)
            ppm = ppm_axis_full[sel]
            gamma = float(pars["gamma"])

            # measured data overlay (for components)
            data_window = load_window_data(exp, delays, cfg, ppm_axis_full, ppm_min, ppm_max)

            # Build per-peak bundles for components + A(t) for this field
            peaks_bundle = []
            peaks_decay_for_field = []

            for i, pk in enumerate(peaks):
                base = f"p{i}"
                label = pk.get("label", f"peak{i}")
                n = int(pk.get("n", 0))

                if f"{base}_center" not in pars or f"{base}_R1" not in pars:
                    print(f"[WARN] Missing params for {label} in {d}")
                    continue

                center = float(pars[f"{base}_center"])
                R1 = float(pars[f"{base}_R1"])
                J_hz = float(pars.get(f"{base}_J_hz", 0.0)) if n > 0 else 0.0

                # A0s at t=0
                if pk.get("free_line_amps", False):
                    A0s = np.array([float(pars[f"{base}_A{k}_0"]) for k in range(n + 1)])
                else:
                    coeffs = binomial_coeffs(n); coeffs /= coeffs.sum() if coeffs.sum() != 0 else 1.0
                    A_total0 = float(pars[f"{base}_A_total0"])
                    A0s = A_total0 * coeffs

                xs = multiplet_line_positions(center, J_hz, n, spectrometer_MHz)

                peaks_bundle.append({
                    "label": label,
                    "color": peak_palette[i % len(peak_palette)],
                    "xs": xs,
                    "gamma": gamma,
                    "A0s": A0s,
                    "R1": R1,
                })

                # model A(t) for this field/peak
                A_t_model = np.array([np.sum(A0s * np.exp(-R1 * t)) for t in delays])

                peaks_decay_for_field.append({
                    "label": label,
                    "A_t_model": A_t_model,
                })

            # ---- SHOW ONE COMPONENTS FIGURE (ALL PEAKS) FOR THIS FIELD/WINDOW ----
            title = f"{group} / {base_label}  —  B0={field:.3g} T  (exp {exp})"
            if peaks_bundle:
                # plot_components_all_peaks(ppm, delays, peaks_bundle, data_window, title)
                any_plots = True

            # store decays for the big figure
            if peaks_decay_for_field:
                decays_fields_bundle.append({
                    "field": field,
                    "taus": delays,
                    "peaks": peaks_decay_for_field
                })

        # ---- After processing all fields for this window: ONE big decays figure ----
        if decays_fields_bundle:
            plot_decays_all_fields_one_figure(decays_fields_bundle, group, base_label,
                                              peak_labels=peak_labels,
                                              peak_colors=peak_palette,
                                              overlay_groups=overlay_groups)
            any_plots = True

    if not any_plots:
        print("\n[NO PLOTS] I didn’t generate any figures. Common reasons:")
        print("  • out_root is wrong or empty")
        print("  • Your fitter hasn’t created any __exp_* folders yet")
        print("  • fit_params.json or per_delay_amplitudes.csv missing")
        print("  • window labels in config don’t match output folder names (suffix handling is included)")
        print("\nCheck the printed [SKIP]/[WARN] lines above for clues.")
    else:
        print("\n[DONE] All figures were shown interactively.")

if __name__ == "__main__":
    main()
