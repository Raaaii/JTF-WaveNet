    #!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simple decay viewer (NO tkinter):

- User types/pastes the path to a __exp_* folder
- Loads per_delay_amplitudes.csv + fit_params.json
- Plots decay curves A(t) for all peaks in one dense figure
- Arial 8 pt, width 7 in, automatic height
- Only first subplot has Y-axis label
- Legend in upper-right
"""

import os
import json
import csv
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import re


# ============================
# GLOBAL STYLE (Arial 8pt)
# ============================
matplotlib.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})


# ============================
# HELPERS
# ============================
def load_delays(per_delay_csv):
    taus = []
    with open(per_delay_csv, "r") as f:
        rd = csv.reader(f)
        next(rd, None)
        for row in rd:
            if row:
                taus.append(float(row[0]))
    return np.array(taus, float)


def load_peak_curves(pars, taus, peaks_meta):
    curves = []

    for i, pk in enumerate(peaks_meta):
        base = f"p{i}"
        label = pk.get("label", f"peak{i}")

        if f"{base}_R1" not in pars or f"{base}_A_total0" not in pars:
            continue

        R1 = float(pars[f"{base}_R1"])
        A0 = float(pars[f"{base}_A_total0"])

        A_t = A0 * np.exp(-R1 * taus)

        curves.append({"label": label, "A": A_t})

    return curves


def load_window_meta(config_json, folder_name):
    with open(config_json, "r") as f:
        cfg = json.load(f)

    all_windows = {w["label"]: w for w in cfg.get("windows", [])}

    suffix = folder_name.split("__")[-1]
    parts = suffix.split("_")

    if len(parts) >= 3 and parts[-1].replace("p", "").isdigit():
        label = "_".join(parts[:-2])
    else:
        label = suffix

    if label not in all_windows:
        raise ValueError(f"Window label '{label}' not in config.json")

    return all_windows[label]


# ============================
# PLOTTING FUNCTION
# ============================
def plot_decays(taus, curves, field_value, window_label):
    total = len(curves)
    if total == 0:
        print("No peaks to plot.")
        return

    ncols = min(8, total)
    nrows = int(np.ceil(total / ncols))

    FIG_W = 7.0
    FIG_H = 0.9 * nrows  # dense

    fig, axes = plt.subplots(nrows, ncols, figsize=(FIG_W, FIG_H), squeeze=False)

    all_y = np.concatenate([c["A"] for c in curves])
    ymin, ymax = float(all_y.min()), float(all_y.max())
    if ymax <= ymin:
        ymax = ymin + 1.0

    colors = plt.cm.tab10(np.linspace(0, 1, total))

    for i, c in enumerate(curves):
        r, col = divmod(i, ncols)
        ax = axes[r, col]

        ax.plot(taus, c["A"], color=colors[i], lw=1.0)
        ax.set_title(c["label"], pad=2)
        ax.set_ylim(ymin, ymax)

        if i == 0:
            ax.set_ylabel("A(τ)")
        else:
            ax.set_ylabel("")

        if r == nrows - 1:
            ax.set_xlabel("Delay τ (s)")

        ax.legend([c["label"]], loc="upper right", frameon=False)

    # hide empty axes
    for j in range(total, nrows * ncols):
        r, col = divmod(j, ncols)
        axes[r, col].axis("off")

    fig.suptitle(f"{window_label} — B0 = {field_value:.3g} T", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


# ============================
# MAIN
# ============================
def main():

    print("\n=== DECAY VIEWER ===")
    print("Paste the path to your __exp_* folder:")
    folder = input("> ").strip().strip('"').strip("'")

    if not folder or not os.path.isdir(folder):
        print("Invalid folder.")
        return

    folder_base = os.path.basename(folder)

    pars_path = os.path.join(folder, "fit_params.json")
    per_delay_csv = os.path.join(folder, "per_delay_amplitudes.csv")

    if not os.path.exists(pars_path):
        print("Missing fit_params.json")
        return
    if not os.path.exists(per_delay_csv):
        print("Missing per_delay_amplitudes.csv")
        return

    with open(pars_path, "r") as f:
        pars = json.load(f)

    # extract field value
    m = re.search(r"_T([0-9.]+)T__", folder_base)
    field_val = float(m.group(1)) if m else 0.0

    taus = load_delays(per_delay_csv)

    # load window metadata from config.json
    config_path = "config.json"
    window_meta = load_window_meta(config_path, folder_base)

    peaks_meta = window_meta.get("peaks", [])
    window_label = window_meta.get("label", "window")

    curves = load_peak_curves(pars, taus, peaks_meta)

    plot_decays(taus, curves, field_val, window_label)


if __name__ == "__main__":
    main()
