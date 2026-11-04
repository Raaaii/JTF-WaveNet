#!/usr/bin/env python3
"""
Creates ONE figure per pair of CSV files:
    (raw_210, 210_239_pred)  -> 18 subplots
    (raw_300, 300_329_pred)  -> 18 subplots

Layout:
    3 columns × 6 rows
    Top 9 panels  ->  a) Raw data
    Bottom 9 panels -> b) Reconstructed spectrum

Everything else (labels, colours, numbering) unchanged.
"""

from lib.fit_paths import T          # the paths of the R1 tables are defined in config.json ("tables")
import os, csv, math
from collections import defaultdict
from typing import List, Dict
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["text.usetex"] = False
plt.rcParams["svg.fonttype"] = "none"
# ---------- CONFIG ----------
class CONFIG:
    CSV_FILES = [
        T("raw_150ms"),
        T("predicted_150ms_v1"),

        T("raw_30ms"),
        T("predicted_30ms_v1"),
    ]
    N_COLS   = 3
    FIGSIZE  = (7.0, 6.5)
    INCLUDE_FAILED = False
    PALETTE = "rp"

# Shared y-axis label
YLABEL = r"$R_1$ (s$^{-1}$)"


# ---------- COLOUR PALETTES ----------
NATURE_PALETTE = [
    "#1b9e77", "#d95f02", "#7570b3",
    "#e7298a", "#66a61e", "#e6ab02", "#a6761d",
]

RP_PALETTE = [
    "#0072B2", "#E69F00", "#56B4E9",
    "#009E73", "#F0E442", "#D55E00", "#CC79A7",
]


# ---------- PEAK → NUMBER ----------
PEAK_NUMBER: Dict[str, int] = {
    "singlet_7p78": 1, "doublet_7p72": 2, "doublet_7p56": 3,
    "singlet_7p34": 4, "triplet_7p30": 5, "triplet_7p22": 6,
    "singlet_7p09": 7, "triplet_4p08": 8, "quartet_4p01": 9,
    "quartet_3p81": 10, "quartet_3p77": 11, "doublet_3p52": 12,
    "quartet_3p35": 13, "quartet_3p26": 14, "quartet_3p16": 15,
    "doublet_1p51": 16,
}


# ---------- HELPERS ----------
def _ffloat(val, default=np.nan):
    try:
        return float(val)
    except Exception:
        return default


def load_decay_csv(path: str, include_failed: bool = False) -> List[dict]:
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            row = {
                "field_T": _ffloat(r.get("field_T")),
                "group": r.get("group", ""),
                "window": r.get("window", ""),
                "peak_label": r.get("peak_label", "peak"),
                "n": int(float(r["n"])) if r.get("n","") != "" else None,
                "R1_fit": _ffloat(r.get("R1_fit")),
                "R1_fit_err": _ffloat(r.get("R1_fit_err")),
                "success": int(float(r["success"])) if r.get("success","") != "" else 0,
            }
            if include_failed or row["success"] == 1:
                rows.append(row)
    return rows


def marker_for_n(n: int | None):
    return {0: "o",1: "s",2: "^",3: "D",4: "P",5: "X"}.get(n if n is not None else 0, "o")


def safe_yerr(arr):
    a = np.asarray(arr, float)
    a[(~np.isfinite(a)) | (a <= 0)] = np.nan
    return a


def group_rows_by_window(rows):
    out = defaultdict(list)
    for r in rows:
        out[(r["group"], r["window"])].append(r)
    return out


def _scientific_cycle(n):
    base = RP_PALETTE if CONFIG.PALETTE == "rp" else NATURE_PALETTE
    return [base[i % len(base)] for i in range(n)]


def compute_grid(n_axes, n_cols):
    return math.ceil(n_axes/n_cols), n_cols


# ---------- MAIN PLOTTER ----------
def plot_pair(rows_raw, rows_pred, figsize, n_cols, y_label=YLABEL):

    win_raw = group_rows_by_window(rows_raw)
    win_pred = group_rows_by_window(rows_pred)

    keys_raw  = sorted(win_raw.keys())
    keys_pred = sorted(win_pred.keys())

    # Combined list: 9 raw windows + 9 pred windows = 18
    tasks = [("raw",  k) for k in keys_raw] + \
            [("pred", k) for k in keys_pred]

    n_axes = len(tasks)
    n_rows, n_cols = compute_grid(n_axes, n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
        # ---- Add vertical gap between Raw and Reconstructed ----
    gap_index = len(keys_raw) - 1   # after the 9th subplot

    # Shift lower half down by adding more space above row 4
    for idx in range(gap_index + 1, len(axes)):
        ax = axes[idx]
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 - 0.4, pos.width, pos.height])


    for i, (tag, key) in enumerate(tasks):
        ax = axes[i]
        rows = win_raw[key] if tag == "raw" else win_pred[key]

        by_peak = defaultdict(list)
        for r in rows:
            by_peak[r["peak_label"]].append(r)

        colors = _scientific_cycle(len(by_peak))

        # -------- DRAW POINTS --------
        for j, (peak, rr) in enumerate(sorted(by_peak.items())):
            rr = sorted(rr, key=lambda x: x["field_T"])
            x = np.array([r["field_T"] for r in rr])
            y = np.array([r["R1_fit"] for r in rr])
            yerr = safe_yerr([r["R1_fit_err"] for r in rr])
            mkr = marker_for_n(rr[0]["n"])
            name = rr[0]["peak_label"]

            label = str(PEAK_NUMBER.get(name, name))

            ax.errorbar(
                x, y, yerr=yerr,
                fmt=mkr+"-", color=colors[j],
                linewidth=1, markersize=3, capsize=2,
                label=label
            )

        ax.set_xscale("log")

        row_idx = i // n_cols
        col_idx = i % n_cols

        # X labels bottom row only
        if row_idx == n_rows - 1:
            ax.set_xlabel(r"$B_0$ (T)")
        else:
            ax.set_xticklabels([])

        # # Y ticks only left
        # if col_idx != 0:
        #     ax.set_yticklabels([])
        ax.tick_params(axis="y", which="both", labelleft=True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.legend(frameon=False, fontsize=7, loc="best")

    # Add the titles centered ABOVE the two blocks
    # first block top-left axis
    axes[0].set_title("a) Raw data", loc="left", fontsize=9, pad=6)

    # middle block start index
    axes[len(keys_raw)].set_title("b) Reconstructed spectrum",
                                  loc="left", fontsize=9, pad=6)

    # Remove unused axes
    for k in range(n_axes, len(axes)):
        axes[k].axis("off")

    fig.supylabel(y_label, x=0.03)

    fig.subplots_adjust(
        left=0.10, right=1.0, top=0.96, bottom=0.10,
        wspace=0.05, hspace=0.40
    )
    plt.tight_layout()

    return fig


# ---------- MAIN ----------
def main():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
    })

    files = CONFIG.CSV_FILES
    if len(files) % 2 != 0:
        raise SystemExit("Need PAIRS of CSV files.")

    for i in range(0, len(files), 2):
        raw  = load_decay_csv(files[i], CONFIG.INCLUDE_FAILED)
        pred = load_decay_csv(files[i+1], CONFIG.INCLUDE_FAILED)

        fig = plot_pair(raw, pred, CONFIG.FIGSIZE, CONFIG.N_COLS, y_label=YLABEL)
        plt.show()


if __name__ == "__main__":
    main()
