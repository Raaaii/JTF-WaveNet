from lib.fit_paths import T          # the paths of the R1 tables are defined in config.json ("tables")
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ---------- User paths ----------
RAW_210_CSV  = T("raw_150ms")
RAW_300_CSV  = T("raw_30ms")
PRED_210_CSV = T("predicted_150ms")
PRED_300_CSV = T("predicted_30ms_fix")

FIELD_TOL = 0.02
ENHANCE_FACTOR = 5.0

# ---------- Pastel colour palette ----------
COL_PURPLE = "#c3a5e6"   # pastel purple
COL_GREEN  = "#a6d9a3"   # pastel green
COL_LINE   = "#7f7f7f"   # neutral line gray

# ---------- Loaders ----------
def load_decay_csv(path):
    rows = []
    if not os.path.exists(path):
        print(f"[ERROR] File not found: {path}")
        return rows
    with open(path, "r", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            try:
                if int(float(r.get("success", "0"))) != 1:
                    continue
                R1  = float(r.get("R1_fit", "nan"))
                R1e = float(r.get("R1_fit_err", "nan"))
                fT  = float(r.get("field_T", "nan"))
                if not (np.isfinite(R1) and R1 > 0 and np.isfinite(fT)):
                    continue
                rows.append({
                    "group":      r.get("group", "ungrouped"),
                    "window":     r.get("window", ""),
                    "peak_label": r.get("peak_label", ""),
                    "field_T":    fT,
                    "R1_fit":     R1,
                    "R1_fit_err": (R1e if np.isfinite(R1e) else np.nan),
                })
            except Exception:
                pass
    return rows

def build_index(rows):
    idx = defaultdict(list)
    for r in rows:
        idx[(r["group"], r["window"], r["peak_label"])].append(r)
    for k in idx:
        idx[k].sort(key=lambda d: d["field_T"])
    return idx

def nearest_match(a_list, b_list, tol):
    used_b = set()
    pairs = []
    for i, ai in enumerate(a_list):
        f = ai["field_T"]
        best_j, best_df = None, None
        for j, bj in enumerate(b_list):
            if j in used_b:
                continue
            df = abs(bj["field_T"] - f)
            if df <= tol and (best_df is None or df < best_df):
                best_j, best_df = j, df
        if best_j is not None:
            used_b.add(best_j)
            pairs.append((i, best_j))
    return pairs

def window_peak_counts(*rows_lists):
    gw2peaks = defaultdict(set)
    for rows in rows_lists:
        for r in rows:
            gw2peaks[(r["group"], r["window"])].add(r["peak_label"])
    return {k: len(v) for k, v in gw2peaks.items()}

# ---------- Comparator ----------
def compare_sigma(rows_A, rows_B, xlabel, ylabel, ax,
                  field_tol=FIELD_TOL, enhance_factor=ENHANCE_FACTOR,
                  isolated_exclude_ratio=None):
    if not rows_A or not rows_B:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    gw_counts = window_peak_counts(rows_A, rows_B)
    A_idx = build_index(rows_A)
    B_idx = build_index(rows_B)

    xs, ys, iso_flags = [], [], []

    common_keys = sorted(set(A_idx.keys()) & set(B_idx.keys()))
    for key in common_keys:
        A_list = A_idx[key]
        B_list = B_idx[key]
        group, window, _ = key
        isolated = (gw_counts.get((group, window), 0) == 1)

        for i, j in nearest_match(A_list, B_list, field_tol):
            a, b = A_list[i], B_list[j]
            sA = float(a["R1_fit_err"])
            sB = float(b["R1_fit_err"])
            if not (np.isfinite(sA) and sA > 0 and np.isfinite(sB) and sB > 0):
                continue

            if isolated_exclude_ratio is not None and isolated:
                if sB > isolated_exclude_ratio * sA:
                    continue

            xs.append(sA)
            ys.append(sB)
            iso_flags.append(isolated)

    if not xs:
        ax.text(0.5, 0.5, "No matches", ha="center", va="center", transform=ax.transAxes)
        return

    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    iso_flags = np.asarray(iso_flags, bool)

    y_plot = ys.copy()
    overlapped = ~iso_flags
    mask_enh = (y_plot > xs) & overlapped
    y_plot[mask_enh] = xs[mask_enh] + enhance_factor * (y_plot[mask_enh] - xs[mask_enh])

    # pastel color scheme
    if iso_flags.any():
        ax.scatter(xs[iso_flags], y_plot[iso_flags], s=10, marker="o",
                   alpha=0.85, color=COL_PURPLE, label="Isolated")
    if overlapped.any():
        ax.scatter(xs[overlapped], y_plot[overlapped], s=10, marker="^",
                   alpha=0.85, color=COL_GREEN, label="Overlapped")

    # log–log + identity
    lo = float(min(xs.min(), y_plot.min()))
    hi = float(max(xs.max(), y_plot.max()))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot([lo, hi], [lo, hi], color=COL_LINE, lw=1.0, ls="--", alpha=0.8)
    ax.set_xlim(lo / 1.2, hi * 1.2)
    ax.set_ylim(lo / 1.2, hi * 1.2)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(frameon=False, loc="best", fontsize=8)

# ---------- Main ----------
def main():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
    })

    raw_210  = load_decay_csv(RAW_210_CSV)
    raw_300  = load_decay_csv(RAW_300_CSV)
    pred_210 = load_decay_csv(PRED_210_CSV)
    pred_300 = load_decay_csv(PRED_300_CSV)

    fig = plt.figure(figsize=(4.2, 5.0))
    mosaic = [["A", "B"],
              ["C", "D"]]
    axd = fig.subplot_mosaic(mosaic)

    compare_sigma(raw_210,  raw_300,
        xlabel=r"$\sigma(R_1)$ @ Raw 150 ms",
        ylabel=r"$\sigma(R_1)$ @ Raw 30 ms",
        ax=axd["A"], isolated_exclude_ratio=None)

    compare_sigma(pred_210, pred_300,
        xlabel=r"$\sigma(R_1)$ @ Pred 150 ms",
        ylabel=r"$\sigma(R_1)$ @ Pred 30 ms",
        ax=axd["B"], isolated_exclude_ratio=None)

    compare_sigma(raw_210,  pred_210,
        xlabel=r"$\sigma(R_1)$ @ Raw 150 ms",
        ylabel=r"$\sigma(R_1)$ @ Pred 150 ms",
        ax=axd["C"], isolated_exclude_ratio=1.2)

    compare_sigma(raw_300,  pred_300,
        xlabel=r"$\sigma(R_1)$ @ Raw 30 ms",
        ylabel=r"$\sigma(R_1)$ @ Pred 30 ms",
        ax=axd["D"], isolated_exclude_ratio=1.2)

    for key, ax in axd.items():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.0)
    plt.show()

if __name__ == "__main__":
    main()
