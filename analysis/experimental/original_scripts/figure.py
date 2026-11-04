#!/usr/bin/env python3
from lib.fit_paths import T          # the paths of the R1 tables are defined in config.json ("tables")
import os
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= Global style =========
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

FIELD_DECIMALS = 6

# ---------- Paths for R1 (MAPE) ----------
P150_PRED = Path(T("predicted_150ms"))
P030_PRED = Path(T("predicted_30ms_fix"))
P150_RAW  = Path(T("raw_150ms"))
P030_RAW  = Path(T("raw_30ms"))

# ---------- Paths for sigma ----------
RAW_210_CSV  = T("raw_150ms")
RAW_300_CSV  = T("raw_30ms")
PRED_210_CSV = T("predicted_150ms")
PRED_300_CSV = T("predicted_30ms")

# ---------- Pastel colour palette for sigma ----------
COL_PURPLE = "#c3a5e6"   # isolated
COL_GREEN  = "#a6d9a3"   # overlapped
COL_LINE   = "#7f7f7f"   # neutral line gray



# ========= Helpers for R1 MAPE plots =========
def norm_text(s):
    return s.astype(str).str.strip().str.lower().str.replace(r"\s+"," ", regex=True)


def load_and_prepare(path, tag):
    df = pd.read_csv(path)
    if "success" in df.columns:
        df = df[df["success"] == 1]

    df["group_norm"]  = norm_text(df["group"])
    df["window_norm"] = norm_text(df["window"])
    df["peak_norm"]   = norm_text(df["peak_label"])
    df["n"]           = df["n"].astype(int)
    df["field_key"]   = np.round(df["field_T"], FIELD_DECIMALS)

    out = df.groupby(
        ["field_key", "group_norm", "window_norm", "peak_norm", "n"],
        as_index=False
    ).agg({"R1_fit": "median"})

    return out.rename(columns={"R1_fit": f"R1_{tag}"})


def build_pairs(p1, p2, label):
    tag1, tag2 = f"{label}_150", f"{label}_30"
    d1 = load_and_prepare(p1, tag1)
    d2 = load_and_prepare(p2, tag2)

    keys = ["field_key", "group_norm", "window_norm", "peak_norm", "n"]
    merged = d1.merge(d2, on=keys)

    x = merged[f"R1_{tag1}"].to_numpy(float)
    y = merged[f"R1_{tag2}"].to_numpy(float)

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    return dict(
        x=x,
        y=y,
        rmse=np.sqrt(np.mean((y - x) ** 2)) if len(x) else np.nan,
        n=len(x)
    )


def add_mape_band(ax, x, y, lo, hi):
    """Adds scatter, ideal line, ±MAPE band."""
    ax.plot(x, y, "o", ms=3, alpha=0.85) # label=f"{label_pairs} (n={len(x)})")

    mask = (x > 0) & (y > 0)
    xv, yv = x[mask], y[mask]

    if len(xv) == 0:
        ax.text(0.5, 0.5, "No positive values", ha="center", va="center",
                transform=ax.transAxes)
        return

    mape = float(np.mean(np.abs(yv - xv) / xv))
    mape_pct = 100 * mape

    xx = np.logspace(np.log10(lo), np.log10(hi), 400)
    ax.plot(xx, xx, "-", lw=1.0, color="black", label="x=y")

    if mape > 0:
        upper = xx * (1 + mape)
        lower = xx * (1 - mape)

        ax.fill_between(xx, lower, upper, color="purple", alpha=0.15)
        ax.plot(xx, upper, "--", lw=0.8, color="purple")
        ax.plot(xx, lower, "--", lw=0.8, color="purple")
        ax.plot([], [], color="purple", ls="--")
    else:
        ax.text(0.5, 0.5, "MAPE = 0", ha="center", va="center",
                transform=ax.transAxes)


# ========= Helpers for sigma plots (from all_sigma_corr.py) =========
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

FIELD_TOL = 0.02
ENHANCE_FACTOR = 5.0
def window_peak_counts(*rows_lists):
    gw2peaks = defaultdict(set)
    for rows in rows_lists:
        for r in rows:
            gw2peaks[(r["group"], r["window"])].add(r["peak_label"])
    return {k: len(v) for k, v in gw2peaks.items()}


def compare_sigma(
    rows_raw,
    rows_pred,
    xlabel,
    ylabel,
    ax,
    field_tol=FIELD_TOL,
    enhance_factor=ENHANCE_FACTOR,
    isolated_exclude_ratio=None,
):
    if not rows_raw or not rows_pred:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    gw_counts = window_peak_counts(rows_raw, rows_pred)
    A_idx = build_index(rows_raw)
    B_idx = build_index(rows_pred)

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

    if iso_flags.any():
        ax.scatter(xs[iso_flags], y_plot[iso_flags], s=8, marker="o",
                   alpha=0.85, color=COL_PURPLE, label="Isolated")
    if overlapped.any():
        ax.scatter(xs[overlapped], y_plot[overlapped], s=8, marker="^",
                   alpha=0.85, color=COL_GREEN, label="Overlapped")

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

    ratio = ys / xs                      
    abs_rel_err = np.abs(ys - xs) / xs   #raw data is xs (larger than ys predictions)

    mean_abs_rel_err_pct = 100.0 * float(np.mean(abs_rel_err))

    n_pairs = len(xs)

    print(
        f"[SIGMA] {xlabel} vs {ylabel} | n={n_pairs} | "
        f"mean abs rel err: {mean_abs_rel_err_pct:.1f}% | "
    )



# ========= Main combined mosaic =========
def main():
    # ---- R1 data (raw & pred) ----
    raw_pairs  = build_pairs(P150_RAW,  P030_RAW,  "raw")
    pred_pairs = build_pairs(P150_PRED, P030_PRED, "pred")

    all_vals = np.concatenate([
        raw_pairs["x"], raw_pairs["y"],
        pred_pairs["x"], pred_pairs["y"]
    ])
    lo_all, hi_all = float(all_vals.min()), float(all_vals.max())
    lo_all = max(lo_all * 0.9, 1e-6)
    hi_all = hi_all * 1.1

    # ---- sigma data ----
    raw_210  = load_decay_csv(RAW_210_CSV)
    raw_300  = load_decay_csv(RAW_300_CSV)
    pred_210 = load_decay_csv(PRED_210_CSV)
    pred_300 = load_decay_csv(PRED_300_CSV)

    # ---- Figure: 2x2 mosaic ----
    fig, axd = plt.subplot_mosaic(
        [["A", "B"],
         ["C", "D"]],
        figsize=(3.5, 3.5),
    )

    axA, axB, axC, axD = axd["A"], axd["B"], axd["C"], axd["D"]

    # ----- (a) R1 raw: 150 vs 30 -----
    add_mape_band(axA, raw_pairs["x"], raw_pairs["y"], lo_all, hi_all)
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlim(lo_all, hi_all); axA.set_ylim(lo_all, hi_all)
    axA.set_xlabel("R1 @ 150 ms (raw)")
    axA.set_ylabel("R1 @ 30 ms (raw)")
    axA.text(-0.20, 1.05, "(a)", transform=axA.transAxes)

    axA.legend(frameon=False, loc="upper left", fontsize=8)

    # ----- (b) R1 pred: 150 vs 30 -----
    add_mape_band(axB, pred_pairs["x"], pred_pairs["y"], lo_all, hi_all)
    axB.set_xscale("log"); axB.set_yscale("log")
    axB.set_xlim(lo_all, hi_all); axB.set_ylim(lo_all, hi_all)
    axB.set_xlabel("R1 @ 150 ms (pred)")
    axB.set_ylabel("R1 @ 30 ms (pred)")
    axB.text(-0.20, 1.05, "(b)", transform=axB.transAxes)

    axB.legend(frameon=False, loc="upper left", fontsize=8)

    # ----- (c) sigma: raw vs pred at 210 (150 ms) -----


    # ----- (c) sigma: raw vs pred at 210 (150 ms) -----
    compare_sigma(
        raw_210,
        pred_210,
        xlabel=r"$\sigma(R_1)$ Raw 150 ms",
        ylabel=r"$\sigma(R_1)$ Pred 150 ms",
        ax=axC,
        isolated_exclude_ratio=1.2,
    )
    axC.set_yscale("log")
    axC.set_ylim(1e-3, 1e1)
    axC.text(-0.20, 1.05, "(c)", transform=axC.transAxes)

    # ----- (d) sigma: raw vs pred at 300 (30 ms) -----
    compare_sigma(
        raw_300,
        pred_300,
        xlabel=r"$\sigma(R_1)$ Raw 150 ms",
        ylabel=r"$\sigma(R_1)$ Pred 30 ms",
        ax=axD,
        isolated_exclude_ratio=1.2,
    )
    axD.set_yscale("log")
    axD.set_ylim(1e-3, 1e1)
    axD.text(-0.20, 1.05, "(d)", transform=axD.transAxes)




    # cosmetic: remove top/right spines
    for ax in axd.values():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
