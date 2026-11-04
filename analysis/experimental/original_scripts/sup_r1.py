#!/usr/bin/env python3
from lib.fit_paths import T          # the paths of the R1 tables are defined in config.json ("tables")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import math

# -------------------------
# GLOBAL APPEARANCE
# -------------------------
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
})
plt.rcParams["text.usetex"] = False
plt.rcParams["svg.fonttype"] = "none"
# -------------------------
# INPUT PATHS
# -------------------------
P150 = Path(T("predicted_150ms"))
P030 = Path(T("predicted_30ms_fix"))

R150 = Path(T("raw_150ms"))
R030 = Path(T("raw_30ms"))

OUT = Path("correlation_plots")
OUT.mkdir(parents=True, exist_ok=True)

FIELD_DECIMALS = 6




# -------------------------
# HELPERS
# -------------------------
def norm_text(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )

def load_and_prepare(path: Path, tag: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "success" in df.columns:
        df = df[df["success"] == 1]

    req = {"field_T","group","window","peak_label","n","R1_fit","R1_fit_err"}
    if not req.issubset(df.columns):
        raise KeyError(f"Missing columns in {path}")

    df["group_norm"]  = norm_text(df["group"])
    df["window_norm"] = norm_text(df["window"])
    df["peak_norm"]   = norm_text(df["peak_label"])
    df["n"]           = df["n"].astype(int)
    df["field_key"]   = np.round(df["field_T"], FIELD_DECIMALS)

    agg = (
        df.groupby(["field_key","group_norm","window_norm","peak_norm","n"], as_index=False)
        .agg({
            "field_T": "first",
            "group": "first",
            "window": "first",
            "peak_label": "first",
            "R1_fit": "median",
            "R1_fit_err": "median"
        })
    )

    agg = agg.rename(columns={
        "R1_fit": f"R1_{tag}",
        "R1_fit_err": f"R1e_{tag}"
    })

    return agg

# -------------------------
# MERGE RAW + PRED
# -------------------------
dP150 = load_and_prepare(P150, "pred150")
dP030 = load_and_prepare(P030, "pred30")
dR150 = load_and_prepare(R150, "raw150")
dR030 = load_and_prepare(R030, "raw30")

keys = ["field_key","group_norm","window_norm","peak_norm","n"]

merged_pred = dP150.merge(dP030, on=keys, how="inner")
merged_raw  = dR150.merge(dR030, on=keys, how="inner")

# -------------------------
# FUNCTION: correlation plots
# -------------------------
def extract_xy(df, colA, colB, colAe, colBe):
    A  = df[colA].to_numpy(float)
    B  = df[colB].to_numpy(float)
    Ae = df[colAe].to_numpy(float)
    Be = df[colBe].to_numpy(float)

    m = np.isfinite(A) & np.isfinite(B)
    return A[m], B[m], Ae[m], Be[m]

def plot_linear(ax, xv, yv, xev, yev, title):
    finite_err = np.isfinite(xev) & np.isfinite(yev)
    if finite_err.any():
        ax.errorbar(
            xv[finite_err], yv[finite_err],
            xerr=xev[finite_err], yerr=yev[finite_err],
            fmt="o", ms=3, alpha=0.6, capsize=2
        )

    ax.plot(xv, yv, "o", ms=4, alpha=0.85)

    if len(xv) >= 2:
        lo = float(min(xv.min(), yv.min()))
        hi = float(max(xv.max(), yv.max()))
        pad = 0.05 * (hi - lo)
        lo -= pad; hi += pad
        ax.plot([lo, hi], [lo, hi], "-", lw=1.0)
        a, b = np.polyfit(xv, yv, 1)
        xx = np.linspace(lo, hi, 200)
        ax.plot(xx, a*xx+b, "--", lw=1.0)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)

    ax.set_title(title, loc="left")
    ax.set_xlabel(r"$\mathrm{R_1}$ @ 150 ms [$\mathrm{s^{-1}}$]")
    ax.set_ylabel(r"$\mathrm{R_1}$ @ 30 ms [$\mathrm{s^{-1}}$]")

def plot_log(ax, xv, yv, title):

    # --- select positive values (log domain) ---
    m = (xv > 0) & (yv > 0)
    x, y = xv[m], yv[m]
    nlog = len(x)

    # --- compute MAPE (Mean Absolute Percentage Error) ---
    mape = np.nan if nlog == 0 else float(np.mean(np.abs(y - x) / x))
    mape_pct = (np.nan if not np.isfinite(mape) else 100.0 * mape)

    # --- scatter ---
    ax.plot(x, y, "o", ms=4, alpha=0.9, label="R1 pairs")

    if nlog > 1:

        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        xx = np.logspace(np.log10(lo), np.log10(hi), 256)

        # identity line
        ax.plot(xx, xx, "-", lw=1.2, color="black", label="y = x (ideal)")

        # --- MAPE band ---
        if np.isfinite(mape) and mape > 0:
            upper = xx * (1.0 + mape)
            lower = xx * (1.0 - mape)

            ax.fill_between(
                xx, lower, upper,
                color="purple", alpha=0.15,
                label=f"±MAPE ({mape_pct:.1f}%)"
            )
            ax.plot(xx, upper, "--", lw=0.8, color="purple")
            ax.plot(xx, lower, "--", lw=0.8, color="purple")

    # --- axes formatting ---
    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_title(title, loc="left")
    ax.set_xlabel(r"$\mathrm{R_1}$ @ 150 ms (log) [$\mathrm{s^{-1}}$]")
    ax.set_ylabel(r"$\mathrm{R_1}$ @ 30 ms (log) [$\mathrm{s^{-1}}$]")

    ax.legend(frameon=False, loc="best")

# -------------------------
# FIGURE A–D (2×2 GRID)
# -------------------------
fig, axs = plt.subplots(2, 2, figsize=(7, 6.8))

# RAW
xvR, yvR, xevR, yevR = extract_xy(merged_raw, "R1_raw150", "R1_raw30", "R1e_raw150", "R1e_raw30")
plot_linear(axs[0,0], xvR, yvR, xevR, yevR, "a) RAW Linear correlation")
plot_log   (axs[1,0], xvR, yvR, "c) RAW Log–log correlation")

# PRED
xvP, yvP, xevP, yevP = extract_xy(merged_pred, "R1_pred150", "R1_pred30", "R1e_pred150", "R1e_pred30")
plot_linear(axs[0,1], xvP, yvP, xevP, yevP, "b) PRED Linear correlation")
plot_log   (axs[1,1], xvP, yvP, "d) PRED Log–log correlation")

plt.tight_layout()
# plt.show()

# -------------------------
# PER-PEAK GRID FUNCTION
# -------------------------
# ---------- PEAK → NUMBER ----------
PEAK_NUMBER = {
    "singlet_7p78": 1, "doublet_7p72": 2, "doublet_7p56": 3,
    "singlet_7p34": 4, "triplet_7p30": 5, "triplet_7p22": 6,
    "singlet_7p09": 7, "triplet_4p08": 8, "quartet_4p01": 9,
    "quartet_3p81": 10, "quartet_3p77": 11, "doublet_3p52": 12,
    "quartet_3p35": 13, "quartet_3p26": 14, "quartet_3p16": 15,
    "doublet_1p51": 16,
}

# -------------------------
# PER-PEAK GRID FUNCTION
# -------------------------
def per_peak_plot(df, tag):

    # ---- SORT PEAKS BY DEFINED ORDER ----
    peaks = sorted(
        df["peak_label"].dropna().unique(),
        key=lambda p: PEAK_NUMBER.get(p, 9999)
    )

    n = len(peaks)
    ncols = 4
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(7, 7))
    axes = axes.ravel()

    # ❌ Remove field labels → do NOT print field info anymore
    # (no fig.text(...) here)







    for i, pk in enumerate(peaks):
        ax = axes[i]
        sub = df[df["peak_label"] == pk]

        xs = sub["R1_150ms"].to_numpy(float)
        ys = sub["R1_30ms"].to_numpy(float)
        m = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[m], ys[m]

        if xs.size == 0:
            ax.axis("off")
            continue

        ax.plot(xs, ys, "o", ms=2.2, alpha=0.9, color="#c3a5e6")

        lo = float(min(xs.min(), ys.min()))
        hi = float(max(xs.max(), ys.max()))
        pad = 0.10 * (hi - lo)
        lo -= pad; hi += pad

        ax.plot([lo, hi], [lo, hi], "-", lw=0.7, color="black")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

        ax.tick_params(axis="both", which="both", length=3, width=0.6)

        peak_no = PEAK_NUMBER.get(pk, "?")
        ax.text(
            0.03, 0.97, f"{peak_no}",
            ha="left", va="top",
            transform=ax.transAxes,
            fontsize=8
        )

        r, c = divmod(i, ncols)
        if r == nrows - 1:
            ax.set_xlabel(r"$\mathrm{R_1}$ @150 ms [$\mathrm{s^{-1}}$]")


    # for i, pk in enumerate(peaks):
    #     ax = axes[i]
    #     sub = df[df["peak_label"] == pk]

    #     xs = sub["R1_150ms"].to_numpy(float)
    #     ys = sub["R1_30ms"].to_numpy(float)
    #     m = np.isfinite(xs) & np.isfinite(ys)
    #     xs, ys = xs[m], ys[m]

    #     if xs.size == 0:
    #         ax.axis("off")
    #         continue

    #     # pastel scatter
    #     ax.plot(xs, ys, "o", ms=2.2, alpha=0.9, color="#c3a5e6")

    #     # diagonal reference line
    #     lo = float(min(xs.min(), ys.min()))
    #     hi = float(max(xs.max(), ys.max()))
    #     pad = 0.10 * (hi - lo)
    #     lo -= pad; hi += pad

    #     ax.plot([lo, hi], [lo, hi], "-", lw=0.7, color="black")
    #     ax.set_xlim(lo, hi)
    #     ax.set_ylim(lo, hi)
    #     # shared Y-axis label



    #     # ---------- INTERNAL MINI-LEGEND (PUT IT HERE) ----------
    #     peak_no = PEAK_NUMBER.get(pk, "?")
    #     ax.text(
    #         0.03, 0.97,
    #         f"{peak_no}",
    #         ha="left", va="top",
    #         transform=ax.transAxes,
    #         fontsize=8,
    #         fontfamily="Arial"
    #     )
    #     # ---------------------------------------------------------

    #     r, c = divmod(i, ncols)
    #     if r == nrows - 1:
    #         ax.set_xlabel(r"$\mathrm{R_1}$ @150 ms [$\mathrm{s^{-1}}$]")
    #     else:
    #         ax.set_xticklabels([])

    #     ax.set_yticklabels([])
    fig.text(
        0.07, 0.5,
        r"$\mathrm{R_1}$ @ 30 ms [$\mathrm{s^{-1}}$]",
        rotation="vertical",
        ha="center", va="center",
        fontsize=8, fontfamily="Arial"
    )
    plt.tight_layout()
    plt.show()


# ========== FIELD_T FIX (robust for any merge suffix) ==========
if "field_T_150ms" in merged_raw.columns:
    merged_raw["field_T"] = merged_raw["field_T_150ms"]
elif "field_T_x" in merged_raw.columns:
    merged_raw["field_T"] = merged_raw["field_T_x"]
elif "field_T" in merged_raw.columns:
    merged_raw["field_T"] = merged_raw["field_T"]
else:
    raise KeyError("No field_T column found in merged_raw")

if "field_T_150ms" in merged_pred.columns:
    merged_pred["field_T"] = merged_pred["field_T_150ms"]
elif "field_T_x" in merged_pred.columns:
    merged_pred["field_T"] = merged_pred["field_T_x"]
elif "field_T" in merged_pred.columns:
    merged_pred["field_T"] = merged_pred["field_T"]
else:
    raise KeyError("No field_T column found in merged_pred")

# ========== PEAK LABEL FIX ==========
for df, label in [(merged_raw, "raw150"), (merged_pred, "pred150")]:
    # test likely names
    if "peak_label_150ms" in df.columns:
        df["peak_label"] = df["peak_label_150ms"]
    elif "peak_label_x" in df.columns:
        df["peak_label"] = df["peak_label_x"]
    elif "peak_label" in df.columns:
        df["peak_label"] = df["peak_label"]
    else:
        raise KeyError(f"No peak_label column found in {label}")

# -------------------------

# RUN PER-PEAK PLOTS
# -------------------------
per_peak_plot(
    merged_raw.rename(columns={
        "R1_raw150": "R1_150ms",
        "R1_raw30":  "R1_30ms"
    }),
    tag="RAW"
)

per_peak_plot(
    merged_pred.rename(columns={
        "R1_pred150": "R1_150ms",
        "R1_pred30":  "R1_30ms"
    }),
    tag="PRED"
)
