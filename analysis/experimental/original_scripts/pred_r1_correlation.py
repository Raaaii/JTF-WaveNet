#!/usr/bin/env python3
from lib.fit_paths import T          # the paths of the R1 tables are defined in config.json ("tables")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import math

# ---- uniform typography ----
plt.rcParams["font.size"] = 10
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10


# === INPUTS ===

P150 = Path(T("raw_150ms"))  # 150 ms
P030 = Path(T("raw_30ms"))    # 30 ms
OUT  = Path("correlation_plots")
OUT.mkdir(parents=True, exist_ok=True)

FIELD_DECIMALS = 6  # rounding tolerance for field_T matching

def norm_text(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True))

def load_and_prepare(path: Path, tag: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[INFO] {tag}: loaded {len(df)} rows from {path}")
    if "success" in df.columns:
        df = df.loc[df["success"] == 1].copy()
        print(f"[INFO] {tag}: kept {len(df)} successful fits")

    need = {"field_T","group","window","peak_label","n","R1_fit","R1_fit_err"}
    miss = need - set(df.columns)
    if miss:
        raise KeyError(f"{tag}: missing required columns: {sorted(miss)}")

    df["group_norm"]  = norm_text(df["group"])
    df["window_norm"] = norm_text(df["window"])
    df["peak_norm"]   = norm_text(df["peak_label"])
    df["n"] = df["n"].astype(int)
    df["field_key"] = np.round(df["field_T"].astype(float), FIELD_DECIMALS)

    agg = (df
           .groupby(["field_key","group_norm","window_norm","peak_norm","n"], as_index=False)
           .agg({
               "field_T": "first",
               "group": "first",
               "window": "first",
               "peak_label": "first",
               "R1_fit": "median",
               "R1_fit_err": "median"
           }))
    agg = agg.rename(columns={
        "R1_fit": f"R1_{tag}",
        "R1_fit_err": f"R1e_{tag}"
    })
    print(f"[INFO] {tag}: reduced to {len(agg)} unique (field, group, window, peak, n)")
    return agg

# --- Load & merge ---
d150 = load_and_prepare(P150, "150ms")
d030 = load_and_prepare(P030, "30ms")

keys = ["field_key","group_norm","window_norm","peak_norm","n"]
merged = d150.merge(d030, on=keys, how="inner", suffixes=("_150","_30"))
print(f"[INFO] matched pairs: {len(merged)}")
if merged.empty:
    d150[keys + ["group","window","peak_label","field_T"]].drop_duplicates().to_csv(OUT/"keys_150ms.csv", index=False)
    d030[keys + ["group","window","peak_label","field_T"]].drop_duplicates().to_csv(OUT/"keys_30ms.csv", index=False)
    raise SystemExit(f"[ERROR] No matches. Wrote diagnostics to {OUT}/keys_*.csv")

# --- Arrays ---
x  = merged["R1_150ms"].to_numpy(float)
y  = merged["R1_30ms"].to_numpy(float)
xe = merged["R1e_150ms"].to_numpy(float)
ye = merged["R1e_30ms"].to_numpy(float)

mask = np.isfinite(x) & np.isfinite(y)
xv, yv = x[mask], y[mask]
xev, yev = xe[mask], ye[mask]
npts = xv.size
print(f"[INFO] finite points: n={npts}")

# Stats (linear fit on linear scale)
if npts >= 2:
    a, b = np.polyfit(xv, yv, 1)
else:
    a, b = np.nan, np.nan
rmse = np.sqrt(np.mean((yv - xv)**2)) if npts >= 1 else np.nan

# ---------------------------
# PLOT 1: linear scatter (kept from your script)
# ---------------------------
fig, ax = plt.subplots(figsize=(6.2, 5.8), dpi=140)

finite_err = np.isfinite(xev) & np.isfinite(yev)
if finite_err.any():
    ax.errorbar(xv[finite_err], yv[finite_err],
                xerr=xev[finite_err], yerr=yev[finite_err],
                fmt="o", ms=3, alpha=0.6, linewidth=0.8, capsize=2, label="R1 ± stderr")

ax.plot(xv, yv, "o", ms=4, alpha=0.85, label="R1 pairs")

if npts >= 1:
    lo = float(np.nanmin([xv.min(), yv.min()]))
    hi = float(np.nanmax([xv.max(), yv.max()]))
    pad = 0.05*(hi - lo if hi > lo else 1.0)
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], "-", lw=1.2, label="y = x (ideal)")
    if np.isfinite(a) and np.isfinite(b):
        xx = np.linspace(lo, hi, 200)
        ax.plot(xx, a*xx + b, "--", lw=1.0, label=f"fit: y = {a:.3f}x + {b:.3f}")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)

ax.set_xlabel("R1 @ 150 ms stabilization [s⁻¹]")
ax.set_ylabel("R1 @ 30 ms stabilization [s⁻¹]")
# ax.text(0.02, 0.98, f"n={npts}\nRMSE(y−x)={rmse:.3g}",
#         transform=ax.transAxes, va="top", ha="left")
ax.legend(frameon=False, loc="best")
fig.tight_layout()
fig_path1 = OUT / "R1_corr_all_fields_all_peaks.png"
plt.savefig(fig_path1, dpi=200)
print(f"[SAVE] {fig_path1}")

# ---------------------------
# PLOT 1b: LOG–LOG with ± mean percentage deviation (MAPE) bands
# ---------------------------
log_mask = (xv > 0) & (yv > 0)  # log requires positive values
xlog, ylog = xv[log_mask], yv[log_mask]
nlog = xlog.size
mape = np.nan if nlog == 0 else float(np.mean(np.abs(ylog - xlog) / xlog))  # mean absolute % error vs 150ms
mape_pct = (np.nan if not np.isfinite(mape) else 100.0*mape)

figL, axL = plt.subplots(figsize=(6.2, 5.8), dpi=140)
axL.plot(xlog, ylog, "o", ms=4, alpha=0.9, label="R1 pairs")
if nlog:
    lo = float(min(xlog.min(), ylog.min()))
    hi = float(max(xlog.max(), ylog.max()))
    xx = np.logspace(np.log10(lo), np.log10(hi), 256)
    axL.plot(xx, xx, "-", lw=1.2, color="black", label="y = x (ideal)")
    if np.isfinite(mape) and mape > 0:
        upper = xx * (1.0 + mape)
        lower = xx * (1.0 - mape)
        axL.fill_between(xx, lower, upper, color="purple", alpha=0.15,
                         label=f"±MAPE ({mape_pct:.1f}%) band")
        axL.plot(xx, upper, "--", lw=0.8, color="purple")
        axL.plot(xx, lower, "--", lw=0.8, color="purple")


axL.set_xscale("log"); axL.set_yscale("log")
axL.set_xlabel("R1 @ 150 ms [s⁻¹] (log)")
axL.set_ylabel("R1 @ 30 ms [s⁻¹] (log)")
axL.legend(frameon=False, loc="best")
figL.tight_layout()
fig_path1b = OUT / "R1_corr_loglog_with_MPD_bands.png"
plt.savefig(fig_path1b, dpi=200)
print(f"[SAVE] {fig_path1b}")

# ---------------------------
# PLOT 2: per-peak small multiples (unchanged)
# ---------------------------
# ---------------------------
# PLOT 2: all-peak correlation — compact version
#   • each subplot has its own y-scale
#   • no titles, no grid
#   • smaller figure and tighter layout
#   • Arial font 12 already set globally
# ---------------------------

merged["peak_label"] = merged["peak_label_150"]
peaks = merged["peak_label"].dropna().unique().tolist()
peaks.sort()

n = len(peaks)
ncols = 4
nrows = math.ceil(n / ncols)

# Smaller figure overall
fig2, axes = plt.subplots(nrows=nrows, ncols=ncols,
                          figsize=(2.2*ncols, 2.0*nrows))
axes = np.atleast_1d(axes).ravel()

for i, pk in enumerate(peaks):
    axp = axes[i]
    sub = merged.loc[merged["peak_label"] == pk]
    xs = sub["R1_150ms"].to_numpy(float)
    ys = sub["R1_30ms"].to_numpy(float)
    m = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[m], ys[m]

    if xs.size == 0:
        axp.axis("off")
        continue

    # scatter points
    axp.plot(xs, ys, "o", ms=2.2, alpha=0.85)

    # fit line y=x for reference
    lo = float(np.nanmin([xs.min(), ys.min()]))
    hi = float(np.nanmax([xs.max(), ys.max()]))
    pad = 0.08 * (hi - lo if hi > lo else 1.0)
    lo, hi = lo - pad, hi + pad
    axp.plot([lo, hi], [lo, hi], "-", lw=0.8)

    # custom axes — different y-scale allowed
    axp.set_xlim(lo, hi)
    axp.set_ylim(lo, hi)

    # no titles, no grid
    axp.grid(False)

    # minimalist labeling
    r, c = divmod(i, ncols)
    if r == nrows - 1:
        axp.set_xlabel("R1 @150 ms [s⁻¹]", labelpad=1)
    else:
        axp.set_xlabel("")
        axp.set_xticklabels([])
    if c == 0:
        axp.set_ylabel("R1 @ 30 ms [s⁻¹]", labelpad=1)
    else:
        axp.set_ylabel("")
        axp.set_yticklabels([])

# hide unused axes
for j in range(i+1, len(axes)):
    axes[j].axis("off")

# tight spacing
fig2.subplots_adjust(wspace=0.15, hspace=0.15)
fig2.tight_layout()

fig_path2 = OUT / "R1_corr_per_peak_compact.png"
plt.savefig(fig_path2, dpi=200)
print(f"[SAVE] {fig_path2}")

# ---------------------------
# PLOT 3: Histogram of normalized residuals (z-scores)
#   z = (y - x) / sqrt(xe^2 + ye^2)
# ---------------------------
den = np.sqrt(np.square(xev) + np.square(yev))
zmask = np.isfinite(den) & (den > 0) & np.isfinite(xv) & np.isfinite(yv)
z = (yv[zmask] - xv[zmask]) / den[zmask]

mu = float(np.mean(z)) if z.size else np.nan
sd = float(np.std(z, ddof=1)) if z.size > 1 else np.nan

figH, axH = plt.subplots(figsize=(6.2, 4.2), dpi=140)
axH.hist(z, bins=30, density=True, alpha=0.8, edgecolor="none")
# Standard normal overlay
zz = np.linspace(-4, 4, 401)
phi = (1/np.sqrt(2*np.pi))*np.exp(-0.5*zz**2)
axH.plot(zz, phi, "-", lw=1.5, label="N(0,1)")

axH.set_xlabel(r"$(R1_{30}-R1_{150}) / \sqrt{\sigma_{150}^2+\sigma_{30}^2}$")
axH.set_ylabel("Density")
axH.legend(frameon=False, loc="best")
figH.tight_layout()
fig_path3 = OUT / "R1_normalized_residual_hist.png"
plt.show()
print(f"[SAVE] {fig_path3}")

# --- Write merged tidy table (unchanged) ---
cols_keep = [
    "field_T_150","field_T_30","field_key",
    "group_150","window_150","peak_label_150","n",
    "R1_150ms","R1e_150ms","R1_30ms","R1e_30ms"
]
cols_keep = [c for c in cols_keep if c in merged.columns]
merged_out = OUT / "R1_correlation_merged_by_field_peak.csv"
merged[cols_keep].to_csv(merged_out, index=False)
print(f"[DONE] wrote merged data: {merged_out}")
