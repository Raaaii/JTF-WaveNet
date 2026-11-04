#!/usr/bin/env python3
"""
Global fit statistics: target vs predicted amplitudes from the per-spectrum fits.

Reads  <spectra>/<n>/global_amp_corr.csv and global_r2_corr.csv (written by 3_fit.py)
Writes figures + the filtered amplitude pairs to a NEW folder fit_statistics_<timestamp>
(inside the run, or in out_dir for the reference data). Existing data is never touched.

Plots: correlation (y=x, +-MAE band), 2D histogram of |error| vs target, residual
histogram, QQ plot, homoscedasticity, error CDF, KDE, Bland-Altman.

    python 4_plot_statistics.py [--run <run folder>] [--save] [--no-show]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import scienceplots  # noqa: F401  (registers the 'science' style)
from scipy.stats import anderson, normaltest, pearsonr, shapiro, spearmanr

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import load_cfg, new_dir, numeric_subfolders, resolve_run

plt.style.use(["science"])
mpl.rcParams.update(
    {
        "text.usetex": False,
        "svg.fonttype": "none",
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 12,
    }
)

R2_MAX = 8  # drop relaxation-rate pairs above this (either side)


# =====================
# Collection
# =====================
def collect_pairs(data_dir: Path, amplitude_rel_tol: float):
    """Gather (target, predicted) amplitude and R2 pairs over all spectrum folders."""
    t_amp, p_amp, t_r2, p_r2 = [], [], [], []

    for folder in numeric_subfolders(data_dir):
        amp_path = folder / "global_amp_corr.csv"
        r2_path = folder / "global_r2_corr.csv"

        if r2_path.exists():
            df_r2 = pd.read_csv(r2_path)
            if {"Target R2", "Predicted R2"}.issubset(df_r2.columns):
                for t, p in zip(df_r2["Target R2"], df_r2["Predicted R2"]):
                    if t <= R2_MAX and p <= R2_MAX:
                        t_r2.append(t)
                        p_r2.append(p)

        if amp_path.exists() and r2_path.exists():
            df_amp = pd.read_csv(amp_path)
            df_r2 = pd.read_csv(r2_path)
            if {"Target Amplitude", "Predicted Amplitude"}.issubset(df_amp.columns) and {
                "Target R2",
                "Predicted R2",
            }.issubset(df_r2.columns):
                for i in range(len(df_amp)):
                    ta = df_amp["Target Amplitude"].iloc[i]
                    pa = df_amp["Predicted Amplitude"].iloc[i]
                    tr = df_r2["Target R2"].iloc[i]
                    pr = df_r2["Predicted R2"].iloc[i]

                    if ta > 1 or pa < 0 or ta < 0:
                        continue
                    if abs(pa - ta) / max(abs(ta), 1e-8) > amplitude_rel_tol:
                        continue

                    t_amp.append(ta)
                    p_amp.append(pa)
                    t_r2.append(tr)
                    p_r2.append(pr)

    return (np.array(t_amp), np.array(p_amp), np.array(t_r2), np.array(p_r2))


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return 1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)


def smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom == 0, 1e-8, denom)
    return 100 * np.mean(np.abs(y_pred - y_true) / denom)


# =====================
# Plots
# =====================
def plot_correlation_and_2dhist(target, predicted, label, finish):
    r2 = r2_score(target, predicted)
    residuals = predicted - target
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals**2))
    abs_diff = np.abs(residuals)

    print(f"\n=== {label} Metrics ===")
    print(f"R²:          {r2:.4f}")
    print(f"MAE:         {mae:.4e}")
    print(f"RMSE:        {rmse:.4e}")
    print(f"SMAPE:       {smape(target, predicted):.2f}%")
    print(f"Bias:        {np.mean(residuals):.4e}")
    print(f"Std AbsErr:  {np.std(abs_diff):.4e}")
    print(f"Pearson r:   {pearsonr(target, predicted)[0]:.4f}")
    print(f"Spearman ρ:  {spearmanr(target, predicted)[0]:.4f}")
    print("\n--- Normality of Residuals ---")
    print("Shapiro-Wilk p-value:", shapiro(residuals).pvalue)
    print("D’Agostino’s K^2 p-value:", normaltest(residuals).pvalue)
    print("Anderson-Darling statistic:", anderson(residuals).statistic)

    # Correlation
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(target, predicted, color="#8A2BE2", alpha=0.6, label="Data Points")
    x_line = np.linspace(min(target.min(), predicted.min()), max(target.max(), predicted.max()), 100)
    ax.plot(x_line, x_line, "k", label="y = x")
    ax.fill_between(
        x_line, x_line - mae, x_line + mae, color="gray", alpha=0.3,
        label=f"±Mean Abs Error: {mae:.3g}",
    )
    ax.text(
        0.05, 0.88, f"Correlation\n$R^2$ = {r2:.4f}", transform=ax.transAxes,
        fontsize=12, fontfamily="Arial", verticalalignment="top",
    )
    ax.set_title(f"Global {label} Correlation\n$R^2$ = {r2:.4f}", fontfamily="Arial", fontsize=12)
    ax.set_xlabel(f"Target {label}", fontfamily="Arial", fontsize=12)
    ax.set_ylabel(f"Predicted {label}", fontfamily="Arial", fontsize=12)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(prop={"family": "Arial", "size": 12})
    fig.tight_layout()
    finish(fig, f"{label}_correlation")

    # |error| vs target, 2D histogram
    fig = plt.figure(figsize=(6, 5))
    plt.hist2d(abs_diff, target, bins=50, cmap="viridis")
    plt.colorbar(label="Counts")
    plt.xlabel("Absolute Difference (Predicted - Target)")
    plt.ylabel(f"Target {label}")
    plt.title(f"2D Histogram of Absolute Difference vs Target - {label}")
    fig.tight_layout()
    finish(fig, f"{label}_abs_error_2dhist")

    # Residual histogram
    fig = plt.figure(figsize=(6, 4))
    plt.hist(residuals, bins=50, color="salmon", alpha=0.7)
    plt.axvline(0, color="k", linestyle="--")
    plt.title(f"Residuals Histogram - {label}")
    plt.xlabel("Residual (Predicted - Target)")
    plt.ylabel("Frequency")
    fig.tight_layout()
    finish(fig, f"{label}_residual_hist")

    # QQ
    fig = plt.figure()
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title("QQ Plot of Residuals")
    fig.tight_layout()
    finish(fig, f"{label}_qq")

    # Homoscedasticity
    fig = plt.figure()
    plt.scatter(predicted, residuals, alpha=0.5)
    plt.axhline(0, color="black", linestyle="--")
    plt.title("Homoscedasticity Check")
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    fig.tight_layout()
    finish(fig, f"{label}_homoscedasticity")

    # Error CDF
    fig = plt.figure()
    plt.plot(np.sort(abs_diff), np.linspace(0, 1, len(abs_diff)))
    plt.xlabel("Absolute Error")
    plt.ylabel("Cumulative Probability")
    plt.title("CDF of Absolute Errors")
    plt.grid(True, linestyle="--")
    fig.tight_layout()
    finish(fig, f"{label}_error_cdf")

    # KDE (seaborn is an optional dependency: pip install -e ".[viz]")
    try:
        import seaborn as sns

        fig = plt.figure()
        sns.kdeplot(target, label="Target", linewidth=2)
        sns.kdeplot(predicted, label="Predicted", linewidth=2)
        plt.title("KDE of Target vs Predicted")
        plt.legend()
        fig.tight_layout()
        finish(fig, f"{label}_kde")
    except ImportError:
        print("[INFO] seaborn not installed – skipping KDE plot")

    # Bland-Altman
    means = (target + predicted) / 2
    mean_diff = np.mean(residuals)
    loa = 1.96 * np.std(residuals)
    fig = plt.figure(figsize=(6, 4))
    plt.scatter(means, residuals, alpha=0.6)
    plt.axhline(mean_diff, color="red", linestyle="--", label="Mean Diff")
    plt.axhline(mean_diff + loa, color="gray", linestyle="--", label="±1.96 SD")
    plt.axhline(mean_diff - loa, color="gray", linestyle="--")
    plt.title("Bland-Altman Plot")
    plt.xlabel("Mean of Target and Prediction")
    plt.ylabel("Difference (Predicted - Target)")
    plt.legend()
    fig.tight_layout()
    finish(fig, f"{label}_bland_altman")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="analyse this run folder (default: the shipped reference data in data_dir)")
    ap.add_argument("--save", action="store_true", help="write SVGs to <out_dir>/fit_statistics")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--r2", action="store_true", help="also analyse the R2 (relaxation) pairs")
    args = ap.parse_args()

    if args.no_show:
        matplotlib.use("Agg")

    cfg = load_cfg("synthetic", args.config)
    if args.run:
        run = resolve_run(cfg, args.run)
        spectra, out_parent = run / "spectra", run
    else:
        spectra, out_parent = Path(cfg["data_dir"]), Path(cfg["out_dir"])
    out_dir = None  # created (always new, timestamped) only when --save is used

    t_amp, p_amp, t_r2, p_r2 = collect_pairs(spectra, float(cfg["figure"]["amplitude_rel_tol"]))
    print(f"[INFO] {t_amp.size} amplitude pairs after filtering")

    if args.save:
        out_dir = new_dir(out_parent, "fit_statistics_")
        print(f"[SAVE] {out_dir}")
        pd.DataFrame({"Target Amplitude": t_amp, "Predicted Amplitude": p_amp}).to_csv(
            out_dir / "global_amp_filtered.csv", index=False
        )

    def finish(fig, name):
        if args.save:
            fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
        if not args.no_show:
            plt.show()
        plt.close(fig)

    plot_correlation_and_2dhist(t_amp, p_amp, "Amplitude", finish)
    if args.r2:
        plot_correlation_and_2dhist(t_r2, p_r2, "R2", finish)


if __name__ == "__main__":
    main()
