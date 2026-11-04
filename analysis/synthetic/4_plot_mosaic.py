#!/usr/bin/env python3
"""
Plot-only script:

- Loads inputs / targets / predictions from saved_data/<run>/arrays
- For each spectrum, plots a 5-panel mosaic:

    (a) Top: spectra + residual + ±σ band (freq domain)
    (b) Middle-left: normalized error histogram (time domain, real channel)
    (c) Middle-right: σ calibration (RMSD vs σ, soft/hard bins)
    (d) Bottom-left: global MSE distribution (lognormal fit)
    (e) Bottom-right: global amplitude correlation (Target vs Pred)

No new data is generated and no model is called. Figures are written to a NEW folder
figures_<timestamp> (inside the run, or in out_dir for the reference data); data is never touched.

Run:
    python 4_plot_mosaic.py                    # interactive, reference data
    python 4_plot_mosaic.py --save --no-show   # write the SVG only
    python 4_plot_mosaic.py --run <run folder> --save --no-show   # panels (d),(e) from your run
"""


from __future__ import annotations

import argparse
import os
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from scipy.stats import norm as _norm

import tensorflow as tf
import tensorflow_probability as tfp  # for binning

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import load_cfg, new_dir, resolve_run

# optional pandas for amplitude CSVs
try:
    import pandas as pd
except ImportError:
    pd = None

plt.rcParams["text.usetex"] = False
plt.rcParams["svg.fonttype"] = "none"

# Global font: Arial 8
plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.titlesize"] = 8
plt.rcParams["axes.labelsize"] = 8
plt.rcParams["xtick.labelsize"] = 8
plt.rcParams["ytick.labelsize"] = 8
plt.rcParams["legend.fontsize"] = 8
plt.rcParams["figure.titlesize"] = 8

# --- Pastel publication palette ---
COL_BLUE   = (0.42, 0.60, 0.85)   # dusky blue
COL_GREEN  = (0.40, 0.75, 0.40)   # dusky green
COL_PURPLE = (0.65, 0.50, 0.82)   # dusky purple
COL_GREY   = (0.25, 0.25, 0.25)   # dark grey
COL_BAND   = COL_PURPLE           # band matches Prediction color

RES_OFFSET = -5.0                 # vertical offset for residual + band (a.u.)
AMPLITUDE_REL_TOL =0.05

def colorize_legend(legend_obj):
    """Color each legend label to match its handle color."""
    for handle, txt in zip(legend_obj.legend_handles, legend_obj.get_texts()):
        col = None
        # lines
        if hasattr(handle, "get_color"):
            col = handle.get_color()
        # scatter / patch
        elif hasattr(handle, "get_facecolor"):
            fc = handle.get_facecolor()
            if fc is not None:
                fc = np.array(fc)
                if fc.ndim > 1:
                    col = tuple(fc[0])
                else:
                    col = tuple(fc)
        if isinstance(col, (list, tuple, np.ndarray)):
            txt.set_color(tuple(np.array(col).ravel()))


def get_all_saved_runs(base: str | Path = "saved_data") -> list[Path]:
    """
    Return all run directories inside `base`, sorted by name (timestamp-like).
    """
    base = Path(base)
    if not base.exists():
        raise FileNotFoundError(f"No directory '{base}' found.")

    candidates = [p for p in base.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run directories inside '{base}'.")
    # timestamp names sort nicely lexicographically
    return sorted(candidates, key=lambda p: p.name)


def find_latest_saved_run(base: str | Path = "saved_data") -> Path:
    base = Path(base)
    if not base.exists():
        raise FileNotFoundError(f"No directory '{base}' found.")

    candidates = [p for p in base.iterdir() if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run directories inside '{base}'.")
    candidates = sorted(candidates, key=lambda p: p.name)
    return candidates[-1]


# =====================
# CONFIG (values come from config.json, see apply_cfg)
# =====================
@dataclass
class Config:
    POINTS: int = 512 * 8
    INTERACTIVE: bool = True
    SAVE: bool = False

    BASE_SAVED: str = "saved_data"
    OUT_DIR: str = "outputs/figures"

    MAX_SPECTRA: int = 10

    BINNING_MODE: str = "soft"      # {"soft","hard"}
    HIST_RANGE: Tuple[float, float] = (-10.0, 10.0)
    HIST_BINS: int = 100
    BINS_RMSD: int = 10
    BINS_HIST: int = 10
    TAU: float = 0.1
    EPS: float = 1e-12


CFG = Config()

DATA_FOR_ANALYSIS = Path("data_for_analysis")  # where mse.txt & CSVs live


def apply_cfg(cfg: dict) -> None:
    global DATA_FOR_ANALYSIS, AMPLITUDE_REL_TOL
    fig = cfg["figure"]
    CFG.POINTS = int(cfg["points"])
    CFG.BASE_SAVED = str(cfg["saved_runs_dir"])
    CFG.OUT_DIR = str(cfg["out_dir"] / "figures")
    CFG.MAX_SPECTRA = int(fig["max_spectra"])
    CFG.BINNING_MODE = fig["binning_mode"]
    CFG.HIST_RANGE = tuple(fig["hist_range"])
    CFG.HIST_BINS = int(fig["hist_bins"])
    CFG.BINS_RMSD = int(fig["bins_rmsd"])
    CFG.BINS_HIST = int(fig["bins_hist"])
    CFG.TAU = float(fig["tau"])
    AMPLITUDE_REL_TOL = float(fig["amplitude_rel_tol"])
    DATA_FOR_ANALYSIS = Path(cfg["data_dir"])


# =====================
# Utilities
# =====================



def show_and_save(fig: plt.Figure, name: str, out_dir: Path) -> None:
    if CFG.SAVE:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}.svg", format="svg", bbox_inches="tight")
        print(f"Saved: {out_dir / name}.svg")
    if CFG.INTERACTIVE:
        plt.show(block=True)
    plt.close(fig)


def extract_mean_sigma(pred: np.ndarray):
    """Split model output [B,P,2,2] -> (mean[B,P,2], sigma[B,P,2])."""
    return pred[..., 0], pred[..., 1]


# =====================
# EXACT FFT helpers
# =====================
def make_ft_inp(inp, sw_ppm=16e-6):
    """
    FFT of a (points, 2) *time-domain* signal: inp[:,0]=real, inp[:,1]=imag.
    Exponential window + zero-padding to 2x length. fftshift at the end.
    Returns complex frequency vector (length = 2*points).
    """
    points = inp.shape[0]
    field = 14.1
    gamma_h = 267.52218744e6 / (2 * np.pi)
    sw_hz = field * gamma_h * sw_ppm
    acquisition_time = points / sw_hz
    times = np.linspace(0.0, acquisition_time, points)

    real = inp[:, 0]
    imag = inp[:, 1]
    total = tf.complex(real, imag).numpy()
    window = np.exp(-10 * times)
    windowed_signal = total * window
    zero_padded_signal = np.pad(windowed_signal, (0, points), "constant")
    # your DC/2 tweak
    windowed_signal[0] /= 2
    return np.fft.fftshift(np.fft.fft(windowed_signal))


def make_ft_pt(inp, sw_ppm=16e-6):
    """
    For arrays already in *frequency-domain-like* RI form (points,2):
    anti-shift/DC → IFFT (to time) → window → FFT (no shift returned).
    Returns complex frequency vector (length = points).
    """
    points = inp.shape[0]
    field = 14.1
    gamma_h = 267.52218744e6 / (2 * np.pi)
    sw_hz = field * gamma_h * sw_ppm
    acquisition_time = points / sw_hz
    times = np.linspace(0.0, acquisition_time, points)

    real = inp[:, 0]
    imag = inp[:, 1]
    total = tf.complex(real, imag).numpy()
    total_ifft = np.fft.ifft(total)  # back to time
    window = np.exp(-10 * times)
    windowed_signal = total_ifft * window
    _ = np.pad(windowed_signal, (0, points), "constant")
    return np.fft.fft(windowed_signal)  # no shift


def make_ft_err(inp, sw_ppm=16e-6):
    """
    For arrays already in *frequency-domain-like* RI form (points,2):
    anti-shift/DC → IFFT (to time) → window → FFT (no shift returned).
    Returns **original** complex vector here (matching your original choice).
    """
    points = inp.shape[0]
    field = 14.1
    gamma_h = 267.52218744e6 / (2 * np.pi)
    sw_hz = field * gamma_h * sw_ppm
    acquisition_time = points / sw_hz
    times = np.linspace(0.0, acquisition_time, points)

    real = inp[:, 0]
    imag = inp[:, 1]
    total = tf.complex(real, imag).numpy()
    total_ifft = np.fft.ifft(total)  # back to time
    window = np.exp(-10 * times)
    windowed_signal = total_ifft * window
    _ = np.pad(windowed_signal, (0, points), "constant")
    return total  # as in your script


# =====================
# Binning back-ends
# =====================
def _softbin_like_training_safe(target, pred_mean, pred_sigma, num_bins: int, tau: float, eps=CFG.EPS):
    """Soft-binning in residual space (training-style soft variant)."""
    dtype = pred_sigma.dtype
    eps = tf.cast(eps, dtype)

    t_r, t_i = tf.unstack(target, axis=-1)
    m_r, m_i = tf.unstack(pred_mean, axis=-1)
    s_r, s_i = tf.unstack(pred_sigma, axis=-1)

    t_cat = tf.concat([t_r, t_i], axis=1)
    m_cat = tf.concat([m_r, m_i], axis=1)
    s_cat = tf.concat([s_r, s_i], axis=1)

    diff = tf.reshape(t_cat - m_cat, (-1, 1))
    sigma = tf.reshape(tf.maximum(s_cat, eps), (-1, 1))
    z = diff / sigma
    z = tf.where(tf.math.is_finite(z), z, tf.zeros_like(z))

    residuals = tf.abs(diff)
    residuals = tf.where(tf.math.is_finite(residuals), residuals, tf.zeros_like(residuals))

    rmax = tf.reduce_max(residuals)
    rmax = tf.where(tf.math.is_finite(rmax) & (rmax > 0), rmax, tf.cast(1.0, dtype))

    centers = (tf.linspace(tf.cast(0.0, dtype), tf.cast(1.0, dtype), num_bins)[tf.newaxis, :] * rmax)
    T = tf.cast(tau, dtype) * tf.maximum(rmax * rmax, eps)

    g = -tf.square(residuals - centers) / T
    W = tf.nn.softmax(g, axis=1)

    counts = tf.reduce_sum(W, axis=0, keepdims=True) + eps
    return z, residuals, W, counts, centers


def _hardbin_like_training(target, pred_mean, pred_sigma, num_bins: int):
    """
    Hard quantile bins over σ.
    Returns:
      z        : (N,1)
      residual : (N,1)
      sigm     : (N,1)
      in_bin   : (N,B) one-hot
      counts   : (1,B)
    """
    eps = tf.constant(1e-12, pred_sigma.dtype)

    t_r, t_i = tf.unstack(target, axis=-1)
    m_r, m_i = tf.unstack(pred_mean, axis=-1)
    s_r, s_i = tf.unstack(pred_sigma, axis=-1)

    t = tf.concat([t_r, t_i], axis=1)
    m = tf.concat([m_r, m_i], axis=1)
    s = tf.concat([s_r, s_i], axis=1)

    diff = tf.reshape(t - m, (-1, 1))
    sigm = tf.reshape(tf.maximum(s, eps), (-1, 1))
    z = diff / sigm
    z = tf.where(tf.math.is_finite(z), z, tf.zeros_like(z))
    residual = tf.abs(diff)

    # hard quantile edges over σ
    edges = tfp.stats.quantiles(sigm, num_bins + 1, axis=0, interpolation="linear")
    lo, hi = edges[:-1], edges[1:]

    in_bin = (sigm >= tf.transpose(lo)) & (sigm < tf.transpose(hi))
    last = in_bin[:, -1] | (sigm[:, 0] >= hi[-1, 0])
    in_bin = tf.concat([in_bin[:, :-1], last[:, None]], axis=1)
    in_bin = tf.cast(in_bin, sigm.dtype)

    counts = tf.reduce_sum(in_bin, axis=0, keepdims=True) + eps
    return z, residual, sigm, in_bin, counts


# =====================
# Plots (binning-dispatch)
# =====================
def plot_sigma_calibration(
    target,
    pred_mean,
    pred_sigma,
    ax,
    *,
    mode: str,
    bins_rmsd: int
):
    """
    Per-bin calibration plot matching the loss logic.

    Soft mode:
        x = ∑ σ,   y = ∑ |residual|
    Hard mode:
        same, but σ-quantile bins.
    """
    mode = mode.lower()

    t_tf = tf.convert_to_tensor(target)
    m_tf = tf.convert_to_tensor(pred_mean)
    s_tf = tf.convert_to_tensor(pred_sigma)

    dtype = s_tf.dtype
    eps   = tf.cast(1e-12, dtype)

    if mode == "hard":
        _, residual, sigm, in_bin, counts = _hardbin_like_training(
            t_tf, m_tf, s_tf, num_bins=bins_rmsd
        )

        res_tiles = tf.tile(residual, [1, tf.shape(in_bin)[1]])            # (N,B)
        sum_res   = tf.reduce_sum(res_tiles * in_bin, axis=0, keepdims=True)

        sig_tiles = tf.tile(tf.maximum(sigm, eps), [1, tf.shape(in_bin)[1]])
        sum_sig   = tf.reduce_sum(sig_tiles * in_bin, axis=0, keepdims=True)

        x = sum_sig.numpy().ravel()
        y = sum_res.numpy().ravel()

    elif mode == "soft":
        _, residuals, W, counts, _ = _softbin_like_training_safe(
            t_tf, m_tf, s_tf, num_bins=bins_rmsd, tau=CFG.TAU, eps=CFG.EPS
        )

        sum_res = tf.reduce_sum(W * residuals, axis=0, keepdims=True)

        s_r, s_i = tf.unstack(s_tf, axis=-1)
        s_cat    = tf.concat([s_r, s_i], axis=1)
        sig_vec  = tf.reshape(tf.maximum(s_cat, eps), (-1, 1))

        sum_sig = tf.reduce_sum(W * sig_vec, axis=0, keepdims=True)

        x = sum_sig.numpy().ravel()
        y = sum_res.numpy().ravel()
        x = x / (512 * 8)
        y = y / (512 * 8)
    else:
        raise ValueError("mode must be 'soft' or 'hard'")

    xy_min = float(np.nanmin([x.min(), y.min()]))
    xy_max = float(np.nanmax([x.max(), y.max()]))
    line = ax.plot([xy_min, xy_max], [xy_min, xy_max], linestyle="-", label="x = y")[0]
    sc = ax.scatter(x, y, alpha=0.9, s=10, label="Bins")

    ax.set_xlabel("Per-bin ∑σ", fontfamily="Arial", fontsize=8)
    ax.set_ylabel("Per-bin ∑|residual|", fontfamily="Arial", fontsize=8)
    leg = ax.legend(frameon=False, fontsize=8, prop={"family": "Arial"})
    colorize_legend(leg)

# ========= (d) MSE distribution helpers =========
def collect_mse_values(data_folder: Path):
    """
    Walk through data_for_analysis/** and collect ALL mse.txt values.
    """
    vals = []
    for root, _, files in os.walk(str(data_folder)):
        if "mse.txt" in files:
            p = Path(root) / "mse.txt"
            try:
                v = float(p.read_text().strip())
                vals.append(v)
            except Exception as e:
                print(f"[WARNING] Could not read {p}: {e}")
    return vals


def plot_mse_distribution_on_axis(ax, mse_values, bins=100):
    if not mse_values:
        ax.text(0.5, 0.5, "No MSE values found", ha="center", va="center", fontsize=8)
        return
    from scipy import stats
    print(np.median(mse_values), "mean is")
    data = np.asarray(mse_values, dtype=float)
    ax.hist(
        data,
        bins=bins,
        density=True,
        alpha=0.7,
        edgecolor="white",
        linewidth=0.4,
        label="MSE vals",
    )
    # lognormal fit (just to visualize shape)
    try:
        shape, loc, scale = stats.lognorm.fit(data)
        x = np.linspace(data.min(), data.max(), 1000)
        pdf = stats.lognorm.pdf(x, shape, loc=loc, scale=scale)
        ax.plot(x, pdf, linewidth=1.0, label="Lognormal fit")
    except Exception as e:
        print(f"[WARNING] Lognormal fit failed: {e}")

    ax.set_xlabel("MSE", fontfamily="Arial", fontsize=8)
    ax.set_ylabel("Density", fontfamily="Arial", fontsize=8)
    leg = ax.legend(frameon=False, fontsize=8, prop={"family": "Arial"})
    colorize_legend(leg)


# ========= (e) Global amplitude correlation helpers =========
def collect_global_amplitudes(base_folder: Path):
    t_amp_all, p_amp_all = [], []
    if pd is None:
        print("[INFO] pandas not available – skipping amplitude CSV parsing.")
        return np.array([]), np.array([])

    for sub in sorted(os.listdir(base_folder)):
        folder = base_folder / sub
        if not folder.is_dir():
            continue

        amp_csv = folder / "global_amp_corr.csv"
        if amp_csv.exists():
            try:
                df = pd.read_csv(amp_csv)
                if {"Target Amplitude", "Predicted Amplitude"}.issubset(df.columns):
                    for t, p in zip(df["Target Amplitude"], df["Predicted Amplitude"]):

                        if t > 1 or p < 0 or t < 0:
                            continue

                        denom = max(abs(t), 1e-8)  # avoid division by zero
                        rel_diff = abs(p - t) / denom

                        if rel_diff > AMPLITUDE_REL_TOL:
                            continue
                        t_amp_all.append(t)
                        p_amp_all.append(p)
            except Exception as e:
                print(f"[WARNING] Could not parse {amp_csv}: {e}")
    return np.array(t_amp_all, float), np.array(p_amp_all, float)


def plot_global_intensity_correlation_on_axis(ax, target, predicted, label="Amplitude"):
    if target.size == 0 or predicted.size == 0:
        ax.text(0.5, 0.5, "No amplitude data", ha="center", va="center", fontsize=8)
        return

    corr = np.corrcoef(target, predicted)[0, 1]
    r2 = corr**2
    mae = np.mean(np.abs(predicted - target))

    sc = ax.scatter(target, predicted, alpha=0.6, label="Data", s=1.0)
    xy_min = float(min(target.min(), predicted.min()))
    xy_max = float(max(target.max(), predicted.max()))
    x_line = np.linspace(xy_min, xy_max, 200)
    line = ax.plot(x_line, x_line, label="y = x")[0]
    band = ax.fill_between(
        x_line, x_line - mae, x_line + mae, alpha=0.25,  label=f"")
    ax.set_xlabel(f"Target {label}", fontfamily="Arial", fontsize=8)
    ax.set_ylabel(f"Predicted {label}", fontfamily="Arial", fontsize=8)
    leg = ax.legend(frameon=False, fontsize=6, prop={"family": "Arial"})
    colorize_legend(leg)

    ax.text(
        0.02,
        0.98,
        f"$R^2$ = {r2:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        fontfamily="Arial",
    )

# =====================
# MOSAIC (5-panel) — ONE COLUMN
# =====================
def plot_5panel_mosaic_one(
    current_input_hf,
    current_input_vib,
    current_target,
    current_prediction,
    predictions_batch,
    targets_batch,
    mse_values_global,
    amp_target_global,
    amp_pred_global,
    hist_range=(-50, 50),
    bins=150,
):
    """
    5-panel mosaic (one column):

      (a) top   : spectra + residual (offset) + ±σ band (offset)
      (b)       : normalized error histogram (time, real)
      (c)       : σ calibration (batch-level)
      (d)       : global MSE distribution
      (e)       : global amplitude correlation
    """
    fig, ax = plt.subplot_mosaic(
    [
        ["(a)", "(a)"],
        ["(b)", "(c)"],
        ["(d)", "(e)"],
    ],
    figsize=(3.5,7.5),
    gridspec_kw={
        "height_ratios": [2.6, 1, 1],   # makes (a) larger
        "hspace": 0.5                  # reduces vertical spacing
    }
    )

    # Panel labels
    for label, ax_i in ax.items():
        trans = mtransforms.ScaledTranslation(-20 / 72, 7 / 72, fig.dpi_scale_trans)
        ax_i.text(
            0.0,
            1.0,
            label,
            transform=ax_i.transAxes + trans,
            fontsize=7,
            va="bottom",
            fontfamily="Arial",
        )

    # === (a) Spectra + residual & ±σ band with vertical offset ===
    inp_ft_hf  = make_ft_inp(current_input_hf)                 # len = 2*points
    inp_ft_vib = make_ft_inp(current_input_vib)                # len = 2*points
    targ_ft    = make_ft_pt(current_target)                    # len = points
    pred_ft    = make_ft_pt(current_prediction[:, :, 0])       # len = points

    hf   = np.real(inp_ft_hf)
    vib  = np.real(inp_ft_vib)
    targ = np.real(targ_ft)
    pred = np.real(pred_ft)

    residual_fd = targ - pred
    pred_std_fd = np.real(make_ft_err(current_prediction[:, :, 1]))

    x_freq = np.arange(len(targ))

    # ---- offsets (top → bottom)
    OFF_HF   = 20.0
    OFF_VIB  = 10.0
    OFF_PT   = 0.0
    OFF_RES  = -10.0

    # HF
    ax["(a)"].plot(
        x_freq, hf + OFF_HF,
        label="High Field",
        color="red", lw=1.0
    )

    # NF / vibrated
    ax["(a)"].plot(
        x_freq, vib + OFF_VIB,
        label="Vibrated",
        color=COL_GREEN, lw=2.2
    )

    # target
    ax["(a)"].plot(
        x_freq, targ + OFF_PT,
        label="Target",
        color="blue", lw=1.3
    )

    # prediction (thinner)
    ax["(a)"].plot(
        x_freq, pred + OFF_PT,
        label="Prediction",
        color=COL_PURPLE, lw=2.4, alpha=0.7
    )

    # uncertainty band
    band_top = OFF_RES + pred_std_fd
    band_bot = OFF_RES - pred_std_fd

    ax["(a)"].fill_between(
        x_freq, band_bot, band_top,
        color=COL_BAND, alpha=0.22,
        label="±σ"
    )

    # residual
    ax["(a)"].plot(
        x_freq, OFF_RES + residual_fd,
        color=COL_PURPLE, lw=1.2,
        label="Residual"
    )

    ax["(a)"].set_ylabel("Amplitude (a.u.)", fontsize=8, fontfamily="Arial")
    ax["(a)"].set_xlabel("Frequency (Hz)", fontsize=8, fontfamily="Arial")

    # ax["(a)"].plot(
    #     np.real(pred_ft), label="Prediction",
    #     color=COL_PURPLE, lw=5.2, alpha=0.55
    # )
    # ax["(a)"].plot(
    #     np.real(inp_ft_hf), label="High Field",
    #     color="red", lw=1.0, alpha=1.0
    # )
    # ax["(a)"].plot(
    #     np.real(inp_ft_vib), label="Vibrated",
    #     color=COL_GREEN, lw=2.2, alpha=1.0
    # )
    # ax["(a)"].plot(
    #     np.real(targ_ft), label="Target",
    #     color="blue", lw=1.3, alpha=1.0
    # )

    # residual_fd = np.real(targ_ft) - np.real(pred_ft)
    # pred_std_fd = np.real(make_ft_err(current_prediction[:, :, 1]))

    # x_freq = np.arange(residual_fd.shape[0])
    # band_top = RES_OFFSET + pred_std_fd
    # band_bot = RES_OFFSET - pred_std_fd

    # ax["(a)"].fill_between(
    #     x_freq, band_bot, band_top,
    #     color=COL_BAND, alpha=0.22, label="±σ (offset)"
    # )
    # ax["(a)"].plot(
    #     x_freq,
    #     RES_OFFSET + residual_fd,
    #     color=COL_PURPLE, lw=1.2, alpha=0.95,
    #     label="Residual (offset)"
    # )

    # ax["(a)"].set_ylabel("Amplitude (a.u.)", fontsize=8, fontfamily="Arial")
    # ax["(a)"].set_xlabel("Frequency (Hz)", fontsize=8, fontfamily="Arial")
    legA = ax["(a)"].legend(
        frameon=False, fontsize=8, prop={"family": "Arial"},
        ncol=3, loc="upper right"
    )
    colorize_legend(legA)
    ax["(a)"].text(
        0.01, 0.02,
        f"Residual & band offset: {RES_OFFSET:+.2f} a.u.",
        transform=ax["(a)"].transAxes,
        ha="left", va="bottom",
        fontsize=6, color=COL_PURPLE
    )

    # === (b) Normalized Error Histogram (time domain, real channel) ===
    pred_mean = current_prediction[:, 0, 0]
    pred_std  = np.maximum(current_prediction[:, 0, 1], 1e-12)
    norm_err  = (current_target[:, 0] - pred_mean) / pred_std
    norm_err  = norm_err[np.isfinite(norm_err)]

    x_hist = np.linspace(hist_range[0], hist_range[1], 1000)
    ax["(b)"].hist(
        norm_err, bins=bins, range=hist_range,
        density=True, alpha=0.65, color="#00C6A7",
        label="Errors"
    )
    ax["(b)"].plot(
        x_hist, _norm.pdf(x_hist, 0, 1),
        color=COL_PURPLE, lw=2, label="Ideal N(0,1)"
    )
    legB = ax["(b)"].legend(frameon=False, loc="upper right", fontsize=8, prop={"family": "Arial"})
    colorize_legend(legB)
    ax["(b)"].set_xlabel("Normalized error", fontsize=8, fontfamily="Arial")
    ax["(b)"].set_ylabel("Density", fontsize=8, fontfamily="Arial")

    # === (c) RMSD vs σ (batch-level) ===
    pred_mean_batch, pred_sigma_batch = extract_mean_sigma(predictions_batch)
    plot_sigma_calibration(
        targets_batch, pred_mean_batch, pred_sigma_batch,
        ax=ax["(c)"], mode=CFG.BINNING_MODE, bins_rmsd=CFG.BINS_RMSD
    )
    ax["(c)"].set_xlabel("Prediction Uncertainty", fontsize=8, fontfamily="Arial")
    ax["(c)"].set_ylabel("RMSD", fontsize=8, fontfamily="Arial")
    ax["(c)"].tick_params(axis="both", labelsize=8)
    legC = ax["(c)"].legend(frameon=False, fontsize=8, prop={"family": "Arial"})
    colorize_legend(legC)

    # === (d) Global MSE distribution ===
    plot_mse_distribution_on_axis(ax["(d)"], mse_values_global, bins=CFG.HIST_BINS)

    # === (e) Global amplitude correlation ===
    plot_global_intensity_correlation_on_axis(
        ax["(e)"], amp_target_global, amp_pred_global, label="Amplitude"
    )

    # ticks for all
    for ax_i in ax.values():
        ax_i.tick_params(axis="both", labelsize=8)

    return fig


# =====================
# MAIN (plot from saved_data)
# =====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="analyse this run folder (default: the shipped reference data in data_dir)")
    ap.add_argument("--eval-run", default=None, help="only this saved evaluation run (folder name in saved_runs_dir)")
    ap.add_argument("--save", action="store_true", help="write SVGs to <out_dir>/figures")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg("synthetic", args.config)
    if args.run:
        run_folder = resolve_run(cfg, args.run)
        cfg["data_dir"], out_parent = run_folder / "spectra", run_folder
    else:
        out_parent = Path(cfg["out_dir"])
    apply_cfg(cfg)
    CFG.SAVE = args.save
    if args.save:
        CFG.OUT_DIR = str(new_dir(out_parent, "figures_"))   # always a new folder
        print(f"[SAVE] {CFG.OUT_DIR}")
    CFG.INTERACTIVE = not args.no_show
    if not CFG.INTERACTIVE:
        matplotlib.use("Agg")

    # --- global extras for (d) & (e) ---
    mse_values_global = collect_mse_values(DATA_FOR_ANALYSIS)
    print(f"[INFO] Collected {len(mse_values_global)} MSE values from {DATA_FOR_ANALYSIS}.")

    amp_tgt_glob, amp_pred_glob = collect_global_amplitudes(DATA_FOR_ANALYSIS)
    print(f"[INFO] Global amplitude pairs: {amp_tgt_glob.size}")

    run_dirs = get_all_saved_runs(CFG.BASE_SAVED)
    if args.eval_run:
        run_dirs = [r for r in run_dirs if r.name == args.eval_run]

    print("Found the following runs in saved_data:")
    for rd in run_dirs:
        print("  -", rd.name)

    for run in run_dirs:
        arrays_dir = run / "arrays"
        plots_dir = Path(CFG.OUT_DIR) / run.name

        print(f"\n=== Working on run: {run.name} ===")
        print(f"Loading arrays from: {arrays_dir}")

        try:
            inputs = np.load(arrays_dir / "inputs.npy")       # (B,P,2,2)
            targets = np.load(arrays_dir / "targets.npy")     # (B,P,2)
            preds = np.load(arrays_dir / "predictions.npy")   # (B,P,2,2)
        except FileNotFoundError as e:
            print(f"  Skipping run '{run.name}' – missing arrays: {e}")
            continue

        B = inputs.shape[0]
        n_plot = min(B, CFG.MAX_SPECTRA)
        print(f"  Batch size in file: {B}  |  plotting first {n_plot} spectra")

        for i in range(n_plot):
            print(f"    -> Plotting spectrum {i+1}/{n_plot} from run {run.name}")
            fig_combo = plot_5panel_mosaic_one(
                inputs[i, :, :, 0],   # HF  (points,2)
                inputs[i, :, :, 1],   # Vib (points,2)
                targets[i, :, :],
                preds[i, :, :, :],
                preds,
                targets,
                mse_values_global,
                amp_tgt_glob,
                amp_pred_glob,
                hist_range=CFG.HIST_RANGE,
                bins=CFG.HIST_BINS,
            )
            show_and_save(fig_combo, f"{run.name}_mosaic_5panel_{i:02d}", plots_dir)


if __name__ == "__main__":
    main()
