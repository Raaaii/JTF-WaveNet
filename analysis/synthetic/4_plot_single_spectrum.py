"""
Single synthetic spectrum: HF + vibrated input, target, prediction, residual and
the +-sigma band. Reads <single_spectrum_dir> (targets / predictions_errors / inputs)
and never writes into it; --save creates a new single_spectrum_<timestamp> folder in out_dir.

    python 4_plot_single_spectrum.py [--folder PATH] [--save] [--no-show]
"""
import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import load_cfg, new_dir

# =========================
# CONFIG
# =========================
_ap = argparse.ArgumentParser()
_ap.add_argument("--config", default=None)
_ap.add_argument("--folder", default=None, help="folder with inputs/targets/predictions_errors.npy")
_ap.add_argument("--save", action="store_true")
_ap.add_argument("--no-show", action="store_true")
_args = _ap.parse_args()

_cfg = load_cfg("synthetic", _args.config)
FOLDER = _args.folder or str(_cfg["single_spectrum_dir"])
SW_PPM_INP = float(_cfg["figure"]["ft_sw_ppm"])
SAVE_FIG = _args.save
SHOW_FIG = not _args.no_show
if not SHOW_FIG:
    matplotlib.use("Agg")
USE_REAL_PART = True
RES_OFFSET = -5.0  # baseline for CI & residual

# =========================
# HELPERS (as provided)
# =========================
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
    # keep parity with your draft; zero_padded not used further
    _ = np.pad(windowed_signal, (0, points), "constant")
    return np.fft.fft(windowed_signal)  # no shift


def make_ft_err(inp, sw_ppm=16e-6):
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
    # keep parity with your draft; zero_padded not used further
    _ = np.pad(windowed_signal, (0, points), "constant")
    return total #np.fft.fft(windowed_signal)  # no shift


def get_freq_axis(points, sw_ppm=16e-6, n_fft=None, shifted=True):
    if n_fft is None:
        n_fft = points
    field = 14.1
    gamma_h = 267.52218744e6 / (2 * np.pi)
    sw_hz = field * gamma_h * sw_ppm
    acquisition_time = points / sw_hz
    dt = acquisition_time / points
    fx = np.fft.fftfreq(n_fft, d=dt)
    return np.fft.fftshift(fx) if shifted else fx

def yplot(z):  # how to display complex traces
    return np.real(z) if USE_REAL_PART else np.real(z)

# =========================
# LOAD DATA
# =========================
targets = np.load(os.path.join(FOLDER, "targets.npy"))                 # (points, 2)
pred_combo = np.load(os.path.join(FOLDER, "predictions_errors.npy"))   # (points, 2, 2)
inputs = np.load(os.path.join(FOLDER, "inputs.npy"))                   # (1, points, 2, 2)

assert targets.shape[1] == 2 and pred_combo.shape[1:] == (2, 2) and inputs.shape[2:] == (2, 2)
points = targets.shape[0]

# split inputs (TD)
inp = inputs[0]           # (points, 2, 2)
hf_td  = inp[..., 0]      # (points, 2)
vib_td = inp[..., 1]      # (points, 2)

# predictions (TD)
pred_mean_td = pred_combo[:, :, 0]  # (points, 2)
pred_std_td  = pred_combo[:, :, 1]  # (points, 2)
targ_td = targets                   # (points, 2)

# =========================
# TRANSFORMS

hf_fd   = make_ft_inp(hf_td,   sw_ppm=SW_PPM_INP)
vib_fd  = make_ft_inp(vib_td,  sw_ppm=SW_PPM_INP)
targ_fd = make_ft_pt(targ_td, sw_ppm=SW_PPM_INP)   # for plotting spectra
pred_pt = make_ft_pt(pred_mean_td, sw_ppm=SW_PPM_INP)   # (points,)
x_fd    = get_freq_axis(points, SW_PPM_INP, n_fft=points, shifted=True)

residual_pt = yplot(targ_fd) - yplot(pred_pt)           # (points,)

std_pt  = make_ft_err(pred_std_td, sw_ppm=SW_PPM_INP)
ci_half =  np.abs(yplot(std_pt))               

plt.figure(figsize=(11, 6))
plt.plot(x_fd,        yplot(hf_fd),   label="Input HF",  alpha=0.7, lw=1.0)
plt.plot(x_fd,        yplot(vib_fd),  label="Input VIB", alpha=0.7, lw=1.0)
plt.plot(x_fd,        yplot(targ_fd), label="Target",    alpha=0.9, lw=1.5)
plt.plot(x_fd, yplot(pred_pt), label="Prediction (mean)", lw=1.8)

band_top   = RES_OFFSET + ci_half
band_bot   = RES_OFFSET - ci_half
resid_line = RES_OFFSET + residual_pt
plt.fill_between(x_fd, band_bot, band_top, alpha=0.25, label="±5σ @ y=-5")
plt.plot(x_fd, resid_line, lw=1.2, label="Residual @ y=-5")
plt.axhline(RES_OFFSET, color='k', ls=':', lw=1.0)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude (a.u.)")
plt.title(f"Spectra + Residual & ±5σ (offset at y = {RES_OFFSET}) — {os.path.basename(FOLDER)}")
plt.legend(ncol=2, frameon=False)
plt.tight_layout()
if SAVE_FIG:
    out = new_dir(Path(_cfg["out_dir"]), "single_spectrum_")   # always a new folder
    plt.savefig(out / f"single_spectrum_{os.path.basename(FOLDER)}.svg")
if SHOW_FIG:
    plt.show()


print("✅ Done.")
