#!/usr/bin/env python3
"""
Fit the known peak model to the network prediction and to the target, per spectrum of a run.

For every folder <run>/spectra/<n>.0/:
  reads   fitting_parameters.csv, targets.npy, predictions.npy
  1) groups peaks closer than fit.group_window_hz and fits each group (amplitude + R2 free)
  2) runs a global fit over all groups, starting from the group results
  writes  all_amp_corr.csv, all_r2_corr.csv, global_pred.csv, global_targ.csv,
          global_amp_corr.csv, global_r2_corr.csv   (same folder)

Already-fitted spectra are never overwritten, and the shipped reference data is refused.

    python 3_fit.py [--run <run folder>]     # default: newest run
"""
from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from lmfit import Minimizer, Parameters, report_fit
from scipy.cluster.hierarchy import fclusterdata

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import load_cfg, numeric_subfolders, resolve_run

# =============================================================================
# IO
# =============================================================================
def load_csv_data(file_path: Path):
    df = pd.read_csv(file_path)
    Js = np.array(df["Js"].apply(lambda x: np.array(ast.literal_eval(x))).tolist())
    return (
        df["frequency"].values, df["r2"].values, df["amplitude"].values,
        df["phase_0"].values, df["phase_1"].values, df["r2_inhom"].values,
        Js, float(df["k"].iloc[0]),
    )


def load_spectra_data(targets_path: Path, predictions_path: Path):
    """Saved spectra are frequency-domain RI; the fit works on the time-domain FID."""
    targ = np.load(targets_path)
    pred = np.load(predictions_path)
    targ_fd = targ[:, 0] + 1j * targ[:, 1]
    pred_fd = pred[:, 0] + 1j * pred[:, 1]
    return np.fft.ifft(np.fft.ifftshift(targ_fd)), np.fft.ifft(np.fft.ifftshift(pred_fd))


def save_fit_parameters_to_csv(filename, amplitudes, amplitude_errors, r2s, r2_errors,
                               phases_0, phases_1, model_type):
    header = [
        "Peak Index",
        f"{model_type} Amplitude", f"{model_type} Amplitude Error",
        f"{model_type} R2", f"{model_type} R2 Error",
        f"{model_type} Phi_0", f"{model_type} Phi_1",
    ]
    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for key in amplitudes:
            writer.writerow([
                key, amplitudes[key], amplitude_errors.get(key, "N/A"),
                r2s.get(key, "N/A"), r2_errors.get(key, "N/A"),
                phases_0.get(key, "N/A"), phases_1.get(key, "N/A"),
            ])


def save_correlation_data_to_csv(filename, target_values, predicted_values, label):
    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([f"Target {label}", f"Predicted {label}"])
        for key in target_values:
            writer.writerow([target_values[key], predicted_values.get(key, "N/A")])


# =============================================================================
# Grouping + parameter extraction
# =============================================================================
def group_frequencies(frequency, r2, peak_amplitude, phase_0, phase_1, window=100):
    valid = [
        (i, f, r, a, p0, p1)
        for i, (f, r, a, p0, p1) in enumerate(zip(frequency, r2, peak_amplitude, phase_0, phase_1))
        if a != 0
    ]
    if not valid:
        return [], []

    freqs = np.array([e[1] for e in valid]).reshape(-1, 1)
    labels = fclusterdata(freqs, t=window, criterion="distance")

    grouped_data, grouped_indices = [], []
    for label in np.unique(labels):
        group = sorted((e for e, l in zip(valid, labels) if l == label), key=lambda x: x[1])
        grouped_data.append([x[1:] for x in group])
        grouped_indices.append(np.array([x[0] for x in group]))
    return grouped_data, grouped_indices


def extract_fit_parameters(result):
    """Intensities / R2 (homogeneous only) and phases from an lmfit result."""
    intensities, intensity_errors, r2s, r2_errors, phases_0, phases_1 = {}, {}, {}, {}, {}, {}
    for name, param in result.params.items():
        if "intensity" in name:
            intensities[name] = param.value
            intensity_errors[name] = param.stderr * 0.1 if param.stderr else 0
        elif "r2" in name and "inhom" not in name:
            r2s[name] = abs(param.value)
            r2_errors[name] = param.stderr * 0.1 if param.stderr else 0
        elif "phi_0" in name:
            phases_0[name] = param.value
        elif "phi_1" in name:
            phases_1[name] = param.value
    return intensities, intensity_errors, r2s, r2_errors, phases_0, phases_1


# =============================================================================
# Signal model + fits
# =============================================================================
def signal_model_numpy(times, frequency, phase, r2, r2_inhom, scalar_couplings, amplitudes, k=0.0):
    frequency = tf.constant(frequency, dtype=tf.complex64)
    phase = tf.constant(phase, dtype=tf.complex64)
    r2 = tf.constant(r2, dtype=tf.complex64)
    r2_inhom = tf.constant(r2_inhom, dtype=tf.complex64)
    scalar_couplings = tf.constant(-scalar_couplings, dtype=tf.complex64)
    times = tf.constant(times, dtype=tf.complex64)
    amplitudes = tf.constant(amplitudes, dtype=tf.complex64)

    times_exp = times[tf.newaxis, ...]
    frequency = frequency[..., tf.newaxis]
    phase = phase[..., tf.newaxis]
    r2 = r2[..., tf.newaxis]
    amplitudes = amplitudes[..., tf.newaxis]
    r2_inhom = tf.reduce_mean(r2_inhom)[..., tf.newaxis]

    if scalar_couplings.shape.ndims == 1:
        scalar_couplings = tf.expand_dims(scalar_couplings, axis=-1)
    scalar_couplings = scalar_couplings[..., tf.newaxis]

    base_expo = tf.exp(1j * (2.0 * np.pi * frequency * times_exp + phase) - r2 * times_exp)
    coupling_factors = (
        tf.cos(np.pi * scalar_couplings * times_exp)
        + 1j * k * tf.sin(np.pi * scalar_couplings * times_exp)
    )
    signal_sum = tf.reduce_sum(amplitudes * base_expo * tf.reduce_prod(coupling_factors, axis=1), axis=0)
    return (signal_sum * tf.exp(-r2_inhom * times_exp)).numpy()


def residual(params, times, data, total_peaks, Js):
    frequency = np.array([params[f"p{i}_loc"].value for i in range(total_peaks)])
    phase = np.array([params[f"p{i}_phi_0"].value for i in range(total_peaks)])
    r2 = np.array([params[f"p{i}_r2"].value for i in range(total_peaks)])
    r2_inhom = np.array([params[f"p{i}_r2_inhom"].value for i in range(total_peaks)])
    amplitudes = np.array([params[f"p{i}_intensity"].value for i in range(total_peaks)])
    k = params["k"].value
    model = signal_model_numpy(times, frequency, phase, r2, r2_inhom, Js[:total_peaks], amplitudes, k)
    return np.real(model) - np.real(data)


def _add_peak_params(params, i, loc, amp, r2, r2_inhom, phi_0, phi_1):
    params.add(f"p{i}_loc", value=loc, vary=False)
    params.add(f"p{i}_intensity", value=amp)
    params.add(f"p{i}_r2", value=r2, min=0.0)
    params.add(f"p{i}_r2_inhom", value=r2_inhom, vary=False)
    params.add(f"p{i}_phi_0", value=phi_0, vary=False)
    params.add(f"p{i}_phi_1", value=phi_1, vary=False)


def create_and_fit_model(times, data, frequencies, r2_values, amplitudes, phases_0, phases_1,
                         Js, r2_inhom_vals, Tval, kval):
    params = Parameters()
    for i, freq in enumerate(frequencies):
        _add_peak_params(params, i, freq, amplitudes[i], r2_values[i], r2_inhom_vals[i],
                         phases_0[i], phases_1[i])
    params.add("k", value=kval, vary=False)
    params.add("T", value=Tval, vary=False)
    minner = Minimizer(residual, params, fcn_args=(times, data, len(frequencies), Js))
    return minner.minimize()


def global_fitting(times, spectrum, fit_results, Js, Tval, kval, verbose=False):
    """Refit every peak of every group simultaneously, starting from the group results."""
    locs, amps, r2s, r2inhoms, ph0, ph1 = [], [], [], [], [], []
    for result in fit_results:
        n = len([p for p in result.params if "intensity" in p])
        for i in range(n):
            locs.append(result.params[f"p{i}_loc"].value)
            amps.append(result.params[f"p{i}_intensity"].value)
            r2s.append(result.params[f"p{i}_r2"].value)
            r2inhoms.append(result.params.get(f"p{i}_r2_inhom", 0.0).value)
            ph0.append(result.params[f"p{i}_phi_0"].value)
            ph1.append(result.params[f"p{i}_phi_1"].value)

    num_peaks = len(locs)
    params = Parameters()
    for i in range(num_peaks):
        _add_peak_params(params, i, locs[i], amps[i], r2s[i], r2inhoms[i], ph0[i], ph1[i])
    params.add("k", value=kval, vary=False)
    params.add("T", value=Tval, vary=False)

    minner = Minimizer(residual, params, fcn_args=(times, spectrum.real, num_peaks, Js[:num_peaks]))
    result = minner.minimize()
    if verbose:
        report_fit(result)
    return result


# =============================================================================
# One spectrum
# =============================================================================
def fit_folder(folder: Path, times: np.ndarray, window_hz: float, verbose: bool = False) -> dict:
    """Run group + global fits for one spectrum. Returns the CSV tables, writes nothing."""
    freq, r2, amp, ph0, ph1, r2_inhom, Js, k = load_csv_data(folder / "fitting_parameters.csv")
    targets_td, prediction_td = load_spectra_data(folder / "targets.npy", folder / "predictions.npy")

    grouped, group_indices = group_frequencies(freq, r2, amp, ph0, ph1, window=window_hz)

    fits_pred, fits_targ = [], []
    all_amp_pred, all_amp_targ, all_r2_pred, all_r2_targ = {}, {}, {}, {}

    for idx, (group, indices) in enumerate(zip(grouped, group_indices)):
        g_freqs, g_r2s, g_amps, g_ph0, g_ph1 = zip(*group)
        Js_group = np.array([Js[i][::-1] for i in indices])
        r2_inhom_group = r2_inhom[indices]

        res_pred = create_and_fit_model(times, prediction_td, g_freqs, g_r2s, g_amps, g_ph0, g_ph1,
                                        Js_group, r2_inhom_group, Tval=0.0, kval=k)
        res_targ = create_and_fit_model(times, targets_td, g_freqs, g_r2s, g_amps, g_ph0, g_ph1,
                                        Js_group, r2_inhom_group, Tval=0.0, kval=k)
        fits_pred.append((res_pred, Js_group))
        fits_targ.append((res_targ, Js_group))

        if verbose:
            print(f"\n--- group {idx + 1}: {len(group)} peaks, redchi {res_pred.redchi:.3e} ---")

        amp_p, _, r2_p, _, _, _ = extract_fit_parameters(res_pred)
        amp_t, _, r2_t, _, _, _ = extract_fit_parameters(res_targ)
        all_amp_pred.update({f"{idx}_{key}": v for key, v in amp_p.items()})
        all_amp_targ.update({f"{idx}_{key}": v for key, v in amp_t.items()})
        all_r2_pred.update({f"{idx}_{key}": v for key, v in r2_p.items()})
        all_r2_targ.update({f"{idx}_{key}": v for key, v in r2_t.items()})

    Js_pred = np.vstack([js for _, js in fits_pred])
    Js_targ = np.vstack([js for _, js in fits_targ])
    global_pred = global_fitting(times, prediction_td, [r for r, _ in fits_pred], Js_pred, 0.0, k, verbose)
    global_targ = global_fitting(times, targets_td, [r for r, _ in fits_targ], Js_targ, 0.0, k, verbose)

    return {
        "all_amp": (all_amp_targ, all_amp_pred),
        "all_r2": (all_r2_targ, all_r2_pred),
        "global_pred": extract_fit_parameters(global_pred),
        "global_targ": extract_fit_parameters(global_targ),
    }


def write_tables(folder: Path, t: dict) -> None:
    save_correlation_data_to_csv(folder / "all_amp_corr.csv", *t["all_amp"], "Amplitude")
    save_correlation_data_to_csv(folder / "all_r2_corr.csv", *t["all_r2"], "R2")

    p_amp, p_amp_err, p_r2, p_r2_err, _, _ = t["global_pred"]
    t_amp, t_amp_err, t_r2, t_r2_err, _, _ = t["global_targ"]
    save_fit_parameters_to_csv(folder / "global_pred.csv", p_amp, p_amp_err, p_r2, p_r2_err, {}, {}, "Pred")
    save_fit_parameters_to_csv(folder / "global_targ.csv", t_amp, t_amp_err, t_r2, t_r2_err, {}, {}, "Target")
    save_correlation_data_to_csv(folder / "global_amp_corr.csv", t_amp, p_amp, "Amplitude")
    save_correlation_data_to_csv(folder / "global_r2_corr.csv", t_r2, p_r2, "R2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="run folder made by 1_generate.py (default: newest run)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg("synthetic", args.config)
    points = int(cfg["points"])
    sw_hz = cfg["field_t"] * cfg["gamma_h"] * cfg["sw_ppm"]
    times = np.linspace(0.0, points / sw_hz, points)
    window_hz = float(cfg["fit"]["group_window_hz"])
    run = resolve_run(cfg, args.run)

    # spectra that were already fitted are never touched; fitting needs the predictions
    todo = [f for f in numeric_subfolders(run / "spectra")
            if (f / "predictions.npy").exists() and not (f / "global_amp_corr.csv").exists()]
    if not todo:
        print("Nothing to do: every predicted spectrum in this run is already fitted "
              "(run 2_predict.py first if there are no predictions).")
        return

    for folder in todo:
        print(f"=== Fitting {folder} ===")
        try:
            write_tables(folder, fit_folder(folder, times, window_hz, args.verbose))
        except Exception as e:
            print(f"❌ Error processing {folder}: {e}")

if __name__ == "__main__":
    main()
