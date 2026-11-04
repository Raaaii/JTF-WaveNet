#!/usr/bin/env python3
"""
Generate synthetic HF / vibrated-NF / clean-NF spectra with the package generator.

Every call creates a NEW run folder  <runs_dir>/<timestamp>/  (runs_dir is set in config.json) with
one sub-folder per spectrum in  spectra/<n>.0/ :

    fitting_parameters.csv   ground-truth peak parameters (+ baseline slope k) used by 3_fit.py
    fid_hf.npy, fid_nf_vib.npy, total_signal.npy, clean_signal.npy, roofing_k.txt

Generation settings live in generator_config.json (same schema as configs/default_generator.json).
Existing data is never touched.

    python 1_generate.py --n 500
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import load_cfg, new_dir
from jtf_wavenet.data.generator_core import create_common_aux_vars, generate_all_signals_once
from jtf_wavenet.data.parameter_sampling import (
    load_config,
    random_parameter_gen_with_HF,
    to_flat_core_config,
)
from jtf_wavenet.utils import tf_funcs


def generate_one(gen_cfg_path: Path) -> dict:
    """Sample one spectrum. Returns the arrays and ground-truth parameters to save."""
    config = to_flat_core_config(load_config(gen_cfg_path))
    total_points = config["total_points"]

    sw_lo, sw_hi = config["_cfg"]["spectrum"]["sw_ppm_range"]
    sw_ppm = tf.random.uniform([], minval=sw_lo, maxval=sw_hi, dtype=tf.float32)
    config["_cfg"]["spectrum"]["sw_ppm"] = float(sw_ppm.numpy())
    config["_cfg"]["spectrum"]["sw_hz"] = config["field"] * config["gamma_h"] * sw_ppm
    config["sw_ppm"] = sw_ppm
    config["sw_hz"] = config["_cfg"]["spectrum"]["sw_hz"]
    acquisition_time = total_points / config["sw_hz"]

    fid_mask, window = create_common_aux_vars(config, total_points, acquisition_time)
    hf_params, nf_params, vib_params = random_parameter_gen_with_HF(config["_cfg"])

    hf_fid, nf_vib_fid, nf_clean_fid, _, k_val = generate_all_signals_once(
        config, hf_params, nf_params, vib_params, fid_mask, window, return_k=True
    )

    # complex_to_real_reshape is channel-first (2, points); saved data is (points, 2)
    hf_real = tf.transpose(tf_funcs.complex_to_real_reshape(hf_fid))
    nf_vib_real = tf.transpose(tf_funcs.complex_to_real_reshape(nf_vib_fid))
    nf_clean_real = tf.transpose(tf_funcs.complex_to_real_reshape(nf_clean_fid))

    total_signal = tf.stack([hf_real, nf_vib_real], axis=2)        # (points, 2, 2)

    # target: DC-corrected FFT of the clean NF FID, stored as frequency-domain RI (points, 2)
    clean_c = tf.complex(nf_clean_real[:, 0], nf_clean_real[:, 1])
    clean_c = tf.concat([clean_c[:1] / 2, clean_c[1:]], axis=0)
    clean_fd = tf.signal.fftshift(tf.signal.fft(clean_c), axes=0)
    clean_signal = tf.cast(tf.stack([tf.math.real(clean_fd), tf.math.imag(clean_fd)], axis=1), tf.float32)

    n_peaks = len(nf_params["frequency"])
    phase = np.real(nf_params["phase"].numpy())
    r2_inhom = np.real(nf_params["r2_inhom"].numpy())
    if np.ndim(r2_inhom) == 0 or len(r2_inhom) == 1:
        r2_inhom = np.repeat(r2_inhom, n_peaks)
    k_value = float(np.real(k_val.numpy()))

    table = pd.DataFrame({
        "frequency": np.real(nf_params["frequency"].numpy()),
        "r2": np.real(nf_params["r2"].numpy()),
        "amplitude": np.real(nf_params["peak_amplitude_main"].numpy()),
        "phase_0": phase[0],
        "phase_1": phase[1] if len(phase) > 1 else 0.0,
        "r2_inhom": r2_inhom,
        "Js": np.real(nf_params["scalar_coupling"].numpy()).tolist(),
        "k": [k_value] * n_peaks,
    })

    return {
        "table": table,
        "total_signal": total_signal.numpy(),
        "clean_signal": clean_signal.numpy(),
        "fid_hf": hf_real.numpy(),
        "fid_nf_vib": nf_vib_real.numpy(),
        "k": k_value,
    }


def save_one(folder: Path, d: dict) -> None:
    d["table"].to_csv(folder / "fitting_parameters.csv", index=False)
    np.save(folder / "total_signal.npy", d["total_signal"])
    np.save(folder / "clean_signal.npy", d["clean_signal"])
    np.save(folder / "fid_hf.npy", d["fid_hf"])
    np.save(folder / "fid_nf_vib.npy", d["fid_nf_vib"])
    (folder / "roofing_k.txt").write_text(f"{d['k']:.8f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, required=True, help="number of spectra to generate")
    args = ap.parse_args()

    cfg = load_cfg("synthetic", args.config)
    gen_cfg = Path(cfg["generator_config"])

    run = new_dir(Path(cfg["runs_dir"]))          # always a new folder
    shutil.copy(gen_cfg, run / "generator_config.json")
    for i in range(1, args.n + 1):
        folder = run / "spectra" / f"{i}.0"
        folder.mkdir(parents=True)
        save_one(folder, generate_one(gen_cfg))
        print(f"[{i}/{args.n}] saved {folder}")
    print(f"\nNew run: {run}\nNext: python 2_predict.py --run {run}")

if __name__ == "__main__":
    main()
