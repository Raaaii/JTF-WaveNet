#!/usr/bin/env python3
"""
From model predictions to relaxation rates.

For every experiment (one per magnetic field) and every molecule in config.json:
  1. take the spectrum of each of the 8 delays (model prediction = "pred", shuttled input = "raw"),
  2. integrate the molecule's peak window after subtracting a straight baseline fitted through the
     first and last `baseline_points` points of the window,
  3. normalise to the largest value -> one decay curve per field   (decays/<kind>_<molecule>/exp_<n>_T<field>T.csv)
  4. fit  exp(-R1 * t)                                         -> R1 dispersion over fields
                                                                  (dispersion/<molecule>_<kind>.csv:
                                                                   rows = fields, R1, R1 standard error)

Every call writes a NEW run folder  <runs_dir>/<timestamp>/ ; nothing existing is touched.
Input: YOUR folder with the .npy files written by analysis/experimental/2_predict.py
(pred_vd300_delay0003ms.npy, nf_vd300_...), or the older pred_vd300_idx0.npy naming.
The folder is required; the shipped data is never fitted or overwritten. Every run also stores
preview.svg (one spectrum with the windows and baselines). Before integrating, that spectrum is shown
and you are asked to confirm (skip with --no-preview).

    python 3_integrate.py --predictions-dir <your folder> [--experiments 300 328] [--no-preview]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from lmfit import Model

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import (add_data_args, apply_data_args, find_array, load_cfg, load_ppm_axis, make_ft, make_ft_pt,
                    new_dir, predict_delay_tags, read_fields)


def fit_baseline(x, y, n):
    """Straight line through the first n and last n points of the window."""
    coeffs = np.polyfit(np.concatenate((x[:n], x[-n:])), np.concatenate((y[:n], y[-n:])), 1)
    return np.polyval(coeffs, x)


def exp_decay(t, R1):
    return np.exp(-R1 * t)


def load_spectra(directory: Path, experiment: int, cfg: dict, delay_ms) -> dict[str, list] | None:
    """Spectra of all delays for one experiment: {'pred': [...], 'raw': [...]} or None if files are missing."""
    n_delays = len(cfg["decay_times_s"])
    out = {"pred": [], "raw": []}
    for k in range(n_delays):
        pred_p = find_array(directory, "pred", experiment, k, delay_ms)
        raw_p = find_array(directory, "nf", experiment, k, delay_ms)
        if pred_p is None or raw_p is None:
            return None
        out["pred"].append(make_ft_pt(np.load(pred_p), cfg))
        out["raw"].append(make_ft(np.load(raw_p), cfg))
    return out


def integrate(spectra, ppm_axis, window, n_baseline):
    sel = (ppm_axis < window[1]) & (ppm_axis > window[0])
    ppm = ppm_axis[sel]
    pts = np.array([np.sum(s[sel] - fit_baseline(ppm, s[sel], n_baseline)) for s in spectra])
    return pts / np.max(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    add_data_args(ap, predictions_required=True)     # fitting only runs on a folder YOU choose
    ap.add_argument("--experiments", type=int, nargs=2, metavar=("FIRST", "LAST"), default=None)
    ap.add_argument("--no-preview", action="store_true",
                    help="do not show the spectrum / ask for confirmation first (e.g. in scripts)")
    args = ap.parse_args()

    cfg = apply_data_args(load_cfg("integration", args.config), args)
    pred_dir = cfg["predictions_dir"]
    first, last = args.experiments or cfg["experiments"]
    delay_ms = predict_delay_tags(cfg)
    times = np.array(cfg["decay_times_s"])

    fields = read_fields(cfg["fields_file"])
    experiments = sorted((e for e in range(first, last + 1) if e in fields), key=lambda e: fields[e])
    ppm_axis = np.flip(load_ppm_axis(cfg))

    # check the predictions BEFORE creating a run folder
    spectra_by_exp = {e: load_spectra(pred_dir, e, cfg, delay_ms) for e in experiments}
    missing = [e for e, sp in spectra_by_exp.items() if sp is None]
    if len(missing) == len(experiments):
        raise SystemExit(
            f"No prediction files (pred_/nf_ for all {len(cfg['decay_times_s'])} delays) found in {pred_dir}\n"
            f"for experiments {first}-{last}. Run analysis/experimental/2_predict.py first, "
            f"or pass --predictions-dir.")
    if missing:
        print(f"[WARN] {len(missing)} of {len(experiments)} experiments have no predictions and are skipped: "
              f"{sorted(missing)}\n       Run 2_predict.py for all experiments to get the full R1 dispersion.")
    if len(experiments) - len(missing) < 3:
        print("[WARN] fewer than 3 fields: the R1 dispersion will be nearly empty.")

    # one spectrum with the windows and baselines, so you can see what will be integrated
    import importlib.util
    _spec = importlib.util.spec_from_file_location("preview", Path(__file__).resolve().parent / "3_preview_integration.py")
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    make_preview = _mod.make_preview
    first_exp = next(e for e in experiments if spectra_by_exp[e] is not None)
    preview = make_preview(cfg, spectra_by_exp[first_exp]["pred"][0], ppm_axis, cfg["molecules"],
                           f"Preview: experiment {first_exp} ({fields[first_exp]:.3f} T), delay 0, model prediction")
    if not args.no_preview:
        import matplotlib.pyplot as plt
        print("[SHOW] This is what will be integrated: the windows, the baselines (dashed) and the areas (shaded).\n"
              "       Close the window to continue.")
        plt.show()
        if sys.stdin.isatty() and input("Integrate with these windows and baselines? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("Stopped. Change 'molecules' in config.json (or try 3_preview_integration.py --window ...) and run again.")

    run = new_dir(Path(cfg["runs_dir"]))
    print(f"[RUN] {run}")
    preview.savefig(run / "preview.svg")

    rates = {(m, k): ([], [], []) for m in cfg["molecules"] for k in ("pred", "raw")}
    for exp in experiments:
        spectra = spectra_by_exp[exp]
        if spectra is None:
            continue
        field = fields[exp]
        print(f"[EXP {exp}] {field:.3f} T")

        for mol, mcfg in cfg["molecules"].items():
            for kind in ("pred", "raw"):
                points = integrate(spectra[kind], ppm_axis, mcfg["window_ppm"], int(mcfg["baseline_points"]))

                out_dir = run / "decays" / f"{kind}_{mol}"
                out_dir.mkdir(parents=True, exist_ok=True)
                np.savetxt(out_dir / f"exp_{exp}_T{field:.3f}T.csv", np.column_stack((times, points)),
                           delimiter=",", header="time(s),normalized_intensity", comments="")

                result = Model(exp_decay).fit(points, Model(exp_decay).make_params(R1=7), t=times)
                x, r, e = rates[(mol, kind)]
                x.append(field)
                r.append(result.params["R1"].value)
                e.append(result.params["R1"].stderr)

    (run / "dispersion").mkdir(exist_ok=True)
    for (mol, kind), (x, r, e) in rates.items():
        if not x:
            continue
        np.savetxt(run / "dispersion" / f"{mol}_{kind}.csv", np.stack([x, r, e]), delimiter=",")
    print(f"\nDone. Figure from this run: python 5_plot_spectra_decays_r1.py --run {run}")


if __name__ == "__main__":
    main()
