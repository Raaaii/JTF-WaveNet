#!/usr/bin/env python3
"""
Decay overview: for every fit window, ONE figure with a panel per magnetic field (4 per row): the decay of every peak
(points) and the mono-exponential fit (lines), with R1 +- error in each panel. These are SI Fig. S9-S12: peaks 8 and 9
(tryptophan H-alpha, histidine H-alpha = the window region_3p90_4p20) for the raw and the predicted spectra, 150 ms (210) and 30 ms (300).

This runs YOUR original visalise.py (figures/visalise.py, unchanged): only the config it reads is chosen here and the figures are saved as SVG.
  predicted fits: config.json (run rp_fit_v1)      raw fits: config_raw.json (run rp_fit_v10)

    python 5_plot_decay_overview.py --list
    python 5_plot_decay_overview.py                                        # every window of the four sets (7 windows x 4 sets)
    python 5_plot_decay_overview.py --set raw_210 --window region_3p90_4p20      # S9
    python 5_plot_decay_overview.py --set 210_predictions --window region_3p90_4p20   # S10
    python 5_plot_decay_overview.py --set raw_300 --window region_3p90_4p20      # S11
    python 5_plot_decay_overview.py --set 300_predictions --window region_3p90_4p20   # S12
    python 5_plot_decay_overview.py --set raw_300 --window region_3p90_4p20 --show --no-save

Output: a NEW folder  decays_all_fields_<timestamp>/decays_all_fields_<set>_<window>.svg  (inside the run with --run).
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import tempfile
from pathlib import Path

import matplotlib

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
HERE = Path(__file__).resolve().parent
from lib.common import REPO_ROOT, load_cfg, new_dir, user_path

# set -> (config file, what it is)
SETS = {
    "210_predictions": ("config.json", "predicted spectra, 150 ms stabilization delay"),
    "300_predictions": ("config.json", "predicted spectra, 30 ms stabilization delay"),
    "raw_210": ("config_raw.json", "raw spectra, 150 ms stabilization delay"),
    "raw_300": ("config_raw.json", "raw spectra, 30 ms stabilization delay"),
}
SPECTRUM_FT = load_cfg("integration")["ppm_reference"]       # only used for the ppm axis of the component plots


def load_module():
    spec = importlib.util.spec_from_file_location("visalise", HERE / "original_scripts" / "visalise.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="run folder from 4_fit.py (default: the shipped saved results)")
    ap.add_argument("--set", choices=list(SETS), action="append", help="fit set (repeatable; default: all four)")
    ap.add_argument("--window", default=None, help="window label, e.g. region_3p90_4p20 (peaks 8 and 9)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--show", action="store_true", help="also open every figure in a window")
    ap.add_argument("--no-save", action="store_true", help="do not write files (use together with --show)")
    ap.add_argument("--no-show", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    cfg = load_cfg("fitting", args.config)
    if args.run:
        run = user_path(args.run)
        root, parent = run / "fit_results", run
        if not root.is_dir():
            raise SystemExit(f"{run} is not a run folder made by 4_fit.py")
    else:
        run, root, parent = None, cfg["fit_results_dir"], Path(cfg["out_dir"])
    if args.list:
        wins = [w["label"] for w in json.loads((root / "config.json").read_text())["windows"]]
        print("Sets:", *[f"\n  {s}: {d}" for s, (_, d) in SETS.items()])
        print("\nWindows (one figure each):", *[f"\n  {w}" for w in wins])
        print("\nPeaks 8 and 9 (SI Fig. S9-S12) are in the window region_3p90_4p20.")
        return
    save, show = not args.no_save, args.show and not args.no_show
    if not save and not show:
        raise SystemExit("--no-save only makes sense together with --show")
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = new_dir(parent, "decays_all_fields_") if save else None
    if out:
        print(f"[SAVE] {out}")
    saved = []
    for s in (args.set or list(SETS)):
        cfg_file, desc = SETS[s]
        conf = json.loads((root / cfg_file).read_text())
        conf.setdefault("io", {})
        conf["io"]["out_root"] = str(root / s)                      # where the per-window fit folders of this set are
        conf["io"]["fid_for_ppm"] = str(SPECTRUM_FT)
        tmp = tempfile.TemporaryDirectory()
        (Path(tmp.name) / "config.json").write_text(json.dumps(conf))
        os.environ["FIT_CONFIG"] = str(Path(tmp.name) / "config.json")

        mod = load_module()
        state = {"window": None}
        orig_plot, real_show = mod.plot_decays_all_fields_one_figure, plt.show

        def wrapped(fields_bundle, group, base_label, *a, **k):
            state["window"] = base_label
            return orig_plot(fields_bundle, group, base_label, *a, **k)

        def hook(*a, **k):
            for num in plt.get_fignums():
                fig = plt.figure(num)
                w = state["window"]
                if out is not None and (args.window is None or args.window == w):
                    name = f"decays_all_fields_{s}_{w}.svg"
                    fig.savefig(out / name)
                    saved.append(name)
            if show:
                real_show(*a, **k)
            plt.close("all")

        mod.plot_decays_all_fields_one_figure, plt.show = wrapped, hook
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):               # visalise.py prints a lot
                mod.main()
        except SystemExit as e:
            print(buf.getvalue()[-1200:])
            raise SystemExit(f"visalise.py stopped for {s}: {e}")
        finally:
            plt.show = real_show
            tmp.cleanup()
        print(f"  {s}: done ({desc})")
    print(f"Done: {len(saved)} figure(s)" + (f" in {out}" if out else ""))


if __name__ == "__main__":
    main()
