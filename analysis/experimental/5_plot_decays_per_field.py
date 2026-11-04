#!/usr/bin/env python3
"""
All decay curves: one small panel per magnetic field (fit exp(-R1 t)), one figure per molecule (SI Fig. S5, S6).
This runs YOUR original all_decays.py (figures/all_decays.py, unchanged); only the folders it reads are chosen here and
the figures are saved as SVG. Reads decays/<kind>_<molecule>/exp_<n>_T<field>T.csv (shipped data, or a run from 3_integrate.py).

    python 5_plot_decays_per_field.py                          # shipped data, model predictions (what the SI shows)
    python 5_plot_decays_per_field.py --kind raw               # shuttled input instead
    python 5_plot_decays_per_field.py --run <run folder> --molecule alanine
    python 5_plot_decays_per_field.py --show --no-save         # just look

Output: a NEW folder  all_decays_<timestamp>/decays_<kind>_<molecule>.svg  (inside the run with --run).
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
HERE = Path(__file__).resolve().parent
from lib.common import load_cfg, new_dir, user_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="run folder from 3_integrate.py (default: shipped data)")
    ap.add_argument("--kind", choices=["pred", "raw"], default="pred")
    ap.add_argument("--molecule", default=None, help="only this molecule (default: all in config.json)")
    ap.add_argument("--show", action="store_true", help="also open each figure in a window")
    ap.add_argument("--no-save", action="store_true", help="do not write files (use together with --show)")
    ap.add_argument("--save", action="store_true", help=argparse.SUPPRESS)       # old options: saving is the default,
    ap.add_argument("--no-show", action="store_true", help=argparse.SUPPRESS)    # windows only with --show
    args = ap.parse_args()
    save, show = not args.no_save, args.show and not args.no_show
    if not save and not show:
        raise SystemExit("--no-save only makes sense together with --show")
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_cfg("integration", args.config)
    run = user_path(args.run) if args.run else None
    decays = (run / "decays") if run else cfg["decays_dir"]
    molecules = [args.molecule] if args.molecule else list(cfg["molecules"])

    spec = importlib.util.spec_from_file_location("all_decays", HERE / "original_scripts" / "all_decays.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                       # your script, its own plot style; its main() is called below
    mod.PANEL_FOLDERS = {m: str(Path(decays) / f"{args.kind}_{m}") for m in molecules}

    out = new_dir(run or Path(cfg["out_dir"]), "all_decays_") if save else None
    state = {"i": 0}
    real_show = plt.show

    def hook(*a, **k):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            if out is not None:
                fig.savefig(out / f"decays_{args.kind}_{molecules[state['i']]}.svg")
            state["i"] += 1
        if show:
            real_show(*a, **k)
        plt.close("all")

    plt.show = hook
    try:
        mod.main()
    finally:
        plt.show = real_show
    if out:
        print(f"[SAVE] {out}")


if __name__ == "__main__":
    main()
