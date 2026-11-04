#!/usr/bin/env python3
"""
Decay curves of the peak fits: for one fit window of one experiment (= one magnetic field), the curve
A(t) = A0 * exp(-R1 * t) of every peak of that window, from the saved fit parameters.

YOUR ORIGINAL SCRIPT, as it is (original_scripts/decay_for_figure.py, unchanged):

    python 5_plot_decays_per_window.py                  # asks "Paste the path to your __exp_* folder", draws it, shows it,
                                          # and also SAVES it as an SVG in a new decays_<timestamp>/ folder

Paste a folder such as   data/experimental/fitting/300_predictions/rp_fit_v1__exp_300_T0.037T__aliphatic_3p10_3p55_3p10_3p55
(relative paths work from here or from the repository root; `python 5_plot_decays_per_window.py --list` shows what exists).

Or choose folders on the command line and save many at once (same drawing code, no prompt):

    python 5_plot_decays_per_window.py --list                                   # sets, experiments, windows
    python 5_plot_decays_per_window.py all                                      # every decay figure of every set
    python 5_plot_decays_per_window.py --set 300_predictions                    # one set
    python 5_plot_decays_per_window.py --set 300_predictions --experiment 300   # one experiment (one field), all its windows
    python 5_plot_decays_per_window.py --set raw_300 --experiment 300 --window doublet_1p51
    python 5_plot_decays_per_window.py --set 300_predictions --experiment 300 --show --no-save    # just look

Fit sets:  210_predictions, 300_predictions (fits of the model's predicted spectra)
           raw_210, raw_300                 (fits of the raw spectra)
Output: a NEW folder  decays_<timestamp>/  (inside the run with --run); nothing is overwritten.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
HERE = Path(__file__).resolve().parent
from lib.common import load_cfg, new_dir, user_path

SETS = ("210_predictions", "300_predictions", "raw_210", "raw_300")
FOLDER_RE = re.compile(r"^(?P<run>.+?)__exp_(?P<exp>\d+)_T(?P<field>[0-9.]+)T__(?P<window>.+)$")


def find_folders(root: Path, sets, experiment, window):
    found = []
    for s in sets:
        for d in sorted((root / s).glob("*__exp_*")):
            m = FOLDER_RE.match(d.name)
            if not m or not (d / "fit_params.json").exists():
                continue
            if experiment is not None and int(m["exp"]) != experiment:
                continue
            if window is not None and window not in m["window"]:
                continue
            found.append((s, d, m))
    return found


def load_decay_module():
    spec = importlib.util.spec_from_file_location("decay_for_figure", HERE / "original_scripts" / "decay_for_figure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # sets the original plot style; its interactive main() is not run
    return mod


def header_peaks(per_delay_csv: Path):
    """Peak labels from the per_delay_amplitudes.csv header (columns '<label>_total'), for windows not in config.json."""
    head = per_delay_csv.read_text().splitlines()[0].split(",")
    return [{"label": h[: -len("_total")]} for h in head[1:] if h.endswith("_total")]


def draw(mod, folder: Path, config_json: Path):
    pars = json.loads((folder / "fit_params.json").read_text())
    taus = mod.load_delays(str(folder / "per_delay_amplitudes.csv"))
    field_val = float(FOLDER_RE.match(folder.name)["field"])
    try:
        meta = mod.load_window_meta(str(config_json), folder.name)
        note = ""
    except ValueError:                    # window is not listed in config.json: take the peaks from the csv header
        label = FOLDER_RE.match(folder.name)["window"]
        meta = {"label": label, "peaks": header_peaks(folder / "per_delay_amplitudes.csv")}
        note = " (window not in config.json: peak labels from the csv header)"
    curves = mod.load_peak_curves(pars, taus, meta.get("peaks", []))
    mod.plot_decays(taus, curves, field_val, meta.get("label", "window"))
    return note


def run_original_interactive(root: Path, parent: Path, show: bool, save: bool):
    """Run the ORIGINAL decay_for_figure.py (its own prompt and main()), then save what it draws."""
    import builtins
    import runpy

    import matplotlib.pyplot as plt
    from lib.common import REPO_ROOT

    out = new_dir(parent, "decays_") if save else None
    answer = {"folder": None}
    real_input, real_show, cwd = builtins.input, plt.show, os.getcwd()

    def resolve(p: str) -> str:
        p = p.strip().strip('"').strip("\'")
        for base in (Path(cwd), REPO_ROOT, root):
            c = (base / Path(p).expanduser())
            if c.is_dir():
                return str(c.resolve())
        return p                                      # not found: the original prints "Invalid folder."

    def fake_input(prompt=""):
        answer["folder"] = resolve(real_input(prompt))
        return answer["folder"]

    def hook(*a, **k):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            if out is not None:
                f = Path(answer["folder"] or "decays")
                name = f"decays_{f.parent.name}_{f.name}.svg"      # <set>_<run>__exp_<n>_T<field>T__<window>
                fig.savefig(out / name)
                print(f"[SAVE] {out / name}")
        if show:
            real_show(*a, **k)
        plt.close("all")

    builtins.input, plt.show = fake_input, hook
    os.chdir(root)                                    # the original reads config.json from the current folder
    try:
        runpy.run_path(str(HERE / "original_scripts" / "decay_for_figure.py"), run_name="__main__")
    except ValueError as e:                           # e.g. a window that is not listed in config.json
        print(f"\n{e}\nThe original script cannot draw this window. "
              f"`python 5_plot_decays_per_window.py --set ... --window ...` draws it with the peak labels taken from the csv header.")
    finally:
        os.chdir(cwd)
        builtins.input, plt.show = real_input, real_show
    if out is not None and not list(out.glob("*.svg")):
        out.rmdir()                                   # nothing was drawn: leave no empty folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="'all' for every decay figure")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="run folder from 4_fit.py (default: the shipped saved results)")
    ap.add_argument("--set", choices=SETS, action="append", help="fit set (repeatable)")
    ap.add_argument("--experiment", type=int, default=None, help="experiment number, e.g. 300")
    ap.add_argument("--window", default=None, help="window label, e.g. doublet_1p51 (part of the name is enough)")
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

    if not (args.names or args.set or args.experiment or args.window or args.list):
        # no selection: your original interactive script (paste a folder, see it, and it is saved too)
        if args.no_show:
            matplotlib.use("Agg")
        run_original_interactive(root, parent, show=not args.no_show, save=not args.no_save)
        return

    sets = args.set or list(SETS)
    folders = find_folders(root, sets, args.experiment, args.window)
    if args.list:
        print("Decay figures available (set: experiments x windows):")
        for s in SETS:
            f = find_folders(root, [s], None, None)
            exps = sorted({int(m["exp"]) for _, _, m in f})
            wins = sorted({m["window"] for _, _, m in f})
            print(f"  {s}: {len(f)} figures; experiments {exps[0]}-{exps[-1]}" if f else f"  {s}: none")
            for w in wins:
                print(f"      {w}")
        print("\nChoose with --set / --experiment / --window, or use 'all'.")
        return
    if not folders:
        raise SystemExit("No decay folders match that selection (see --list).")
    save, show = not args.no_save, args.show
    if not save and not show:
        raise SystemExit("--no-save only makes sense together with --show")
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mod = load_decay_module()
    config_json = root / "config.json"
    if not config_json.exists():
        raise SystemExit(f"{config_json} not found (it lists the fit windows and peak labels)")
    out = new_dir(parent, "decays_") if save else None
    if out:
        print(f"[SAVE] {out}")

    state = {"name": None, "saved": 0}
    real_show = plt.show

    def hook(*a, **k):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            state["saved"] += 1
            if out is not None:
                (out / state["set"]).mkdir(exist_ok=True)
                fig.savefig(out / state["set"] / f"{state['name']}.svg")
        if show:
            real_show(*a, **k)
        plt.close("all")

    plt.show = hook
    skipped = []
    for i, (s, d, m) in enumerate(folders, 1):
        state["set"] = s
        state["name"] = f"decays_{s}_exp{m['exp']}_{m['field']}T_{m['window']}"
        before = state["saved"]
        draw(mod, d, config_json)
        if state["saved"] == before:
            skipped.append((s, m["window"]))
        if i % 100 == 0:
            print(f"  {i}/{len(folders)} folders")
    plt.show = real_show
    print(f"Done: {state['saved']} decay figure(s)" + (f" in {out}" if out else ""))
    if skipped:
        wins = sorted({(s, w) for s, w in skipped})
        print(f"No figure for {len(skipped)} folder(s): their peaks have no A_total0 / R1 in fit_params.json "
              f"(free line amplitudes), so the original decay script draws nothing either. Windows: "
              + ", ".join(sorted({w for _, w in wins})))


if __name__ == "__main__":
    main()
