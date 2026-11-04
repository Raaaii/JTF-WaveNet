#!/usr/bin/env python3
"""
NMRD profile: R1 as a function of magnetic field (log scale), for every molecule.
Shuttled input ("raw", no ML) as a line with its fit error band, model prediction ("pred") as points.
Reads dispersion/<molecule>_<pred|raw>.csv (rows: field, R1, R1 error).

    python 5_plot_nmrd.py                         # shipped data
    python 5_plot_nmrd.py --run <run folder> --save --no-show
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import user_path, load_cfg, new_dir

# same colours as figure.py: histidine green, alanine purple
COLORS = {"histidine": (0.4, 0.75, 0.4), "alanine": (0.6, 0.4, 0.85)}
EXTRA = [(0.4, 0.6, 0.85), (0.85, 0.55, 0.40)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="run folder from 3_integrate.py (default: shipped data)")
    ap.add_argument("--log-y", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")

    cfg = load_cfg("integration", args.config)
    run = user_path(args.run) if args.run else None
    disp = (run / "dispersion") if run else cfg["dispersion_dir"]

    fig, ax = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
    for i, mol in enumerate(cfg["molecules"]):
        pred, raw = Path(disp) / f"{mol}_pred.csv", Path(disp) / f"{mol}_raw.csv"
        if not (pred.exists() and raw.exists()):
            print(f"[WARN] {mol}: dispersion files not found in {disp}")
            continue
        p, r = np.loadtxt(pred, delimiter=","), np.loadtxt(raw, delimiter=",")
        color = COLORS.get(mol, EXTRA[i % len(EXTRA)])
        err = np.nan_to_num(r[2])
        ax.fill_between(r[0], r[1] - err, r[1] + err, color=color, alpha=0.25, lw=0)
        ax.plot(r[0], r[1], color=color, lw=1.5, label=f"{mol}, shuttled")
        ax.scatter(p[0], p[1], color=color, edgecolor="k", linewidth=0.5, s=18, zorder=3, label=f"{mol}, ML")

    ax.set_xscale("log")
    if args.log_y:
        ax.set_yscale("log")
    ax.set_xlabel(r"Magnetic field $B_0$ (T)")
    ax.set_ylabel(r"$R_1$ (s$^{-1}$)")
    ax.legend(frameon=False, fontsize=6)
    ax.spines[["top", "right"]].set_visible(False)

    if args.save:
        out = new_dir(run or Path(cfg["out_dir"]), "nmrd_")
        fig.savefig(out / "nmrd.svg")
        print(f"[SAVE] {out}")
    if not args.no_show:
        print("[SHOW] close the window to continue (add --save to write files)")
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
