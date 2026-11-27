#!/usr/bin/env python3
"""R1 of the 150 ms sample against the 30 ms sample, raw and for every approach, from the R1 tables of step 4.

    python 4_r1_correlation.py [--no-show] [--no-save]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BLUE, LABEL, config, mdir, newest, style
from lib.common import new_dir

KEYS = ["fiddle", "fiddle_hf", "phase_only", "rcrd_complex", "rcrd_phase"]
COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#9d755d", "#72b7b2", "#bab0ac", "#222222"]


def pairs(t, kind):
    w = t[t.kind == kind].pivot_table(index=["field_index", "window"], columns="sample", values="R1").dropna()
    return w[(w > 0).all(axis=1)].reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    cfg = config(args)
    tables = {}
    for k in KEYS:
        f = newest(mdir(cfg, k), "r1_*/r1_table.csv")
        if f is None:
            print(f"[SKIP] {k}: step 4 not run")
        else:
            tables[k] = pd.read_csv(f)
    if not tables:
        raise SystemExit("no r1_table.csv found")
    panels = [("raw", "no correction", pairs(next(iter(tables.values())), "raw"))] + [(k, LABEL[k], pairs(t, "corrected")) for k, t in tables.items()]
    windows = sorted(set().union(*[set(p["window"]) for _, _, p in panels]))
    col = dict(zip(windows, COLORS * 2))
    allr = np.concatenate([p[c].to_numpy() for _, _, p in panels for c in ("30 ms", "150 ms")])
    lo, hi = max(allr.min() * 0.8, 1e-2), allr.max() * 1.25
    n = len(panels)
    ncol = 3
    fig, axs = plt.subplots((n + ncol - 1) // ncol, ncol, figsize=(7.0, 2.4 * ((n + ncol - 1) // ncol) + 0.1), layout="constrained", sharex=True, sharey=True)
    rows = []
    for a, (key, name, p) in zip(axs.flat, panels):
        x, y = p["150 ms"].to_numpy(), p["30 ms"].to_numpy()
        mape, r = 100 * float(np.mean(np.abs(y - x) / x)), float(np.corrcoef(np.log10(x), np.log10(y))[0, 1])
        xx = np.logspace(np.log10(lo), np.log10(hi), 50)
        a.plot(xx, xx, "k-", lw=0.8)
        a.fill_between(xx, xx * (1 - mape / 100), xx * (1 + mape / 100), color="0.55", alpha=0.18, lw=0)
        a.plot(x, y, "o", ms=3, color=BLUE, mec="k", mew=0.2, alpha=0.8)
        a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=name, xlabel="R1, 150 ms sample (1/s)" if a in axs.flat[-ncol:] else "")
        a.text(0.04, 0.96, f"MAPE {mape:.1f} %\nr(log) {r:.3f}\nn = {len(p)}", transform=a.transAxes, va="top", fontsize=7)
        rows.append({"variant": key, "MAPE_percent": mape, "r_log": r, "n": len(p)})
    for a in axs[:, 0]:
        a.set_ylabel("R1, 30 ms sample (1/s)")
    for a in axs.flat[n:]:
        a.set_visible(False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if not args.no_save:
        out = new_dir(Path(cfg["out_dir"]), "correlation_")
        fig.savefig(out / "correlation_30_vs_150.svg")
        fig.savefig(out / "correlation_30_vs_150.png", dpi=200)
        fig.savefig(out / "correlation_30_vs_150.pdf")
        pd.DataFrame(rows).to_csv(out / "correlation.csv", index=False)
        print(f"[SAVE] {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
