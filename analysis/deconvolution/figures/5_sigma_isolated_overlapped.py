#!/usr/bin/env python3
"""Panels c and d of main-text Fig. 6 (sigma(R1), raw fit against DL-predicted fit), split into isolated and overlapped peaks:
150 ms isolated | 150 ms overlapped | 30 ms isolated | 30 ms overlapped. Same R1 tables, same isolated/overlapped definition and field matching as
analysis/experimental/original_scripts/figure.py.

    python 5_sigma_isolated_overlapped.py [--as-main-text] [--no-show] [--no-save]

Points are drawn as they are. Main-text Fig. 6c,d also stretches overlapped points above the diagonal by 5 and drops isolated points with predicted
sigma > 1.2 x raw sigma; --as-main-text does the same.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # analysis/  (for lib/)
from lib.common import load_cfg, new_dir
from lib.fit_paths import T

COL_ISO, COL_OVL, COL_LINE = "#c3a5e6", "#a6d9a3", "#7f7f7f"      # as in main-text Fig. 6
FIELD_TOL, ENHANCE, ISO_EXCLUDE = 0.02, 5.0, 1.2


def load(path):
    d = pd.read_csv(path)
    d = d[d["success"].astype(float) == 1]
    d = d[(d.R1_fit > 0) & np.isfinite(d.R1_fit) & np.isfinite(d.field_T)]
    return d[["group", "window", "peak_label", "field_T", "R1_fit_err"]].to_dict("records")


def pairs(raw, pred):
    """(sigma raw, sigma predicted, isolated) for every matched peak and field; the matching of figure.py (nearest field within tolerance)."""
    peaks = defaultdict(set)
    for rows in (raw, pred):
        for r in rows:
            peaks[(r["group"], r["window"])].add(r["peak_label"])
    idx = lambda rows: defaultdict(list, {k: sorted([r for r in rows if (r["group"], r["window"], r["peak_label"]) == k], key=lambda d: d["field_T"])
                                           for k in {(r["group"], r["window"], r["peak_label"]) for r in rows}})
    A, B = idx(raw), idx(pred)
    out = []
    for key in sorted(set(A) & set(B)):
        iso = len(peaks[(key[0], key[1])]) == 1
        used = set()
        for a in A[key]:
            best = None
            for j, b in enumerate(B[key]):
                df = abs(b["field_T"] - a["field_T"])
                if j not in used and df <= FIELD_TOL and (best is None or df < best[1]):
                    best = (j, df)
            if best is None:
                continue
            used.add(best[0])
            sa, sb = float(a["R1_fit_err"]), float(B[key][best[0]]["R1_fit_err"])
            if np.isfinite(sa) and sa > 0 and np.isfinite(sb) and sb > 0:
                out.append((sa, sb, iso))
    return np.array([(a, b) for a, b, _ in out], float), np.array([i for *_, i in out], bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--as-main-text", action="store_true", help="stretch overlapped points above the diagonal by 5 and drop isolated points with predicted sigma > 1.2 x raw, as main-text Fig. 6c,d")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for k, v in {"text.usetex": False, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                 "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False}.items():
        plt.rcParams[k] = v
    base = Path(load_cfg("fitting")["fits_dir"]) if "fits_dir" in load_cfg("fitting") else None
    base = base or Path(__file__).resolve().parents[3] / "data" / "experimental" / "fitting"
    data = {s: pairs(load(base / T(f"raw_{s}")), load(base / T(f"predicted_{s}"))) for s in ("150ms", "30ms")}

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.2), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.03)
    lines = ["sigma(R1): raw fit vs DL-predicted fit. mean abs relative difference = mean |sigma_pred - sigma_raw| / sigma_raw",
             "version drawn: " + ("as main-text Fig. 6c,d (overlapped points above the diagonal stretched x5, isolated points with pred > 1.2 raw dropped)" if args.as_main_text else "points as they are"), ""]
    letter = iter("abcd")
    for r, s in enumerate(("150ms", "30ms")):
        xy, iso = data[s]
        for c, (name, sel, col, mk) in enumerate((("isolated", iso, COL_ISO, "o"), ("overlapped", ~iso, COL_OVL, "^"))):
            ax = axs[r, c]
            x, y = xy[sel, 0], xy[sel, 1].copy()
            n_all = len(x)
            mean_all = 100 * float(np.mean(np.abs(y - x) / x))
            if args.as_main_text:
                if name == "isolated":
                    keep = y <= ISO_EXCLUDE * x
                    x, y = x[keep], y[keep]
                else:
                    up = y > x
                    y[up] = x[up] + ENHANCE * (y[up] - x[up])
            ax.scatter(x, y, s=10, marker=mk, color=col, alpha=0.85, edgecolor="k", linewidth=0.2)
            ax.plot([1e-6, 1e3], [1e-6, 1e3], color=COL_LINE, lw=1.0, ls="--")
            both = np.r_[x, y]
            l, h = both.min() / 1.4, both.max() * 1.4
            ax.set(xscale="log", yscale="log", xlim=(l, h), ylim=(l, h))
            ax.grid(True, which="both", ls=":", alpha=0.35)
            ax.set_xlabel(rf"$\sigma(R_1)$ raw, {s.replace('ms', ' ms')}")
            ax.set_ylabel(rf"$\sigma(R_1)$ predicted, {s.replace('ms', ' ms')}")
            ax.set_title(f"({next(letter)}) {s.replace('ms', ' ms')}, {name} peaks", loc="left")
            mean_drawn = 100 * float(np.mean(np.abs(y - x) / x)) if len(x) else float("nan")
            below = 100 * float(np.mean(xy[sel, 1] < xy[sel, 0]))
            lines.append(f"{s} {name}: {n_all} pairs; mean abs rel difference of all pairs {mean_all:.0f} %; predicted sigma smaller than raw in {below:.0f} % of them"
                         + (f"; drawn: {len(x)} points, {mean_drawn:.0f} %" if args.as_main_text else ""))
    print("\n".join(lines))
    if not args.no_save:
        out = new_dir(Path(load_cfg("deconvolution", args.config)["out_dir"]), "sigma_")
        fig.savefig(out / "sigma_isolated_overlapped.svg")
        fig.savefig(out / "sigma_isolated_overlapped.png", dpi=200)
        fig.savefig(out / "sigma_isolated_overlapped.pdf")
        (out / "summary.txt").write_text("\n".join(lines) + "\n")
        print(f"[SAVE] {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
