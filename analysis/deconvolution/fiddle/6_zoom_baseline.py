#!/usr/bin/env python3
"""Entire spectrum of one FID before and after FIDDLE, real part only, y axis zoomed on the baseline (peaks run off the top).

    python 6_zoom_baseline.py [--experiment 300] [--delay 0] [--ymin -0.03] [--ymax 0.06] [--xlim 8.3 0.8] [--no-show] [--no-save]

--ymin/--ymax are fractions of the tallest raw peak.
"""
import sys
from pathlib import Path

import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import _finish, config, correct, mdir, method_key, parser, resolve_lambda, style
from lib.common import new_dir
from lib.deconvolution import read_fids, to_spectrum

GREEN, PURPLE = "#8fd19e", "#b79ce0"   # pastel

if __name__ == "__main__":
    ap = parser(__doc__, "fiddle")
    ap.add_argument("--experiment", type=int, default=300)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--ymin", type=float, default=-0.03)
    ap.add_argument("--ymax", type=float, default=0.06)
    ap.add_argument("--xlim", type=float, nargs=2, default=None, help="ppm range, high to low (default: whole axis)")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    key, cfg = method_key("fiddle", args), config(args)
    _, data, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{args.experiment}" / cfg["fid_name"])
    fid, ppm = data[args.delay], axis.ppm
    res, _ = correct(key, fid, axis, cfg, resolve_lambda(cfg, key))
    before, after = to_spectrum(fid), to_spectrum(res["corrected"])
    top = before.real.max()

    fig, a = plt.subplots(figsize=(10, 3.2), layout="constrained")
    a.plot(ppm, before.real, color=GREEN, lw=0.8, label="before")
    a.plot(ppm, after.real, color=PURPLE, lw=0.8, label="after")
    a.axhline(0, color="0.7", lw=0.5)
    a.set(xlim=tuple(args.xlim) if args.xlim else (ppm.max(), ppm.min()), ylim=(args.ymin * top, args.ymax * top), yticks=[], xlabel="chemical shift (ppm)")
    a.legend(frameon=False, loc="upper right", ncol=2)
    out = None if args.no_save else new_dir(mdir(cfg, key), "baseline_")
    _finish(fig, plt, args, out, f"baseline_vd{args.experiment}_delay{args.delay}.svg")
