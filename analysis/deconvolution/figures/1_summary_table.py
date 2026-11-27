#!/usr/bin/env python3
"""Table and figure of all approaches side by side (check peaks, noise, R1 agreement), from the newest results of steps 3 and 4. No ranking.

    python 1_summary_table.py [--no-show] [--no-save]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE_KEYS, BLUE, GREY, LABEL, config, mdir, newest, style
from lib.common import new_dir

PEAKS = ["singlet_7p79", "singlet_7p31", "alanine_doublet_1p47"]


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
    keys = [k for b in BASE_KEYS for k in (b, b + "_hf")]
    rows, raw_done = [], False
    for key in keys:
        chk, r1 = newest(mdir(cfg, key), "check_*/check.csv"), newest(mdir(cfg, key), "r1_*/r1_table.csv")
        if chk is None or r1 is None:
            print(f"[SKIP] {key}: step 3 or 4 not run yet")
            continue
        c = pd.read_csv(chk)
        c = c[c.split == "test"]
        row = {"variant": key, "label": LABEL[key]}
        for p in PEAKS:
            q = c[c.peak == p]
            row[f"{p}_misfit"] = 100 * q.misfit_after.median()
            row[f"{p}_misfit_raw"] = 100 * q.misfit_before.median()
            row[f"{p}_improved"] = f"{int((q.misfit_after < q.misfit_before).sum())}/{len(q)}"
            row[f"{p}_integral"] = 100 * q.integral_change.median()
            row[f"{p}_abs_integral"] = 100 * q.integral_change.abs().median()
        row["noise_gain"] = c.noise_gain.median()
        t = pd.read_csv(r1)
        for kind in ("raw", "corrected"):
            w = t[t.kind == kind].pivot_table(index=["field_index", "window"], columns="sample", values="R1").dropna()
            w = w[(w > 0).all(axis=1)]
            row[f"R1_MAPE_{kind}"] = 100 * float(np.mean(np.abs(w["30 ms"] - w["150 ms"]) / w["150 ms"]))
            row[f"R1_r_{kind}"] = float(np.corrcoef(np.log10(w["150 ms"]), np.log10(w["30 ms"]))[0, 1])
        rows.append(row)
    if not rows:
        raise SystemExit("no variant has steps 3 and 4 yet")
    df = pd.DataFrame(rows)

    lines = ["All variants, reference = the 7.06 ppm singlet. Check peaks (never used for a kernel), TEST FIDs, medians. No winner is declared here.",
             "'own width' = ideal line fitted freely; 'HF width' = width from hf.fid, position, amplitude, phase fitted.", ""]
    hdr = f"{'variant':>30} | " + " | ".join(f"{p[:14]:>14} misfit  d.integral" for p in PEAKS) + " | noise | R1 MAPE %  r(log)"
    lines.append(hdr)
    ref = df.iloc[0]
    lines.append(f"{'no correction':>30} | " + " | ".join(f"{'':>6}{ref[f'{p}_misfit_raw']:>9.1f} %{'0':>9}" for p in PEAKS) + f" | {'1.00':>5} | {ref['R1_MAPE_raw']:>8.1f} {ref['R1_r_raw']:>7.3f}")
    for _, r in df.iterrows():
        lines.append(f"{r['label']:>30} | " + " | ".join(f"{'':>6}{r[f'{p}_misfit']:>9.1f} %{r[f'{p}_integral']:>+8.1f}%" for p in PEAKS)
                     + f" | {r['noise_gain']:>5.2f} | {r['R1_MAPE_corrected']:>8.1f} {r['R1_r_corrected']:>7.3f}")
    lines += ["", "improved (misfit smaller after than before, number of FIDs): " + "; ".join(f"{r['label']}: " + "/".join(r[f'{p}_improved'] for p in PEAKS) for _, r in df.iterrows())]
    summary = "\n".join(lines)
    print(summary)

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.6), layout="constrained")
    y = np.arange(len(df))[::-1]
    own = ~df.variant.str.endswith("_hf")
    col = [GREY if o else BLUE for o in own]
    for a, p, ttl in zip(axs[:2], PEAKS[:2], ("7.79 ppm singlet", "7.31 ppm singlet")):
        a.barh(y, df[f"{p}_misfit"], color=col, height=0.7)
        a.axvline(ref[f"{p}_misfit_raw"], color="k", lw=0.8, ls="--")
        a.set(title=f"{ttl}: misfit (%)", xlim=(0, max(30, df[f"{p}_misfit"].max() * 1.1)), yticks=y if a is axs[0] else [])
        if a is axs[0]:
            a.set_yticklabels(df.label, fontsize=7)
    a = axs[2]
    a.barh(y, df["alanine_doublet_1p47_integral"], color=col, height=0.7)
    a.axvline(0, color="k", lw=0.8)
    a.set(title="1.47 ppm doublet: integral change (%)", yticks=[])
    for a in axs:
        a.spines["left"].set_visible(a is axs[0])
    fig.text(0.01, 0.005, "grey: own fitted width; blue: HF width; dashed: no correction (test FIDs, median)", fontsize=7, color="0.35")
    if not args.no_save:
        out = new_dir(Path(cfg["out_dir"]), "compare_")
        fig.savefig(out / "comparison.svg")
        df.to_csv(out / "comparison.csv", index=False)
        (out / "summary.txt").write_text(summary + "\n")
        print(f"[SAVE] {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
