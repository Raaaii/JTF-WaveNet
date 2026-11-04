#!/usr/bin/env python3
from lib.fit_paths import T          # the paths of the R1 tables are defined in config.json ("tables")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.size"] = 8
FIELD_DECIMALS = 6

P150_PRED = Path(T("predicted_150ms"))
P030_PRED = Path(T("predicted_30ms_fix"))
P150_RAW  = Path(T("raw_150ms"))
P030_RAW  = Path(T("raw_30ms"))


def norm_text(s):
    return s.astype(str).str.strip().str.lower().str.replace(r"\s+"," ",regex=True)


def load_and_prepare(path, tag):
    df = pd.read_csv(path)
    if "success" in df.columns:
        df = df[df["success"] == 1]

    df["group_norm"]  = norm_text(df["group"])
    df["window_norm"] = norm_text(df["window"])
    df["peak_norm"]   = norm_text(df["peak_label"])
    df["n"]           = df["n"].astype(int)
    df["field_key"]   = np.round(df["field_T"], FIELD_DECIMALS)

    out = df.groupby(
        ["field_key","group_norm","window_norm","peak_norm","n"],
        as_index=False
    ).agg({"R1_fit":"median"})

    return out.rename(columns={"R1_fit": f"R1_{tag}"})


def build_pairs(p1, p2, label):
    tag1, tag2 = f"{label}_150", f"{label}_30"
    d1 = load_and_prepare(p1, tag1)
    d2 = load_and_prepare(p2, tag2)

    keys=["field_key","group_norm","window_norm","peak_norm","n"]
    merged = d1.merge(d2, on=keys)

    x = merged[f"R1_{tag1}"].to_numpy(float)
    y = merged[f"R1_{tag2}"].to_numpy(float)

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    return dict(
        x=x,
        y=y,
        rmse=np.sqrt(np.mean((y-x)**2)) if len(x) else np.nan,
        n=len(x)
    )


def add_mape_band(ax, x, y, lo, hi):
    """ adds scatter legend, ideal legend, MAPE band with % """

    # --- SCATTER LEGEND ---
    ax.plot(x, y, "o", ms=4, alpha=0.85, label=f"pairs (n={len(x)})")

    # --- MAPE PART ---
    mask = (x > 0) & (y > 0)
    xv, yv = x[mask], y[mask]

    if len(xv) == 0:
        print("⚠ No positive values for MAPE")
        return

    mape = float(np.mean(np.abs(yv - xv) / xv))
    mape_pct = 100*mape

    # Ideal x=y
    xx = np.logspace(np.log10(lo), np.log10(hi), 400)
    ax.plot(xx, xx, "-", lw=1.1, color="black", label="ideal (y=x)")

    if mape > 0:
        upper = xx * (1 + mape)
        lower = xx * (1 - mape)

        ax.fill_between(xx, lower, upper,
                        color="purple", alpha=0.15)

        ax.plot(xx, upper, "--", lw=0.8, color="purple")
        ax.plot(xx, lower, "--", lw=0.8, color="purple")

        ax.plot([], [], color="purple", ls="--",
                label=f"±MAPE = {mape_pct:.1f}%")
    else:
        print("⚠ MAPE = 0 → no band drawn")


def main():

    raw  = build_pairs(P150_RAW,  P030_RAW,  "raw")
    pred = build_pairs(P150_PRED, P030_PRED, "pred")

    all_vals = np.concatenate([raw["x"], raw["y"], pred["x"], pred["y"]])
    lo, hi = float(all_vals.min()), float(all_vals.max())

    lo = max(lo*0.9, 1e-6)
    hi = hi*1.1

    fig, axes = plt.subplot_mosaic("AB", figsize=(3.5,1.5), dpi=140)
    axA, axB = axes["A"], axes["B"]

    # ---------------- RAW ----------------
    add_mape_band(axA, raw["x"], raw["y"], lo, hi)

    axA.set_xscale("log");  axA.set_yscale("log")
    axA.set_xlim(lo, hi);   axA.set_ylim(lo, hi)
    axA.set_xlabel("R1 @ 150 ms (raw)")
    axA.set_ylabel("R1 @ 30 ms (raw)")

    axA.text(-0.15, 1.05, "(a)", transform=axA.transAxes)

    axA.legend(frameon=False, loc="upper left", fontsize=8)

    # ---------------- PRED ----------------
    add_mape_band(axB, pred["x"], pred["y"], lo, hi)

    axB.set_xscale("log");  axB.set_yscale("log")
    axB.set_xlim(lo, hi);   axB.set_ylim(lo, hi)
    axB.set_xlabel("R1 @ 150 ms (pred)")
    axB.set_ylabel("R1 @ 30 ms ([pred])")

    axB.text(-0.15, 1.05, "(b)", transform=axB.transAxes)

    axB.legend(frameon=False, loc="upper left",fontsize=8)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
