#!/usr/bin/env python3
import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from math import ceil

# ===================== CONFIG =====================
PANEL_FOLDERS = {
    "Alanine (H-β)": "pred_ala",
    "Histidine (H-β)": "pred_try",
}

GRID_COLS = 6
LOG_X = False

# --- Matplotlib look & feel: small, SI-style ---
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.labelsize"] = 7
plt.rcParams["xtick.labelsize"] = 6
plt.rcParams["ytick.labelsize"] = 6
plt.rcParams["legend.fontsize"] = 5
plt.rcParams["axes.titlesize"] = 7
plt.rcParams["svg.fonttype"] = "none"

PASTELS = [
    (0.40, 0.75, 0.40),
    (0.60, 0.40, 0.85),
    (0.40, 0.60, 0.85),
    (0.85, 0.55, 0.40),
    (0.75, 0.40, 0.55),
    (0.60, 0.60, 0.30),
]

FIELD_RE = re.compile(r"_T([0-9]+(?:\.[0-9]+)?)T\.csv$", re.IGNORECASE)


# ===================== HELPERS =====================
def parse_number(s):
    """Return float or complex from a string like '1.2' or '(1.2+0.0j)'."""
    s = s.strip().strip('"').strip("'")
    if not s:
        raise ValueError("empty token")
    try:
        return float(s)
    except ValueError:
        pass
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    return complex(s)


def read_decay_csv(path):
    """
    Read two-column CSV (time, amplitude).
    Amplitude may be complex; we use |amplitude|.
    Returns (t_sorted, y_sorted_normalized).
    """
    t_vals, a_vals = [], []
    with open(path, "r") as fh:
        for i, line in enumerate(fh):
            raw = line.strip()
            if not raw:
                continue
            # skip header
            if i == 0 and ("time" in raw.lower() or "delay" in raw.lower()):
                continue

            parts = re.split(r"[,\s;]+", raw)
            parts = [p for p in parts if p]
            if len(parts) < 2:
                continue

            try:
                t = parse_number(parts[0]).real
                a = parse_number(parts[1])
            except Exception:
                continue

            t_vals.append(t)
            a_vals.append(abs(a))

    if not t_vals:
        raise ValueError(f"No numeric rows parsed from {path}")

    t = np.asarray(t_vals, dtype=float)
    a = np.asarray(a_vals, dtype=float)

    # sort by time
    order = np.argsort(t)
    t = t[order]
    a = a[order]

    # normalize
    maxv = np.nanmax(np.abs(a))
    if np.isfinite(maxv) and maxv > 0:
        a = a / maxv

    return t, a


def list_field_files(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    out = []
    for f in files:
        m = FIELD_RE.search(os.path.basename(f))
        if not m:
            continue
        try:
            field = float(m.group(1))
        except Exception:
            continue
        out.append((field, f))
    return sorted(out, key=lambda x: x[0])


def exp_decay(t, r1, a=1.0):
    return a * np.exp(-r1 * t)


def fit_r1(t, y):
    mask = np.isfinite(t) & np.isfinite(y) & (y > 0)
    if mask.sum() < 3:
        return np.nan, np.nan
    t_fit, y_fit = t[mask], y[mask]
    try:
        r1_guess = max(1e-6, -np.polyfit(t_fit, np.log(y_fit + 1e-12), 1)[0])
    except Exception:
        r1_guess = 1.0
    try:
        popt, _ = curve_fit(
            lambda tt, r1, a: exp_decay(tt, r1, a),
            t_fit,
            y_fit,
            p0=(r1_guess, 1.0),
            maxfev=10000,
        )
        return popt[0], popt[1]
    except Exception:
        return np.nan, np.nan


# ===================== PLOTTING =====================
def plot_one_molecule(title, folder):
    field_files = list_field_files(folder)
    if not field_files:
        print(f"[WARN] No field files found in {folder}/")
        return

    n = len(field_files)
    cols = GRID_COLS
    rows = ceil(n / cols)

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(7, 7.0),  
    )

    axes = np.atleast_1d(axes).ravel()

    from matplotlib.lines import Line2D

    for i, (field, path) in enumerate(field_files):
        ax = axes[i]
        color = PASTELS[i % len(PASTELS)]

        try:
            t, y = read_decay_csv(path)
        except Exception as e:
            ax.text(0.5, 0.5, os.path.basename(path) + f"\n{e}",
                    ha="center", va="center", transform=ax.transAxes, fontsize=6)
            ax.axis("off")
            continue

        r1, a0 = fit_r1(t, y)
        tt = np.linspace(t.min(), t.max(), 200)
        if np.isfinite(r1) and np.isfinite(a0):
            yy = exp_decay(tt, r1, a0)
        else:
            yy = np.zeros_like(tt)

        ax.scatter(t, y, s=5, color=color, edgecolor="k", linewidth=0.2)
        ax.plot(tt, yy, color=color, lw=0.7)

        if LOG_X and np.nanmin(t) > 0:
            ax.set_xscale("log")

        row_i, col_i = divmod(i, cols)

        # x labels only bottom row
        if row_i == rows - 1:
            ax.set_xlabel("Time (s)", fontsize=7)
        else:
            ax.set_xticklabels([])

        # y ticks only first column
        if col_i != 0:
            ax.set_yticklabels([])

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # --- tiny two-line legend: B0 line, R1 line ---
        if np.isfinite(r1):
            text = rf"B$_0$ = {field:.3f} T" + "\n" + rf"R$_1$ = {r1:.2f} s$^{{-1}}$"
        else:
            text = rf"B$_0$ = {field:.3f} T" + "\n" + r"R$_1$ = n/a"

        handle = Line2D(
            [0], [0],
            marker="o", markersize=2.5,
            linestyle="-", linewidth=0.7,
            color=color,
        )

        from matplotlib.lines import Line2D

        # Invisible handle (no marker, no line)
        dummy = Line2D([], [], linestyle='none')

        leg = ax.legend(
            [dummy],        # 1 invisible handle
            [text],         # your two-line text
            loc="upper right",
            frameon=False,
            fontsize=8,
            handlelength=0,     # no space for a line
            handletextpad=0.2,
            borderaxespad=0.05,
        )


    # hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    # single global y label
    fig.supylabel("Normalized intensity", x=0.02, fontsize=8)

    # make it DENSE
    fig.subplots_adjust(
        left=0.08,
        right=0.99,
        top=0.98,
        bottom=0.08,
        hspace=0.050,   # tight vertically
        wspace=0.15,   # tight horizontally
    )

    plt.show()


def main():
    for name, folder in PANEL_FOLDERS.items():
        plot_one_molecule(name, folder)


if __name__ == "__main__":
    main()
