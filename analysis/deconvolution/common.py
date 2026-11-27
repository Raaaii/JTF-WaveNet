"""Steps shared by the approach folders (fiddle, phase_only, rcrd, hf_ref). The numbered scripts there only call a function from here.

Approach keys: fiddle | phase_only | rcrd_complex | rcrd_phase, and the same with "_hf" (line width taken from the high-field spectrum).
Everything is written to new folders in <out_dir>/<key>/ (out_dir in config.json -> deconvolution).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/ (for lib/)
from lib.common import load_cfg, new_dir, sha256, user_path
from lib.deconvolution import (TINY, fiddle, hf_line_rate, integral, measure_peak, noise_level, phase_only, prepare_reference, rcrd, read_fids, to_spectrum, wrap,
                               write_fids)

GREY, BLUE = "0.55", (0.4, 0.6, 0.85)
LABEL = {"fiddle": "FIDDLE", "phase_only": "phase-only", "rcrd_complex": "RCRD complex", "rcrd_phase": "RCRD phase only"}
LABEL.update({k + "_hf": v + ", HF width" for k, v in list(LABEL.items())})
BASE_KEYS = ["fiddle", "phase_only", "rcrd_complex", "rcrd_phase"]
_HF = {}


def style(plt):
    plt.rcParams.update({"text.usetex": False, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "axes.titlesize": 8,
                         "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})


# ----------------------------------------------------------------------------- setup
def parser(doc: str, method: str):
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--config", default=None)
    if method == "hf_ref":
        ap.add_argument("--method", choices=BASE_KEYS, default="fiddle", help="which algorithm, with the line width from the high-field spectrum")
    if method == "rcrd":
        ap.add_argument("--variant", choices=["complex", "phase"], default="complex")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    return ap


def method_key(method: str, args) -> str:
    if method == "hf_ref":
        return args.method + "_hf"
    return f"rcrd_{args.variant}" if method == "rcrd" else method


def config(args) -> dict:
    return load_cfg("deconvolution", args.config)


def is_hf(key: str) -> bool:
    return key.endswith("_hf")


def mdir(cfg: dict, key: str) -> Path:
    return Path(cfg["out_dir"]) / key


def newest(folder: Path, pattern: str):
    found = sorted(folder.glob(pattern))
    return found[-1] if found else None


def hf_line(cfg: dict, fids_dir) -> dict:
    """Width of the reference singlet in hf.fid (cached)."""
    k = str(fids_dir)
    if k not in _HF:
        _, hf, axis = read_fids(Path(fids_dir) / cfg["hf_file"])
        _HF[k] = hf_line_rate(hf, axis, cfg["reference_peak"], cfg["hf_reference"]["window_half_width_ppm"])
    return _HF[k]


def resolve_lambda(cfg: dict, key: str):
    """lambda0 of RCRD: a number from config.json, or 'auto' = the newest choice of 0_select_lambda.py."""
    if not key.startswith("rcrd"):
        return None
    lam = cfg["methods"]["rcrd"]["lambda0"]
    if lam != "auto":
        return float(lam)
    sel = newest(mdir(cfg, key), "lambda_*/selected_lambda.json")
    if sel is None:
        raise SystemExit("lambda0 is 'auto': run 0_select_lambda.py first (or set a number in config.json)")
    return float(json.loads(sel.read_text())["lambda0"])


def make_reference(key, fid, axis, cfg, hf=None):
    return prepare_reference(fid, axis, cfg["reference_peak"], cfg["snr_min"], cfg["target_broadening_hz"], cfg["snr_warn"], cfg["misfit_warn"], cfg["edge_warn"],
                             hf["rate"] if (is_hf(key) and hf) else None)


def correct(key, fid, axis, cfg, lam=None, hf=None):
    """Correction of one FID. Returns (result dict, Reference). hf (from hf_line) is needed for the *_hf keys."""
    if is_hf(key) and hf is None:
        raise ValueError("HF width needed: pass hf=hf_line(...)")
    ref = make_reference(key, fid, axis, cfg, hf)
    base, p = key.removesuffix("_hf"), cfg["methods"]
    if base == "fiddle":
        return fiddle(fid, ref, **p["fiddle"]), ref
    if base == "phase_only":
        return phase_only(fid, ref, axis.t, **p["phase_only"]), ref
    q = p["rcrd"]
    return rcrd(fid, ref, axis.t, lam, q["kappa"], q["max_gain"], q["taper"], "complex" if base == "rcrd_complex" else "phase"), ref


def settings_of(key, cfg, lam):
    p = dict(cfg["methods"]["rcrd" if key.startswith("rcrd") else key.removesuffix("_hf")])
    if lam is not None:
        p["lambda0"] = lam
    return p


def run_for(cfg: dict, key: str, input_dir):
    """Newest run of 1_deconvolve.py of this approach on this input folder."""
    for run in sorted((mdir(cfg, key) / "runs").glob("*/"), reverse=True):
        s = run / "settings.json"
        if s.is_file() and Path(json.loads(s.read_text())["input_fids_dir"]).resolve() == Path(input_dir).resolve():
            return run
    raise SystemExit(f"no run of 1_deconvolve.py for {input_dir}; run it first" + (" with --sample 210" if "210" in str(input_dir) else ""))


def _finish(fig, plt, args, out=None, name=None, extra=None):
    if out is not None and not args.no_save:
        fig.savefig(out / name)
        for fn, text in (extra or {}).items():
            (out / fn).write_text(text)
        print(f"saved {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


# ----------------------------------------------------------------------------- step 1: correct every FID
def step1_deconvolve(method: str):
    ap = parser("Correct every FID. Writes the corrected FIDs (same layout as the input), report.csv and settings.json.", method)
    ap.add_argument("--sample", choices=["300", "210"], default="300", help="300 = 30 ms sample, 210 = 150 ms sample")
    ap.add_argument("--experiments", type=int, nargs=2, metavar=("FIRST", "LAST"), default=None)
    args = ap.parse_args()
    key, cfg = method_key(method, args), config(args)
    s210 = args.sample == "210"
    first, last = args.experiments or cfg["experiments_210" if s210 else "experiments"]
    fids_dir = Path(cfg["fids_dir_210" if s210 else "fids_dir"])
    lam = resolve_lambda(cfg, key)
    hf = hf_line(cfg, fids_dir) if is_hf(key) else None
    out = new_dir(mdir(cfg, key) / "runs")
    print(f"{LABEL[key]}: {fids_dir.name} -> {out}" + (f" (HF line width {hf['width_hz']:.2f} Hz)" if hf else ""))
    rows, dev, n_flag = [], [], 0
    for exp in range(first, last + 1):
        src = fids_dir / f"vd{exp}" / cfg["fid_name"]
        if not src.is_file():
            print(f"missing {src}")
            continue
        dic, data, axis = read_fids(src)
        corrected = np.empty_like(data)
        for i, fid in enumerate(data):
            res, ref = correct(key, fid, axis, cfg, lam, hf)
            corrected[i], dev = res["corrected"], res["deviations"]
            n_flag += bool(ref.flags)
            rows.append({"experiment": exp, "delay_index": i, "ref_ppm": round(float(axis.ppm_of(ref.params[2])), 5), "ref_width_hz": round(float(ref.params[3] / np.pi), 3),
                         "misfit": round(ref.misfit, 4), "snr0": round(ref.snr0, 1), "t_reliable_s": round(ref.n_reliable / axis.sw_hz, 4), "edge_leak": round(ref.edge_leak, 3),
                         "max_abs_C": round(float(np.abs(res["correction"]).max()), 3), "min_abs_C": round(float(np.abs(res["correction"]).min()), 3), "flags": "; ".join(ref.flags)})
        write_fids(out / "corrected_fids" / f"vd{exp}" / cfg["fid_name"], dic, corrected)
        print(f"  experiment {exp} done", flush=True)
    if not rows:
        raise SystemExit(f"no FIDs found in {fids_dir}")
    hf_file = fids_dir / cfg["hf_file"]
    if hf_file.is_file():
        shutil.copy2(hf_file, out / "corrected_fids" / cfg["hf_file"])
    with open(out / "report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "settings.json").write_text(json.dumps({
        "method": LABEL[key], "key": key, "input_fids_dir": str(fids_dir), "experiments": [first, last], "reference_peak": cfg["reference_peak"], "snr_min": cfg["snr_min"],
        "parameters": settings_of(key, cfg, lam), "deviations_from_textbook_form": dev, "n_fids": len(rows), "n_fids_with_reference_flags": n_flag, "hf_line": hf,
        "input_sha256": {f"vd{r['experiment']}": sha256(fids_dir / f"vd{r['experiment']}" / cfg["fid_name"]) for r in rows[::8]}}, indent=2))
    print(f"{len(rows)} FIDs corrected ({n_flag} with a flagged reference, see report.csv)")


# ----------------------------------------------------------------------------- step 2: one FID
def step2_plot_one(method: str):
    ap = parser("One FID in detail: reference, kernel, whole spectrum and two other peaks, before and after.", method)
    ap.add_argument("--experiment", type=int, default=300)
    ap.add_argument("--delay", type=int, default=0, help="relaxation delay index 0-7 (0 = full signal)")
    ap.add_argument("--tmax", type=float, default=0.6, help="time axis (s)")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    key, cfg = method_key(method, args), config(args)
    _, data, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{args.experiment}" / cfg["fid_name"])
    fid, t, ppm = data[args.delay], axis.t, axis.ppm
    res, ref = correct(key, fid, axis, cfg, resolve_lambda(cfg, key), hf_line(cfg, cfg["fids_dir"]) if is_hf(key) else None)
    c = res["correction"]
    before, after = to_spectrum(fid), to_spectrum(res["corrected"])
    sel, n = t <= args.tmax, max(ref.n_reliable, 2)
    fig, axs = plt.subplots(3, 2, figsize=(7.0, 7.4), layout="constrained")
    a = axs[0, 0]
    a.plot(t[sel], ref.measured.real[sel], color="k", lw=0.8, label="measured")
    a.plot(t[sel], ref.ideal.real[sel], color=BLUE, lw=1.4, label="ideal line")
    a.axvspan(ref.n_reliable / axis.sw_hz, args.tmax, color="0.93", lw=0)
    a.set(xlabel="time (s)", ylabel="reference FID (real)", title=f"(a) 7.06 ppm reference (misfit {100 * ref.misfit:.0f} %)")
    a.legend(frameon=False, loc="upper right")
    b = axs[0, 1]
    b.plot(t[:n], (np.abs(ref.measured) / np.maximum(np.abs(ref.ideal), TINY))[:n], color=BLUE, lw=1.2)
    b.axhline(1, color="0.7", lw=0.6)
    b.set(xlabel="time (s)", ylabel="|measured| / |ideal|", title="(b) distortion of the reference", ylim=(0, 2))
    b2 = b.twinx()
    b2.spines["right"].set_visible(True)
    b2.plot(t[:n], np.unwrap(np.angle(ref.measured * np.conj(ref.ideal)))[:n], color="k", lw=0.8, ls="--")
    b2.set_ylabel("phase difference (rad)")
    a = axs[1, 0]
    a.plot(t[sel], np.angle(c)[sel], color="k", lw=0.9)
    a.axvspan(ref.n_reliable / axis.sw_hz, args.tmax, color="0.93", lw=0)
    a.set(xlabel="time (s)", ylabel="phase of C (rad)", title=f"(c) kernel C(t): {LABEL[key]}")
    a2 = a.twinx()
    a2.spines["right"].set_visible(True)
    a2.plot(t[sel], np.abs(c)[sel], color=BLUE, lw=1.2)
    a2.set_ylabel("|C|")
    a = axs[1, 1]
    top = before.real.max()
    a.plot(ppm, before.real, color=GREY, lw=0.6, label="before")
    a.plot(ppm, after.real, color=BLUE, lw=0.6, label="after")
    a.set(xlim=(8.2, 0.9), ylim=(-0.1 * top, 0.3 * top), xlabel="chemical shift (ppm)", ylabel="intensity (real)", yticks=[], title="(d) whole spectrum, baseline zoom")
    a.legend(frameon=False, loc="upper center", ncol=2)
    for a, name, ttl in zip(axs[2], ("singlet_7p79", "alanine_doublet_1p47"), "ef"):
        pk = cfg["check_peaks"][name]
        c0, w = 0.5 * sum(pk["search_ppm"]), (0.12 if pk.get("doublet") else 0.06)
        v = (ppm >= c0 - w) & (ppm <= c0 + w)
        s = np.abs(before.real[v]).max()
        mb, ma = measure_peak(fid, axis, pk), measure_peak(res["corrected"], axis, pk)
        a.plot(ppm[v], before.real[v] / s, color=GREY, lw=1.0, label=f"before: misfit {100 * mb['misfit']:.0f} %")
        a.plot(ppm[v], after.real[v] / s, color=BLUE, lw=1.2, label=f"after: misfit {100 * ma['misfit']:.0f} %")
        a.set(xlim=(c0 + w, c0 - w), yticks=[], xlabel="chemical shift (ppm)", title=f"({ttl}) {name.replace('_', ' ')}; integral {100 * (ma['integral'] / mb['integral'] - 1):+.1f} %")
        a.legend(frameon=False, loc="upper left")
    out = new_dir(mdir(cfg, key), "plot_") if not args.no_save else None
    _finish(fig, plt, args, out, f"vd{args.experiment}_delay{args.delay}.svg")



# ----------------------------------------------------------------------------- step 3: check on peaks not used for the kernel
def _med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (np.median(x), np.percentile(x, 25), np.percentile(x, 75)) if len(x) else (np.nan,) * 3


def step3_check(method: str):
    ap = parser("Effect on peaks never used for the kernel: line shape, intensity, width, position, phase, noise.", method)
    ap.add_argument("--run", default=None, help="run folder of step 1 (default: the newest for the 30 ms sample)")
    ap.add_argument("--every", type=int, default=1, help="use every N-th experiment")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    key, cfg = method_key(method, args), config(args)
    run = user_path(args.run) if args.run else run_for(cfg, key, cfg["fids_dir"])
    first, last = cfg["experiments"]
    cal_hi, peaks = cfg["calibration_experiments"][1], cfg["check_peaks"]
    rows = []
    for exp in range(first, last + 1, args.every):
        p = run / "corrected_fids" / f"vd{exp}" / cfg["fid_name"]
        if not p.is_file():
            continue
        _, raw, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{exp}" / cfg["fid_name"])
        _, cor, _ = read_fids(p)
        for i in range(len(raw)):
            noise = noise_level(cor[i], axis, cfg["noise_region_ppm"]) / noise_level(raw[i], axis, cfg["noise_region_ppm"])
            for name, pk in peaks.items():
                b, a = measure_peak(raw[i], axis, pk), measure_peak(cor[i], axis, pk)
                rows.append({"experiment": exp, "delay_index": i, "split": "calibration" if exp <= cal_hi else "test", "peak": name, "misfit_before": b["misfit"], "misfit_after": a["misfit"],
                             "amp_change": a["amplitude"] / b["amplitude"] - 1, "integral_change": a["integral"] / b["integral"] - 1, "width_change_hz": a["width_hz"] - b["width_hz"],
                             "shift_hz": (a["ppm"] - b["ppm"]) * axis.obs_mhz, "phase_change_rad": wrap(a["phase"] - b["phase"]), "noise_gain": noise})
        print(f"  experiment {exp} done", flush=True)
    if not rows:
        raise SystemExit("no corrected FIDs found: run step 1 first")
    sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    lines = [f"{LABEL[key]}, reference 7.06 ppm singlet. Medians (25th to 75th percentile) over FIDs; integral change = corrected / raw - 1.", ""]
    for split in ("test", "calibration"):
        lines.append(f"--- {split} FIDs ---")
        for name in peaks:
            r = sel(split=split, peak=name)
            if r:
                g = lambda k: _med([x[k] for x in r])
                lines.append(f"{name}: n={len(r)}  misfit {100 * g('misfit_before')[0]:.1f} -> {100 * g('misfit_after')[0]:.1f} % (improved in {sum(x['misfit_after'] < x['misfit_before'] for x in r)}); "
                             f"amplitude {100 * g('amp_change')[0]:+.1f} %; integral {100 * g('integral_change')[0]:+.1f} % ({100 * g('integral_change')[1]:+.1f} to {100 * g('integral_change')[2]:+.1f}); "
                             f"width {g('width_change_hz')[0]:+.2f} Hz; shift {g('shift_hz')[0]:+.3f} Hz; phase {g('phase_change_rad')[0]:+.3f} rad")
        r = sel(split=split, peak=list(peaks)[0])
        lines.append(f"noise gain (corrected / raw, empty region): {_med([x['noise_gain'] for x in r])[0]:.2f}\n")
    lines.append("--- by relaxation delay (all FIDs): misfit before -> after, median integral change ---")
    for name in peaks:
        lines.append(name)
        for d in sorted({r["delay_index"] for r in rows}):
            r = sel(peak=name, delay_index=d)
            lines.append(f"  delay {d}: {100 * _med([x['misfit_before'] for x in r])[0]:5.1f} -> {100 * _med([x['misfit_after'] for x in r])[0]:5.1f} %   integral {100 * _med([x['integral_change'] for x in r])[0]:+6.1f} %")
    summary = "\n".join(lines)
    print(summary)

    names = list(peaks)
    fig, axs = plt.subplots(len(names), 2, figsize=(7.0, 2.3 * len(names) + 0.4), layout="constrained")
    rng = np.random.default_rng(0)
    for row, name in enumerate(names):
        r = sel(peak=name)
        bf, af, dl = (np.array([x[k] for x in r]) for k in ("misfit_before", "misfit_after", "delay_index"))
        a = axs[row, 0]
        sc = a.scatter(100 * bf, 100 * af, c=dl, cmap="viridis", s=8)
        top = 100 * max(bf.max(), af.max()) * 1.05
        a.plot([0, top], [0, top], color="0.6", lw=0.8)
        a.set(xlim=(0, top), ylim=(0, top), xlabel="misfit before (%)", ylabel="misfit after (%)", title=f"{name.replace('_', ' ')}: {int((af < bf).sum())} of {len(bf)} improved")
        a = axs[row, 1]
        ic = np.array([x["integral_change"] for x in r]) * 100
        a.scatter(dl + rng.uniform(-0.25, 0.25, len(dl)), ic, c=dl, cmap="viridis", s=6)
        for d in sorted(set(dl)):
            a.plot([d - 0.35, d + 0.35], [np.median(ic[dl == d])] * 2, color="k", lw=1.5)
        a.axhline(0, color="0.6", lw=0.6)
        lim = max(10.0, float(np.percentile(np.abs(ic), 98)) * 1.2)
        a.set(ylim=(-lim, lim), xlabel="relaxation delay index", ylabel="integral change (%)", title="integral change (median in black)")
    fig.colorbar(sc, ax=axs[:, 0], label="delay index", shrink=0.6)
    fig.suptitle(LABEL[key], fontsize=9)
    out = None
    if not args.no_save:
        out = new_dir(mdir(cfg, key), "check_")
        with open(out / "check.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows([{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    _finish(fig, plt, args, out, "check_other_peaks.svg", {"summary.txt": summary + "\n"})


# ----------------------------------------------------------------------------- step 4: R1 agreement of the two samples
def _fit_r1(times, pts):
    from scipy.optimize import curve_fit

    p = pts / pts[np.argmax(np.abs(pts))]
    try:
        popt, pcov = curve_fit(lambda t, r: np.exp(-r * t), times, p, p0=[1.0], bounds=(0, np.inf))
        return float(popt[0]), float(np.sqrt(pcov[0, 0]))
    except Exception:
        return np.nan, np.nan


def _agree(x, y):
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[ok], y[ok]
    return {"n": int(ok.sum()), "MAPE_%": 100 * float(np.mean(np.abs(y - x) / x)), "r_log": float(np.corrcoef(np.log10(x), np.log10(y))[0, 1]), "median_ratio": float(np.median(y / x))}


def step4_r1(method: str):
    import pandas as pd

    ap = parser("R1 of the 150 ms sample against the 30 ms sample (same molecules and fields), raw and corrected. Needs step 1 for both samples.", method)
    ap.add_argument("--every", type=int, default=1, help="use every N-th field")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    key, cfg = method_key(method, args), config(args)
    cmp = cfg["compare"]
    times = np.array(load_cfg("integration", args.config)["decay_times_s"])
    run = {"30 ms": run_for(cfg, key, cfg["fids_dir"]), "150 ms": run_for(cfg, key, cfg["fids_dir_210"])}
    first = {"30 ms": cfg["experiments"][0], "150 ms": cfg["experiments_210"][0]}
    src = {"30 ms": Path(cfg["fids_dir"]), "150 ms": Path(cfg["fids_dir_210"])}
    n_fields = cfg["experiments"][1] - cfg["experiments"][0] + 1
    rows = []
    for k in range(0, n_fields, args.every):
        for sample in ("30 ms", "150 ms"):
            exp = first[sample] + k
            p_raw, p_cor = src[sample] / f"vd{exp}" / cfg["fid_name"], run[sample] / "corrected_fids" / f"vd{exp}" / cfg["fid_name"]
            if not (p_raw.is_file() and p_cor.is_file()):
                continue
            _, raw, axis = read_fids(p_raw)
            _, cor, _ = read_fids(p_cor)
            for kind, fids in (("raw", raw), ("corrected", cor)):
                specs = [to_spectrum(f).real for f in fids]
                for name, win in cmp["windows"].items():
                    r1, err = _fit_r1(times, np.array([integral(s, axis.ppm, win, cmp["baseline_fraction"]) for s in specs]))
                    rows.append({"field_index": k, "sample": sample, "kind": kind, "window": name, "R1": r1, "R1_err": err})
        print(f"  field {k + 1}/{n_fields} done", flush=True)
    if not rows:
        raise SystemExit("nothing to compare: run step 1 for both samples")
    table = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4), layout="constrained")
    lo, hi = max(table["R1"][table["R1"] > 0].min() * 0.8, 1e-3), table["R1"].max() * 1.25
    stats = {}
    for a, kind in zip(axs, ("raw", "corrected")):
        w = table[table.kind == kind].pivot_table(index=["field_index", "window"], columns="sample", values="R1").dropna()
        x, y = w["150 ms"].to_numpy(), w["30 ms"].to_numpy()
        s = stats[kind] = _agree(x, y)
        xx = np.logspace(np.log10(lo), np.log10(hi), 100)
        a.plot(xx, xx, "k-", lw=1)
        a.fill_between(xx, xx * (1 - s["MAPE_%"] / 100), xx * (1 + s["MAPE_%"] / 100), color=BLUE, alpha=0.2)
        a.plot(x, y, "o", ms=3, color=BLUE, alpha=0.8, mec="k", mew=0.2)
        a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel=f"R1, 150 ms sample ({kind})", ylabel=f"R1, 30 ms sample ({kind})",
              title=f"{kind}: MAPE {s['MAPE_%']:.0f} %, r(log) {s['r_log']:.2f}")
    lines = [f"{LABEL[key]}: agreement of R1 between the 150 ms and the 30 ms sample (consistency, not the true R1)", "",
             f"{'':>10} {'pairs':>6} {'MAPE %':>7} {'r (log R1)':>11} {'median 30/150':>14}"]
    lines += [f"{k:>10} {s['n']:>6} {s['MAPE_%']:>7.1f} {s['r_log']:>11.3f} {s['median_ratio']:>14.3f}" for k, s in stats.items()]
    lines += ["", f"{'window':>30} {'raw ratio':>10} {'raw r':>7} {'corr ratio':>11} {'corr r':>7}   (median R1 ratio 30/150 ms, log-log correlation over fields)"]
    for wname in cmp["windows"]:
        cells = []
        for kind in ("raw", "corrected"):
            w = table[(table.kind == kind) & (table.window == wname)].pivot_table(index="field_index", columns="sample", values="R1").dropna()
            w = w[(w > 0).all(axis=1)]
            cells += [float(np.median(w["30 ms"] / w["150 ms"])) if len(w) else np.nan, float(np.corrcoef(np.log10(w["150 ms"]), np.log10(w["30 ms"]))[0, 1]) if len(w) > 2 else np.nan]
        lines.append(f"{wname:>30} {cells[0]:>10.2f} {cells[1]:>7.2f} {cells[2]:>11.2f} {cells[3]:>7.2f}")
    summary = "\n".join(lines)
    print(summary)
    out = None
    if not args.no_save:
        out = new_dir(mdir(cfg, key), "r1_")
        table.to_csv(out / "r1_table.csv", index=False)
    _finish(fig, plt, args, out, "r1_agreement.svg", {"summary.txt": summary + "\n"})


# ----------------------------------------------------------------------------- step 0 (RCRD): choose lambda0 on the calibration FIDs
def step0_select_lambda(method: str = "rcrd"):
    ap = parser("Choose lambda0 of RCRD on the calibration FIDs only (never the test FIDs): smallest median misfit of the selection peaks "
                "among the lambda0 whose median |integral change| is within intensity_tolerance.", method)
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    key, cfg = method_key(method, args), config(args)
    if not key.startswith("rcrd"):
        raise SystemExit("step 0 is for RCRD only: use --method rcrd_complex or rcrd_phase")
    q = cfg["methods"]["rcrd"]
    hf = hf_line(cfg, cfg["fids_dir"]) if is_hf(key) else None
    grid, tol, mode = q["lambda_grid"], cfg["intensity_tolerance"], ("complex" if key.startswith("rcrd_complex") else "phase")
    sel_peaks = {n: cfg["check_peaks"][n] for n in cfg["selection_peaks"]}
    lo, hi = cfg["calibration_experiments"]
    mis, dI, mis_raw = {g: [] for g in grid}, {g: [] for g in grid}, []
    for exp in range(lo, hi + 1):
        _, data, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{exp}" / cfg["fid_name"])
        for fid in data:
            ref = make_reference(key, fid, axis, cfg, hf)
            before = {n: measure_peak(fid, axis, pk) for n, pk in sel_peaks.items()}
            mis_raw += [b["misfit"] for b in before.values()]
            for g in grid:
                cor = rcrd(fid, ref, axis.t, g, q["kappa"], q["max_gain"], q["taper"], mode)["corrected"]
                for n, pk in sel_peaks.items():
                    a = measure_peak(cor, axis, pk)
                    mis[g].append(a["misfit"])
                    dI[g].append(abs(a["integral"] / before[n]["integral"] - 1))
        print(f"  experiment {exp} done", flush=True)
    table = [(g, float(np.median(mis[g])), float(np.median(dI[g]))) for g in grid]
    ok = [r for r in table if r[2] <= tol]
    chosen = min(ok, key=lambda r: r[1]) if ok else min(table, key=lambda r: r[2])
    note = "" if ok else f"no lambda0 kept the median integral change below {100 * tol:.0f} %: the smallest change was taken"
    print(f"{'lambda0':>9} {'median misfit %':>16} {'median |integral change| %':>27}   (no correction: {100 * np.median(mis_raw):.1f} %)")
    for g, a, b in table:
        print(f"{g:>9g} {100 * a:>16.1f} {100 * b:>27.1f} {'  <- chosen' if g == chosen[0] else ''}")
    print(note)
    fig, ax = plt.subplots(figsize=(4.2, 3.0), layout="constrained")
    xs = np.array([g if g > 0 else min(x for x in grid if x > 0) / 3 for g in grid])
    ax.plot(xs, [100 * r[1] for r in table], "o-", color=BLUE, label="misfit of the check peaks")
    ax.axhline(100 * np.median(mis_raw), color=GREY, lw=0.8, ls="--", label="no correction")
    ax.set(xscale="log", xlabel="lambda0 (leftmost point = 0)", ylabel="median misfit (%)", title=f"{LABEL[key]}: choice of lambda0")
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(xs, [100 * r[2] for r in table], "s-", color="k", ms=3, lw=0.8)
    ax2.axhline(100 * tol, color="k", lw=0.5, ls=":")
    ax2.set_ylabel("median |integral change| (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    out = None
    if not args.no_save:
        out = new_dir(mdir(cfg, key), "lambda_")
    sel = {"variant": mode, "lambda0": chosen[0], "rule": f"smallest median misfit with median |integral change| <= {tol}", "note": note, "calibration_experiments": [lo, hi],
           "selection_peaks": list(sel_peaks), "median_misfit_without_correction": float(np.median(mis_raw)),
           "sweep": [{"lambda0": g, "median_misfit": a, "median_abs_integral_change": b} for g, a, b in table]}
    _finish(fig, plt, args, out, "lambda_sweep.svg", {"selected_lambda.json": json.dumps(sel, indent=2)})
