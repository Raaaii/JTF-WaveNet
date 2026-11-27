"""Reference deconvolution: the numerics (no plotting, no file output except write_fids).

Idea: cut one reference peak out of the spectrum -> r_meas(t); fit an ideal line to it -> r_ideal(t);
the kernel h = r_meas / r_ideal is what the vibration did to that peak; correct the whole FID with it.
Times in s, frequencies in Hz, ppm = carrier + Hz / spectrometer MHz.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TINY = 1e-300


# ----------------------------------------------------------------------------- reading, transforms
@dataclass
class Axis:
    n: int
    sw_hz: float
    obs_mhz: float
    carrier_ppm: float

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / self.sw_hz

    @property
    def hz(self) -> np.ndarray:
        return np.fft.fftshift(np.fft.fftfreq(self.n, 1.0 / self.sw_hz))

    @property
    def ppm(self) -> np.ndarray:
        return self.ppm_of(self.hz)

    def ppm_of(self, hz):
        return self.carrier_ppm + np.asarray(hz) / self.obs_mhz


def read_fids(path):
    """NMRPipe FID file -> (header, complex array [delay, point], Axis)."""
    import nmrglue as ng

    dic, data = ng.pipe.read(str(path))
    data = np.atleast_2d(data)
    return dic, data, Axis(data.shape[1], float(dic["FDF2SW"]), float(dic["FDF2OBS"]), float(dic["FDF2CAR"]))


def write_fids(path, dic, data) -> None:
    import nmrglue as ng

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ng.pipe.write(str(path), dic, data.astype("complex64"), overwrite=False)


def to_spectrum(fid: np.ndarray) -> np.ndarray:
    f = np.array(fid, dtype=complex)
    f[0] *= 0.5
    return np.fft.fftshift(np.fft.fft(f))


def to_fid(spectrum: np.ndarray) -> np.ndarray:
    f = np.fft.ifft(np.fft.ifftshift(spectrum))
    f[0] *= 2.0
    return f


def peak_window(fid, axis: Axis, search_ppm, half_width_ppm: float) -> np.ndarray:
    """Window around the largest peak in `search_ppm` (it moves a little from FID to FID)."""
    lo, hi = sorted(search_ppm)
    search = (axis.ppm >= lo) & (axis.ppm <= hi)
    if not search.any():
        raise ValueError(f"no points in {search_ppm} ppm")
    centre = axis.ppm[int(np.argmax(np.where(search, np.abs(to_spectrum(fid)), 0.0)))]
    return np.abs(axis.ppm - centre) <= half_width_ppm


def cut_out(fid, mask) -> np.ndarray:
    """The part of the FID that belongs to the spectral window `mask`."""
    return to_fid(np.where(mask, to_spectrum(fid), 0.0))


# ----------------------------------------------------------------------------- the ideal line
def line(p, t) -> np.ndarray:
    """amplitude * exp(i(2 pi f t + phase)) * exp(-rate t); a fifth parameter J (Hz) makes it a doublet."""
    a, ph, f, rate = p[:4]
    out = a * np.exp(1j * (2 * np.pi * f * t + ph)) * np.exp(-rate * t)
    return out * np.cos(np.pi * p[4] * t) if len(p) > 4 else out


def envelope(p, t) -> np.ndarray:
    return np.abs(p[0]) * np.exp(-p[3] * t)


def fit_ideal_line(fid, axis: Axis, mask, doublet: bool = False, fixed_rate: float | None = None):
    """Fit the ideal line to the cut-out peak. fixed_rate (1/s) keeps the decay rate fixed (e.g. from the high-field spectrum).
    Returns (parameters, measured cut-out, fitted cut-out, relative misfit)."""
    from scipy.optimize import least_squares

    t = axis.t
    measured = cut_out(fid, mask)
    k = int(np.argmax(np.abs(np.where(mask, to_spectrum(fid), 0.0))))
    start = [np.abs(measured[:20]).mean(), float(np.angle(measured[:20].mean())), float(axis.hz[k]), 3.0] + ([7.0] if doublet else [])
    if fixed_rate is not None:
        start = start[:3] + start[4:]
    full = lambda q: np.insert(q, 3, fixed_rate) if fixed_rate is not None else q

    def residual(q):
        e = cut_out(line(full(q), t), mask) - measured
        return np.r_[e.real, e.imag]

    scale = [abs(start[0]), 1.0, 1.0] + ([] if fixed_rate is not None else [1.0]) + ([1.0] if doublet else [])
    p = full(least_squares(residual, start, x_scale=scale).x)
    ideal = cut_out(line(p, t), mask)
    return p, measured, ideal, float(np.linalg.norm(ideal - measured) / np.linalg.norm(measured))


# ----------------------------------------------------------------------------- the reference of one FID
@dataclass
class Reference:
    mask: np.ndarray
    params: np.ndarray          # amplitude, phase, frequency (Hz), decay rate (1/s) [, J]
    measured: np.ndarray        # r_meas(t)
    ideal: np.ndarray           # r_ideal(t)
    amplitude: np.ndarray       # |A| exp(-rate t)
    sigma: float                # noise of the cut-out
    weight: np.ndarray          # reliability w(t) in [0, 1]
    n_reliable: int             # points where the line is above snr_min * sigma
    misfit: float
    snr0: float
    edge_leak: float
    flags: list[str] = field(default_factory=list)   # why the reference may be unreliable


def prepare_reference(fid, axis: Axis, ref_cfg: dict, snr_min=5.0, target_broadening_hz=0.0, snr_warn=20.0, misfit_warn=0.3, edge_warn=0.1,
                      fixed_rate: float | None = None) -> Reference:
    t = axis.t
    mask = peak_window(fid, axis, ref_cfg["search_ppm"], ref_cfg["half_width_ppm"])
    params, measured, ideal, misfit = fit_ideal_line(fid, axis, mask, ref_cfg.get("doublet", False), fixed_rate)
    if target_broadening_hz:
        p = np.array(params, dtype=float)
        p[3] += np.pi * target_broadening_hz
        ideal = cut_out(line(p, t), mask)
    amp = envelope(params, t)
    quiet = amp < 0.01 * amp.max()
    if quiet.sum() < 50:
        quiet = np.arange(len(t)) > 0.9 * len(t)
    sigma = float(np.sqrt(np.mean(np.abs(measured[quiet]) ** 2)))
    floor = snr_min * sigma
    weight = amp**2 / (amp**2 + floor**2)
    reliable = np.nonzero(amp >= floor)[0]
    n_rel = int(reliable[-1]) + 1 if len(reliable) else 0
    spec = np.abs(to_spectrum(fid))[mask]
    k = max(int(0.05 * len(spec)), 2)
    edge = float(max(spec[:k].max(), spec[-k:].max()) / spec.max())
    snr0 = float(amp[0] / sigma)
    flags = []
    if n_rel < 50:
        flags.append(f"reference above {snr_min:g} x noise for only {n_rel} points")
    if snr0 < snr_warn:
        flags.append(f"low SNR ({snr0:.0f})")
    if misfit > misfit_warn:
        flags.append(f"ideal line fits badly (misfit {100 * misfit:.0f} %)")
    if edge > edge_warn:
        flags.append(f"window edge at {100 * edge:.0f} % of the peak")
    return Reference(mask, np.asarray(params), measured, ideal, amp, sigma, weight, n_rel, float(misfit), snr0, edge, flags)


def hf_line_rate(hf_fids, axis: Axis, ref_cfg: dict, half_width_ppm: float) -> dict:
    """Width of the reference singlet in the high-field FIDs (median over rows); only the width is used, never position, amplitude or phase."""
    rates, ppms, misfits = [], [], []
    for f in np.atleast_2d(hf_fids):
        p, _, _, mis = fit_ideal_line(f, axis, peak_window(f, axis, ref_cfg["search_ppm"], half_width_ppm))
        rates.append(p[3])
        ppms.append(float(axis.ppm_of(p[2])))
        misfits.append(mis)
    r = float(np.median(rates))
    return {"rate": r, "width_hz": r / np.pi, "width_hz_min": float(min(rates) / np.pi), "width_hz_max": float(max(rates) / np.pi), "ppm": float(np.median(ppms)),
            "misfit_median": float(np.median(misfits)), "n_rows": len(rates), "window_half_width_ppm": half_width_ppm}


# ----------------------------------------------------------------------------- the algorithms: each returns {"corrected", "correction", "deviations", ...}
def _taper(c, w, on):
    return 1.0 + w * (c - 1.0) if on else c        # fade to "no correction" where the reference is in the noise (not in the textbook forms)


def _cap_gain(c, g_max):
    if not g_max:
        return c
    return c * np.minimum(1.0, g_max / np.maximum(np.abs(c), TINY))


def fiddle(fid, ref: Reference, floor_fraction=0.02, max_gain=5.0, taper=True) -> dict:
    """C = r_ideal / r_meas. Floor on |r_meas|, gain cap and taper are additions to the textbook form."""
    meas = ref.measured
    mag = np.abs(meas)
    floor = floor_fraction * mag.max()
    safe = np.where(mag < floor, floor * np.exp(1j * np.angle(meas)), meas) if floor > 0 else meas
    c = _taper(_cap_gain(ref.ideal / np.where(np.abs(safe) > TINY, safe, TINY), max_gain), ref.weight, taper)
    dev = [f"|r_meas| floored at {floor_fraction:g} x max" if floor_fraction else None, f"|C| <= {max_gain:g}" if max_gain else None,
           "faded to 1 where the reference is in the noise" if taper else None]
    return {"corrected": fid * c, "correction": c, "deviations": [d for d in dev if d]}


def phase_only(fid, ref: Reference, t, smoothing=None, remove_constant=True, remove_linear=True, taper=True) -> dict:
    """Only the phase difference of reference and ideal line is removed (spline-smoothed over the reliable region); |C| = 1."""
    from scipy.interpolate import make_smoothing_spline

    n = ref.n_reliable
    if n < 20:
        z = np.zeros(len(t))
        return {"corrected": fid.copy(), "correction": np.ones(len(t), complex), "phase": z, "freq_hz": z, "valid": False,
                "deviations": ["reference too short: nothing applied"]}
    raw = np.unwrap(np.angle(ref.measured[:n] * np.conj(ref.ideal[:n])))
    snr2 = (ref.amplitude[:n] / ref.sigma) ** 2
    wts = np.maximum(snr2 / snr2.max(), 1e-3)
    try:
        spline = make_smoothing_spline(t[:n], raw, w=wts, lam=smoothing)
    except (ValueError, np.linalg.LinAlgError):
        spline = make_smoothing_spline(t[:n], raw, w=wts, lam=1e-6)
    phi = spline(t[:n])
    if remove_linear:
        phi = phi - np.polyval(np.polyfit(t[:n], phi, 1, w=np.sqrt(wts)), t[:n])
    elif remove_constant:
        phi = phi - np.average(phi, weights=wts)
    full = np.r_[phi, np.full(len(t) - n, phi[-1])]
    if taper:
        full = full * ref.weight
    c = np.exp(-1j * full)
    return {"corrected": fid * c, "correction": c, "phase": full, "freq_hz": np.gradient(full, t) / (2 * np.pi), "valid": True,
            "deviations": ["phase held after the reliable region and faded to 0"] if taper else []}


def rcrd(fid, ref: Reference, t, lam0=0.01, kappa=1.0, max_gain=5.0, taper=True, mode="complex") -> dict:
    """Regularised complex reference deconvolution: h = r_meas / r_ideal, C = conj(h) / (|h|^2 + lambda(t)),
    lambda(t) = lam0 + kappa sigma^2 / amplitude^2. mode "phase" applies only the phase of C. lam0 is chosen on calibration FIDs."""
    h = ref.measured * np.conj(ref.ideal) / np.maximum(np.abs(ref.ideal) ** 2, TINY)
    lam = np.minimum(lam0 + kappa * ref.sigma**2 / np.maximum(ref.amplitude, TINY) ** 2, 1e12)
    c_lam = np.conj(h) / (np.abs(h) ** 2 + lam)
    if mode == "phase":
        c = np.exp(1j * np.angle(c_lam) * (ref.weight if taper else 1.0))
    elif mode == "complex":
        c = _taper(_cap_gain(c_lam, max_gain), ref.weight, taper)
    else:
        raise ValueError("mode must be 'complex' or 'phase'")
    dev = [f"|C| <= {max_gain:g}" if (max_gain and mode == "complex") else "", "faded to 1 where the reference is in the noise" if taper else ""]
    return {"corrected": fid * c, "correction": c, "h": h, "lambda": lam, "deviations": [d for d in dev if d]}


# ----------------------------------------------------------------------------- measuring a peak
def integral(spectrum_real, ppm, window, fraction=0.1) -> float:
    """Area of a window after subtracting a straight baseline through `fraction` of the window at each end."""
    sel = (ppm >= window[0]) & (ppm <= window[1])
    x, y = ppm[sel], spectrum_real[sel]
    n = max(int(fraction * len(x)), 3)
    base = np.polyval(np.polyfit(np.r_[x[:n], x[-n:]], np.r_[y[:n], y[-n:]], 1), x)
    return float(np.sum(y - base))


def measure_peak(fid, axis: Axis, peak: dict) -> dict:
    """Ideal-line fit (amplitude, ppm, width, phase, misfit) and integral of one peak."""
    mask = peak_window(fid, axis, peak["search_ppm"], peak["half_width_ppm"])
    p, _, _, misfit = fit_ideal_line(fid, axis, mask, peak.get("doublet", False))
    lo, hi = axis.ppm[mask].min(), axis.ppm[mask].max()
    return {"amplitude": abs(float(p[0])), "ppm": float(axis.ppm_of(p[2])), "width_hz": float(p[3] / np.pi), "phase": float(p[1]), "misfit": float(misfit),
            "integral": integral(to_spectrum(fid).real, axis.ppm, (lo, hi))}


def noise_level(fid, axis: Axis, region_ppm) -> float:
    m = (axis.ppm >= min(region_ppm)) & (axis.ppm <= max(region_ppm))
    return float(np.std(to_spectrum(fid).real[m]))


def wrap(x: float) -> float:
    return float((x + np.pi) % (2 * np.pi) - np.pi)
