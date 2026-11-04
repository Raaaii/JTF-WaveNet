"""Shared helpers for ALL analysis scripts (synthetic and experimental): config, paths, run folders, FT helpers."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

ANALYSIS = Path(__file__).resolve().parents[1]
REPO_ROOT = ANALYSIS.parent
CONFIG = ANALYSIS / "config.json"


# ---------------------------------------------------------------------------
# Config: ONE file (analysis/config.json), one section per stage
# ---------------------------------------------------------------------------
def _paths(all_cfg: dict) -> dict[str, Path]:
    return {k: (ANALYSIS / v).resolve() for k, v in all_cfg.get("paths", {}).items()}


def data_dir() -> Path:
    return _paths(json.loads(CONFIG.read_text()))["data"]


def load_cfg(section: str, path: str | Path | None = None) -> dict:
    """
    Section `section` ('synthetic', 'processing', 'integration', 'fitting') of analysis/config.json.
    Values like "{data}/synthetic/spectra" are resolved with the names in "paths" and returned as Path objects.
    """
    all_cfg = json.loads(Path(path or CONFIG).read_text())
    names = _paths(all_cfg)
    cfg = dict(all_cfg[section])
    for key, val in list(cfg.items()):
        if isinstance(val, str):
            m = re.match(r"^\{(\w+)\}(.*)$", val)
            if m:
                cfg[key] = (names[m.group(1)] / m.group(2).lstrip("/")).resolve()
    return cfg


def user_path(p: str | Path) -> Path:
    """
    A path given on the command line. Relative paths are looked up from the current folder first, then
    from the repository root, so  data/experimental/...  and  outputs/...  work from anywhere.
    """
    p = Path(p).expanduser()
    if p.is_absolute():
        return p.resolve()
    for base in (Path.cwd(), REPO_ROOT):
        candidate = (base / p).resolve()
        if candidate.exists():
            return candidate
    return (Path.cwd() / p).resolve()      # does not exist: the caller reports it


# ---------------------------------------------------------------------------
# Run folders: every generate / fit / plot invocation gets a NEW timestamped folder, nothing is overwritten,
# and nothing is ever written under data/.
# ---------------------------------------------------------------------------
def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def new_dir(parent: Path, prefix: str = "") -> Path:
    """Create <parent>/<prefix><timestamp>. Never reuses a folder and never writes under data/."""
    parent = Path(parent).resolve()
    shipped = data_dir()
    if shipped == parent or shipped in parent.parents:
        raise SystemExit(f"Refusing to write into the shipped data folder: {parent}")
    base = f"{prefix}{timestamp()}"
    path, i = parent / base, 1
    while path.exists():
        path = parent / f"{base}_{i}"
        i += 1
    path.mkdir(parents=True)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Synthetic analysis
# ---------------------------------------------------------------------------
def sw_hz_from_ppm(cfg: dict, sw_ppm: float | None = None) -> float:
    sw_ppm = cfg["sw_ppm"] if sw_ppm is None else sw_ppm
    return cfg["field_t"] * cfg["gamma_h"] * sw_ppm


def numeric_subfolders(base: Path) -> list[Path]:
    """Spectrum folders are named '1.0', '2.0', ... as written by 1_generate.py."""
    return sorted(
        (p for p in Path(base).iterdir() if p.is_dir() and p.name.replace(".", "", 1).isdigit()),
        key=lambda p: float(p.name),
    )


def resolve_run(cfg: dict, run: str | Path | None) -> Path:
    """The synthetic run folder to work on: --run, or the newest folder in runs_dir."""
    if run:
        path = user_path(run)
    else:
        runs = sorted(p for p in Path(cfg["runs_dir"]).glob("*") if (p / "spectra").is_dir())
        if not runs:
            raise SystemExit(f"No runs found in {cfg['runs_dir']}. Run 1_generate.py first.")
        path = runs[-1]
    if not (path / "spectra").is_dir():
        raise SystemExit(f"{path} is not a run folder (no 'spectra/' inside).")
    reference = Path(cfg["data_dir"]).resolve()
    if reference == path / "spectra" or reference in path.parents:
        raise SystemExit(f"{path} is the shipped reference data; refusing to write into it.")
    print(f"[RUN] {path}")
    return path


# ---------------------------------------------------------------------------
# Experimental analysis: fields, ppm axis, spectra
# ---------------------------------------------------------------------------
def read_fields(path: Path) -> dict[int, float]:
    """fields.txt: '<experiment number> <field in T>' per line."""
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[int(parts[0])] = float(parts[1])
    return out


def load_ppm_axis(cfg: dict) -> np.ndarray:
    """ppm scale as stored by NMRPipe, doubled in length for the zero-padded FT."""
    import nmrglue as ng

    points = int(cfg["points"])
    dic, data = ng.pipe.read(str(cfg["ppm_reference"]))
    data = data[0, :points] if data.ndim > 1 else data[:points]
    ppm = ng.pipe.make_uc(dic, data).ppm_scale()
    return np.linspace(ppm[0], ppm[-1], 2 * len(ppm))


def make_ft(inp: np.ndarray, cfg: dict, decay: float = 1.0) -> np.ndarray:
    """Time-domain RI (points, 2) -> exp-windowed, zero-padded, fftshifted spectrum (the 'shuttled' / raw spectrum)."""
    points = int(cfg["points"])
    sig = inp[:points, 0] + 1j * inp[:points, 1]
    times = np.linspace(0.0, cfg["acq_time_s"], points)
    padded = np.pad(sig * np.exp(-decay * times), (0, points), mode="constant")
    padded[0] /= 2
    return np.fft.fftshift(np.fft.fft(padded))


def make_ft_pt(spec_in: np.ndarray, cfg: dict, is_shifted: bool = True, decay: float = 0.0) -> np.ndarray:
    """Model output (frequency-domain RI (points, 2)) -> zero-padded spectrum on the same 2x ppm grid.

    decay=0 (integration) applies no window; the figure uses decay=1 like the shuttled spectrum.
    """
    points = int(cfg["points"])
    spec = spec_in[:points, 0] + 1j * spec_in[:points, 1]
    if is_shifted:
        spec = np.fft.ifftshift(spec)
    time = np.fft.ifft(spec)
    times = np.linspace(0.0, cfg["acq_time_s"], len(time))
    return np.fft.fftshift(np.fft.fft(np.pad(time * np.exp(-decay * times), (0, len(time)), mode="constant")))


def find_array(directory: Path, kind: str, experiment: int, index: int, delay_ms: list[int] | None = None) -> Path | None:
    """
    Locate <kind>_vd<experiment>_... .npy for delay number `index`. Supports both file namings:
      old:      pred_vd300_idx0.npy
      package:  pred_vd300_delay0003ms.npy   (delay_ms = the delay list of 2_predict.py, in order)
    """
    p = Path(directory) / f"{kind}_vd{experiment}_idx{index}.npy"
    if p.exists():
        return p
    if delay_ms is not None and index < len(delay_ms):
        p = Path(directory) / f"{kind}_vd{experiment}_delay{delay_ms[index]:04d}ms.npy"
        if p.exists():
            return p
    return None


def predict_delay_tags(cfg: dict | None = None) -> list[int] | None:
    """Delay tags (ms) used in the file names written by experimental/2_predict.py (config.json, section 'processing')."""
    delays = load_cfg("processing").get("vd_delays_sec", [])
    return [int(d * 1000) for d in delays] or None


def add_data_args(ap, predictions_required: bool = False) -> None:
    """Command-line options of the scripts that read your own prediction folder."""
    ap.add_argument("--predictions-dir", required=predictions_required, default=None,
                    help="YOUR folder with the pred_*/nf_* .npy files" +
                         ("" if predictions_required else " (default: the shipped example data)"))
    ap.add_argument("--fields-file", default=None, help="your fields.txt ('<experiment> <field in T>' per line)")
    ap.add_argument("--ppm-reference", default=None, help="an NMRPipe spectrum (.ft) of your data, used for the ppm axis")


def apply_data_args(cfg: dict, args) -> dict:
    """Put the command-line choices into cfg and check that the inputs exist."""
    cfg["predictions_dir"] = user_path(args.predictions_dir) if args.predictions_dir else cfg["example_predictions_dir"]
    if args.fields_file:
        cfg["fields_file"] = user_path(args.fields_file)
    if args.ppm_reference:
        cfg["ppm_reference"] = user_path(args.ppm_reference)
    for key, what in (("predictions_dir", "predictions folder"), ("fields_file", "fields file"),
                      ("ppm_reference", "ppm reference spectrum")):
        if not Path(cfg[key]).exists():
            raise SystemExit(f"{what} not found: {cfg[key]}\n"
                             f"(relative paths are looked up from the current folder, then from {REPO_ROOT})")
    return cfg


# ---------------------------------------------------------------------------
# Experimental fits: copy the saved fit results into a run folder; rebuild the table the figure scripts read
# ---------------------------------------------------------------------------
def copy_fit_results(src: Path, dst: Path, decays: bool = False) -> list[Path]:
    """
    Copy every <set>/global_fit_summary/*.csv from src to dst, unchanged (timestamps kept).
    With decays=True also the per-window fit parameters the decay plots need
    (<set>/<run>__exp_<n>_T<field>T__<window>/{fit_params.json, per_delay_amplitudes.csv}) and config.json / config_raw.json.
    """
    files = sorted(Path(src).glob("*/global_fit_summary/*.csv"))
    if not files:
        raise SystemExit(f"No <set>/global_fit_summary/*.csv found in {src}")
    if decays:
        files += sorted(f for f in Path(src).glob("*/*__exp_*/*") if f.name in ("fit_params.json", "per_delay_amplitudes.csv"))
        for cfg_name in ("config.json", "config_raw.json"):
            if (Path(src) / cfg_name).exists():
                files.append(Path(src) / cfg_name)
    copied = []
    for f in files:
        target = Path(dst) / f.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        copied.append(target)
    return copied


EXTRA_COLS = ("R1_fit_fixed", "R1_fit_err_fixed")
def expand_merged_300(work: Path) -> None:
    import pandas as pd

    from lib.fit_paths import T

    f = Path(work) / T("predicted_30ms")
    if not f.exists():
        return
    df = pd.read_csv(f, dtype=str, keep_default_na=False)  
    if EXTRA_COLS[0] not in df.columns:
        return                                              
    base = Path(work) / T("predicted_150ms")
    rebuilt = pd.read_csv(base, dtype=str, keep_default_na=False)   
    rebuilt["R1_fit"] = df[EXTRA_COLS[0]].values
    rebuilt["R1_fit_err"] = df[EXTRA_COLS[1]].values
    rebuilt.to_csv(Path(work) / T("predicted_30ms_fix"), index=False)
    df.drop(columns=list(EXTRA_COLS)).to_csv(f, index=False)
