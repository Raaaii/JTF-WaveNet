#!/usr/bin/env python3
"""
Run JTF-WaveNet on every generated synthetic spectrum of a run (<run>/spectra/<n>.0/).

Reads   fid_hf.npy, fid_nf_vib.npy, clean_signal.npy
Writes  inputs.npy, targets.npy, predictions.npy, predictions_errors.npy, mse.txt   (same folder)

Existing predictions are never overwritten, and the shipped reference data is refused.

    python 2_predict.py [--run <run folder>]     # default: newest run
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # analysis/  (for lib/)
from lib.common import load_cfg, numeric_subfolders, resolve_run


# ----------------------------
# Model
# ----------------------------
def build_model(points: int, model_cfg: dict) -> keras.Model:
    # imported lazily so "nothing to do" runs never need the model package
    from jtf_wavenet.model.builders import build_jtfwavenet
    from jtf_wavenet.model.jtf_wavenet import JTFWaveNetConfig

    dilations = list(np.geomspace(1, 100, num=17, dtype=int))
    cfg = JTFWaveNetConfig(
        points=points,
        filter_count=int(model_cfg.get("filter_count", 48)),
        dilations=dilations,
        blocks=int(model_cfg.get("blocks", 3)),
        convolution_kernel=tuple(model_cfg.get("convolution_kernel", (4, 2))),
        separate_activation=bool(model_cfg.get("separate_activation", True)),
        use_dropout=bool(model_cfg.get("use_dropout", False)),
        use_custom_padding=bool(model_cfg.get("use_custom_padding", True)),
        scale_factor_ft=float(model_cfg.get("scale_factor_ft", 1.0)),
        initial_factor=float(model_cfg.get("initial_factor", 1.0)),
    )
    model = build_jtfwavenet(cfg=cfg)
    model.build(input_shape=(None, points, 2, 2))
    return model


def restore_latest_checkpoint(model: keras.Model, ckpt_dir: Path) -> None:
    from jtf_wavenet.training.callbacks import CustomLearningSchedule, get_checkpoint_objects

    schedule = CustomLearningSchedule(warmup_steps=20000, d_model=10)
    opt = keras.optimizers.legacy.Adam(learning_rate=schedule)
    ckpt, mgr = get_checkpoint_objects(model, opt, str(ckpt_dir))
    if not mgr.latest_checkpoint:
        raise RuntimeError(f"No checkpoint found in: {ckpt_dir}\nPut the trained network (checkpoint, ckpt-214.index, ckpt-214.data-00000-of-00001) directly in that folder; see analysis/README.md, section Checkpoint. Or change paths -> checkpoints in analysis/config.json.")
    ckpt.restore(mgr.latest_checkpoint).expect_partial()
    print(f"Restored from: {mgr.latest_checkpoint}")


# ----------------------------
# Per-spectrum prediction
# ----------------------------
def predict_folder(model, folder: Path, points: int, stage: str) -> dict[str, np.ndarray]:
    hf = np.load(folder / "fid_hf.npy")[:points].astype(np.float32)
    vib = np.load(folder / "fid_nf_vib.npy")[:points].astype(np.float32)
    clean = np.load(folder / "clean_signal.npy")[:points].astype(np.float32)

    norm = np.max(np.abs(hf))
    hf, vib, clean = hf / norm, vib / norm, clean / norm

    x = np.stack([hf, vib], axis=-1)[np.newaxis, ...]            # (1, points, 2, 2)
    pred = model(x, stage=stage, training=False)                  # (1, points, 2, 2)

    pred_mean = pred[0, ..., 0].numpy()                           # (points, 2)
    pred_std = pred[0, ..., 1].numpy()                            # (points, 2)

    return {
        "inputs": x,
        "targets": clean,
        "predictions": pred_mean,
        "predictions_errors": np.stack([pred_mean, pred_std], axis=-1),   # (points, 2, 2)
        "mse": np.mean((pred_mean[:, 0] - clean[:, 0]) ** 2),
    }


def save_outputs(folder: Path, out: dict) -> None:
    np.save(folder / "inputs.npy", out["inputs"])
    np.save(folder / "targets.npy", out["targets"])
    np.save(folder / "predictions_errors.npy", out["predictions_errors"])
    np.save(folder / "predictions.npy", out["predictions"])
    (folder / "mse.txt").write_text(f"{out['mse']:.8f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="run folder made by 1_generate.py (default: newest run)")
    args = ap.parse_args()

    cfg = load_cfg("synthetic", args.config)
    points, stage = int(cfg["points"]), str(cfg["stage"])
    run = resolve_run(cfg, args.run)

    # folders that already have predictions are never touched
    folders = [f for f in numeric_subfolders(run / "spectra") if not (f / "predictions.npy").exists()]
    if not folders:
        print("Nothing to do: all spectra in this run already have predictions.")
        return

    model = build_model(points, cfg["model"])
    restore_latest_checkpoint(model, Path(cfg["checkpoint_dir"]))

    for folder in folders:
        save_outputs(folder, predict_folder(model, folder, points, stage))
        print(f"[✓] {folder.name}")
    print("Done.")

if __name__ == "__main__":
    main()
