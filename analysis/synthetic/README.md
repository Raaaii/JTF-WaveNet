# Synthetic analysis: how well does the model work when we know the answer?

We simulate spectra in which every peak is known, let the network clean them, then fit the known peak model to the network output and to the true answer.
If the two fits agree, the network works. (Feeds main Fig. 3 and the synthetic Extra figures.)

```
1_generate.py  ->  2_predict.py  ->  3_fit.py  ->  4_plot_statistics.py / 4_plot_mosaic.py / 4_plot_single_spectrum.py
```
All settings are in `analysis/config.json` (section `synthetic`); how spectra are simulated is in `generator_config.json` (same schema as `configs/default_generator.json`).

## Just the figures (shipped data)

```bash
cd analysis/synthetic
python 4_plot_mosaic.py --eval-run 2025-12-09_13-29-53 --save --no-show   # Fig. 3 (5 panels, one example spectrum per file)
python 4_plot_statistics.py --save --no-show                              # amplitude statistics
python 4_plot_single_spectrum.py --save --no-show
```
Without `--save` the figure opens in a window; `--no-show` suppresses windows. Figures are written as SVG into a new folder under `outputs/synthetic/`.
Or everything at once: `python analysis/figures/make_figures.py paper`.

## Run the whole chain on new data

```bash
cd analysis/synthetic
python 1_generate.py --n 500                 # NEW run folder  outputs/synthetic/runs/<timestamp>/spectra/1.0 ... 500.0  (prints its path)
python 2_predict.py --run <run folder>       # adds predictions + mse.txt to each spectrum (needs the checkpoint in checkpoints/)
python 3_fit.py     --run <run folder>       # adds the fit CSVs
python 4_plot_statistics.py --run <run folder> --save --no-show
python 4_plot_mosaic.py     --run <run folder> --save --no-show
# or: N=500 bash run_all.sh
```
`--run` is optional for `2_predict.py` and `3_fit.py` (default: the newest run). Existing predictions and fits are never overwritten (spectra that already have them
are skipped), and the shipped data in `data/synthetic/` is refused as a target.

## What each stage does

1. **`1_generate.py`**: three signals per spectrum: HF (clean high field), NF + vibrations (the network input), clean NF (the answer); and the true peak parameters
   (`fitting_parameters.csv`: frequency, R2, amplitude, phases, couplings, baseline slope k). One folder per spectrum (`1.0`, `2.0`, ...).
2. **`2_predict.py`**: the trained model gets HF + vibrated NF and returns a cleaned spectrum and a sigma for every point (`inputs`, `targets`, `predictions`,
   `predictions_errors`, `mse.txt`).
3. **`3_fit.py`**: with the known peak positions, amplitude and R2 are fitted to the prediction and to the true spectrum (groups of close peaks first, then one global
   fit): `all_*_corr.csv`, `global_*.csv`, `global_amp_corr.csv`, `global_r2_corr.csv`.
4. **`4_plot_*.py`**: statistics over all spectra (correlation, residuals, QQ, Bland-Altman, ...), the 5-panel mosaic (spectrum with sigma band, error histogram,
   sigma calibration, MSE distribution, amplitude correlation) and a single-spectrum view. Panels (a)-(c) of the mosaic come from saved evaluation arrays
   (`data/synthetic/saved_runs/`, made by `scripts/eval.py`), (d) and (e) from the folder of spectra.

## Where is everything saved

| Command | Saves to (always a new folder) |
|---|---|
| `1_generate.py` | `outputs/synthetic/runs/<timestamp>/spectra/<n>.0/` (+ a copy of `generator_config.json`) |
| `2_predict.py`, `3_fit.py` | the same run, inside each spectrum folder |
| `4_plot_statistics.py --save` | `<run>/fit_statistics_<timestamp>/` (SVG + the filtered amplitude pairs) |
| `4_plot_mosaic.py --save` | `<run>/figures_<timestamp>/` |
| `4_plot_single_spectrum.py --save` | `outputs/synthetic/single_spectrum_<timestamp>/` |

## What is in `data/synthetic/`

`spectra/<n>.0/`: `mse.txt`, `global_amp_corr.csv`, `global_r2_corr.csv` for all 1000 spectra; folder `1.0` is complete (all files above, so every step can be tried on it).
`saved_runs/<run>/arrays/`: 6 saved evaluation batches of 10 spectra (`inputs`, `targets`, `predictions`).

## Reproducibility

With checkpoint `ckpt-214` (hashes in `analysis/figures/PROVENANCE.md`) `2_predict.py` reproduces the saved predictions of folder `1.0` exactly, and `3_fit.py`
reproduces its saved fit CSVs to about 1e-16. The 1000 spectra of the paper themselves are not re-created (each `1_generate.py` run draws new random ones); their
results are the saved files.
