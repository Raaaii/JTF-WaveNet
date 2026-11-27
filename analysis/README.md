# analysis/: from data to every figure

Everything that turns data into the figures of the paper is in this folder. Run all commands **from the repository root**, after `pip install -e .`.

```
analysis/
  config.json        the ONE config: where data / outputs / checkpoints live, and every setting of every stage
  lib/               shared helpers (config, run folders, FT)
  experimental/      real spectra:       1a_nmrpipe  1b_organize  2_predict  3_integrate  4_fit  5_plot_*
  synthetic/         simulated spectra:  1_generate  2_predict  3_fit  4_plot_*
  deconvolution/     reference deconvolution, a non-ML comparison (its own README)
  figures/           make_figures.py, figures.json, PROVENANCE.md
```

Three rules hold everywhere:
1. **One config.** No script contains a path. Paths are written once in `config.json` as `{data}`, `{outputs}`, `{checkpoints}`; move a folder by editing `paths` there.
2. **Nothing is overwritten.** Every run writes a new time-stamped folder in `outputs/` and prints where. `data/` is read-only (scripts refuse to write there).
3. **Figures come from saved results**, which is what makes them reproducible. Which stages you can re-run and which are saved results is stated per figure by `make_figures.py explain <figure>` (and in `figures/PROVENANCE.md`).

## The flow in one picture

```
Bruker data ──1a_nmrpipe──> phased FIDs ──1b_organize──> organized FIDs (+ hf.fid, the high-field reference)
                                                              │
                          (optional, comparison) deconvolution/ ──> corrected FIDs ──┐
                                                              │                      │
                                                     2_predict (network) <───────────┘
                                                              │      writes hf_ nf_ pred_ sigma_ arrays
                                                     3_integrate: window + baseline, integrate every delay
                                                              │      decays -> R1 -> R1 against field
                                                     4_fit: peak-model fit results (shipped)
                                                              │
                                                     5_plot_*  ──> figures      (all of them: make_figures.py)

synthetic:  1_generate ──> 2_predict ──> 3_fit ──> 4_plot_*      (Fig. 3)
```

Raw data, organized FIDs, network arrays and fit results are all shipped (see `data/README.md`), so you can **start at any step**: `make_figures.py` needs nothing; re-running step 2 needs the checkpoint; steps 3 to 5 need only the shipped arrays and tables. Every step reads its inputs from `config.json` and writes a new folder in `outputs/`.

## 1. Just the figures

No checkpoint and no raw data needed.

```bash
python analysis/figures/make_figures.py list            # every figure with its number in the paper
python analysis/figures/make_figures.py paper           # all main-text and SI figures
python analysis/figures/make_figures.py Fig.6 S5 S13    # only these
python analysis/figures/make_figures.py explain Fig.6   # raw data -> processing -> fit -> this figure
```

Output: `outputs/figures/<date_time>/` with `Main/`, `SI/`, one SVG per figure, and an `INDEX.md` naming the command behind each. Each plotting script also runs on its own (`--help` on any of them).

## 2. Experimental analysis

Real spectra at 29 fields, 8 delays each. For every peak the signal decays as `exp(-R1·t)`; R1 against field is the NMRD profile. We compare the **raw** spectrum with the **network output**. 210 to 238 is the 150 ms sample, 300 to 328 the 30 ms sample.

| Step | Command | What it does |
|---|---|---|
| 1a | `bash analysis/experimental/1a_nmrpipe.sh 300 328` | NMRPipe: Bruker `ser` → phased FID. Reads `data/raw/experimental/bruker/<n>/`, writes `phased_fids/<n>/fid_phased.fid`. The NMRPipe commands are `experimental/nmrpipe/fid.com` and `process.com` (edit p0/p1 phasing there). |
| 1b | `python analysis/experimental/1b_organize_fids.py` | copies the phased FIDs into `organized_fids_<range>/vd<n>/fid_phased.fid`. Copy `hf.fid` (the high-field reference) into that folder yourself. |
| 2 | `python analysis/experimental/2_predict.py` | the network, for every field and delay. Needs `checkpoints/`. Writes `hf_ nf_ pred_ sigma_` arrays. |
| 3 | `python analysis/experimental/3_integrate.py --predictions-dir <folder>` | shows one spectrum with the peak window and baseline, asks y/N, then integrates: decays → R1 → R1 vs field. |
| 4 | `python analysis/experimental/4_fit.py` | copies the saved peak-model fit results into a new run folder (see below). |
| 5 | `python analysis/experimental/5_plot_r1_figures.py all` and the other `5_plot_*.py` | the figures. |

You can start at step 2 or 3: the organized FIDs and the network arrays are shipped (see `data/README.md`). For step 3 on the shipped arrays use `--predictions-dir data/experimental/processing/predictions_all_fields`. Windows, baseline length, delay times and molecules (alanine, histidine) are in the `integration` section of `config.json`. `3_preview_integration.py` shows only the preview, `2_view_predictions.py` / `3_view_integration.py` let you browse.

**The plots (step 5)**

| Script | Draws |
|---|---|
| `5_plot_spectra_decays_r1.py` | Fig. 4: spectra, decays, R1 dispersion |
| `5_plot_r1_figures.py <name>` | R1 profiles and correlations, σ (Fig. 6, S7, S8, S13 to S16); `--list` shows the names |
| `5_plot_nmrd.py` | NMRD profile, raw vs predicted |
| `5_plot_decays_per_field.py` | decay curves at every field (S5, S6) |
| `5_plot_decay_overview.py` | all fields of one window in one figure (S9 to S12) |
| `5_plot_decays_per_window.py` | decay of every peak of one window and field |

`experimental/original_scripts/` keeps the original plotting scripts; they only read their R1 table paths from `config.json` (section `fitting` → `tables`). `bash experimental/run_all.sh` runs steps 4 and 5.

**Fit results.** The peak-model fit is not re-run here; its results are shipped in `data/experimental/fitting/` and `4_fit.py` copies them unchanged into a new run folder that the figure scripts read. Use your own with `4_fit.py --results-dir <folder with <set>/global_fit_summary/*.csv>`.

## 3. Synthetic analysis

Does the network work when we know the right answer? We simulate spectra with known peaks, let the network clean them, fit the known peak model to the network output and to the truth, and compare the two fits. Feeds Fig. 3.

```bash
N=500 bash analysis/synthetic/run_all.sh        # the whole chain, or step by step:
python analysis/synthetic/1_generate.py --n 500                    # -> outputs/synthetic/runs/<time>/spectra/1.0 ... 500.0
python analysis/synthetic/2_predict.py --run <run folder>          # network output + mse.txt   (needs checkpoints/)
python analysis/synthetic/3_fit.py --run <run folder>              # fit CSVs
python analysis/synthetic/4_plot_statistics.py --run <run folder> --save --no-show
python analysis/synthetic/4_plot_mosaic.py --run <run folder> --save --no-show
```

Each spectrum gets three signals (clean HF, vibrated NF = network input, clean NF = the answer) plus the true peak parameters. Simulation settings are in `synthetic/generator_config.json` (same schema as `configs/default_generator.json`). `--run` defaults to the newest run; existing predictions and fits are skipped, never overwritten.
Fig. 3 panels (a) to (c) come from saved evaluation batches in `data/synthetic/saved_runs/` (made by `scripts/eval.py`), (d) and (e) from the folder of spectra:
`python analysis/synthetic/4_plot_mosaic.py --eval-run 2025-12-09_13-29-53 --save --no-show`.
The 1000 spectra of the paper are not re-created (every `1_generate.py` draws new random ones); their results are the shipped files.

## 4. Deconvolution (comparison method)

Reference deconvolution removes the vibration distortion with one reference peak and no network: four approaches (FIDDLE, phase-only, RCRD, and each with the line width from the high-field spectrum), the same checks and the SI figures. It only reads the organized FIDs and writes to `outputs/deconvolution_methods/`. Steps, settings and how to read the results: [`deconvolution/README.md`](deconvolution/README.md). Its corrected FIDs can replace the organized FIDs as input of `2_predict.py`.

## The checkpoint

Only the prediction steps (`2_predict.py`) need it. Put `checkpoint`, `ckpt-214.index` and `ckpt-214.data-00000-of-00001` directly in `checkpoints/` (download link: *to be added*). The scripts load the latest one named in the `checkpoint` file; all results use `ckpt-214`. Check your download:

```
shasum -a 256 checkpoints/ckpt-214.index                   # 32ad96ddde674c3323473abef3521cdc6b1df5259c9e4d7ce568f05d9a2b9cd4
shasum -a 256 checkpoints/ckpt-214.data-00000-of-00001     # c9a4fbc42dcbb175290dca46e132c21677f9e9ff8ea94b5bb855bf8cf6a9e5ea
```

With `ckpt-214`, `synthetic/2_predict.py` reproduces the saved predictions of `data/synthetic/spectra/1.0` exactly.
