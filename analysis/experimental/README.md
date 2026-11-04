# Experimental analysis

Spectra measured at many magnetic fields (experiments 300 to 328, 8 delays each). For every peak the signal decays as `exp(-R1 t)`; R1 versus field is the NMRD profile.
We compare the **raw** spectrum with the **network output** ("predicted"). 210 is the 150 ms sample, 300 the 30 ms sample.

## Just the figures

Our final results are in `data/`, so nothing else is needed:

```bash
python analysis/figures/make_figures.py paper        # all figures -> outputs/figures/<date_time>/
```

## From raw data to figures

Run from this folder (`analysis/experimental`). Every step writes a **new** folder in `outputs/`, never into `data/`.


| Step | Command                                                        | What it does                                                                               |
| ---- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 1    | `bash 1a_nmrpipe.sh 300 328` then `python 1b_organize_fids.py` | NMRPipe processes the Bruker data; the phased FIDs are collected                           |
| 2    | `python 2_predict.py`                                          | the network predicts every field and delay (needs`checkpoints/`, see `analysis/README.md`) |
| 3    | `python 3_integrate.py --predictions-dir <folder from step 2>` | shows the preview, asks y/N, then integrates: decays, R1, R1 versus field                  |
| 4    | `python 4_fit.py`                                              | copies our saved fit results into a new folder (see below)                                 |
| 5    | `python 5_plot_r1_figures.py all` and the other `5_plot_*.py`  | the figures                                                                                |

The raw Bruker data and the phased FIDs are not in the repository (`data/raw/README.md`). The organized FIDs are, so you can start at step 2.

**Look before you integrate:** `python 3_preview_integration.py --predictions-dir <folder>` shows one spectrum with the peak window, the baseline and the integrated area.
Windows, baseline length, delay times and molecules are in `analysis/config.json` (section `integration`).

## The plots (step 5)



| Script                        | Draws                                                                                     |
| ----------------------------- | ----------------------------------------------------------------------------------------- |
| `5_plot_spectra_decays_r1.py` | Fig. 4: spectra, decays, R1 dispersion                                                    |
| `5_plot_nmrd.py`              | NMRD profile (R1 versus field), raw vs predicted                                          |
| `5_plot_r1_figures.py <name>` | R1 profiles and correlations, sigma (Fig. 6, S7, S8, S13 to S16);`--list` shows the names |
| `5_plot_decays_per_field.py`  | decay curves at every field (S5, S6)                                                      |
| `5_plot_decays_per_window.py` | decay of every peak of one window and field (runs your original`decay_for_figure.py`)     |
| `5_plot_decay_overview.py`    | all fields of one window in one figure (S9 to S12)                                        |

`original_scripts/` holds your original plotting scripts, unchanged except that they take the R1 table paths from `analysis/config.json` (section `fitting`, `tables`).
