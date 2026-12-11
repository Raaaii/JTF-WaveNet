# Reference deconvolution (comparison method, no machine learning)

The vibration distorts every line of the spectrum in the same way. Reference deconvolution measures that distortion on one reference peak and removes it from the whole FID:

1. cut the **reference peak** (the singlet at 7.06 ppm) out of the spectrum: `measured(t)`
2. fit an **ideal line** (one decaying exponential): `ideal(t)`
3. **kernel** = `measured / ideal` = what the vibration did to that peak
4. correct the **whole FID** with the kernel

Our spectra have no isolated peaks. We found in our case it is only reliable for about the first 0.2 s of the 2.4 s FID.
Input: the organized experimental FIDs (never changed).

## Approaches


| Folder        | Approach                                                                                                                         |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `fiddle/`     | classical FIDDLE: divide the FID by the kernel (amplitude and phase)                                                             |
| `phase_only/` | remove only the phase of the kernel, amplitudes are unchanged                                                                |
| `rcrd/`       | regularised version of FIDDLE (noise is damped by lambda0);`--variant complex` or `phase`                                        |
| `hf_ref/`     | any of the four with the**line width taken from the high-field spectrum** (`--method fiddle|phase_only|rcrd_complex|rcrd_phase`) |
| `figures/`    | side-by-side table and the SI figures of all approaches                                                                          |

`common.py` holds the shared steps, the numerics are in `analysis/lib/deconvolution.py`.

## Run

The easiesy way to run all the analysis is with `bash run_all.sh`. Otherwise use the following steps:

From the repository root. Each step saves into a **new** folder `outputs/deconvolution_methods/<approach>/` and, unless `--no-show` is given, also opens the plot. `--no-save` writes nothing.


| Step | Command (in the approach folder)                      | What it does                                                                                                                    |
| ---- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| 0    | `python 0_select_lambda.py`                           | RCRD only: choose lambda0 on the calibration experiments (300 to 309)                                                           |
| 1    | `python 1_deconvolve.py` (and `--sample 210`)         | corrects every FID of the 30 ms sample (150 ms sample with`--sample 210`); writes corrected FIDs, `report.csv`, `settings.json` |
| 2    | `python 2_plot_one_fid.py --experiment 300 --delay 0` | one FID: reference, kernel, whole spectrum, two other peaks                                                                     |
| 3    | `python 3_check_other_peaks.py`                       | effect on peaks that were**not** used for the kernel (test experiments 310 to 328)                                              |
| 4    | `python 4_compare_210_300.py`                         | R1 of the 150 ms sample against the 30 ms sample, raw and corrected                                                             |

Everything for several approaches without windows (all eight take several hours):

```bash
bash analysis/deconvolution/run_all.sh                       # all approaches, then the figures
bash analysis/deconvolution/run_all.sh fiddle phase_only     # only these (keys: fiddle phase_only rcrd_complex rcrd_phase, each also with _hf)
```

Then the comparison, in `figures/` (all read the results of steps 1 to 4):


| Script                             | Output                                                                 |
| ---------------------------------- | ---------------------------------------------------------------------- |
| `1_summary_table.py`               | all approaches side by side (check peaks, noise, R1 agreement)         |
| `2_reference_and_kernel_figure.py` | SI figures A (reference line, kernel) and B (whole spectrum, baseline) |
| `3_amplitude_correlation.py`       | peak amplitudes, 150 ms against 30 ms sample                           |
| `4_r1_correlation.py`              | R1, 150 ms against 30 ms sample                                        |
| `5_sigma_isolated_overlapped.py`   | sigma(R1) of Fig. 6c,d split into isolated and overlapped peaks        |

## Settings

Only in `analysis/config.json`, section `deconvolution`: input folders and experiments, `reference_peak` (search range and window around it), `check_peaks` (judge the result, never used for a kernel), `snr_min` (the reference counts as reliable while it is above this many times the noise; the kernel fades to "no correction" beyond that), `methods` (settings of each approach), `calibration_experiments` / `test_experiments`, `compare` (R1 windows).
