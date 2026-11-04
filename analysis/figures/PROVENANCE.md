# From raw data to every figure

Generated from `analysis/figures/figures.json` by `python analysis/figures/make_figures.py provenance`. For one figure: `python analysis/figures/make_figures.py explain Fig.6`.

Each figure is drawn by a script of this repository (the command is listed). The stages before the plot are marked:

* **RUN HERE**: can be re-run from files in this repository (a trained checkpoint where stated)
* **SAVED RESULT**: the result of this stage is shipped in data/ and is what the figure is drawn from; see the note for why it is not re-run
* **NOT IN REPO**: the input data of this stage is not in the repository (the script or command is)

In short: the figures are drawn **from saved results**. The early stages (Bruker raw data, NMRPipe, phased FIDs) are not in the repository, the prediction and the peak-model fit are shipped as saved results, and the integration and the synthetic fit can be re-run.

## Overview


| Figure   | Main/SI | From            | Stages (raw data -> figure)                                                                                                                                                                                                                                                                                  |
| -------- | ------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Fig. 3   | Main    | syn_mosaic      | Simulate spectra with known peaks [RUN HERE] -> Network prediction of every spectrum [RUN HERE] -> Fit the known peak model to prediction and target [RUN HERE] -> Evaluate a batch of generated spectra [SAVED RESULT] -> plot [RUN HERE]                                                                   |
| Fig. 4   | Main    | exp_integration | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Integrate the peaks, decay curves and R1 dispersion [RUN HERE] -> plot [RUN HERE]                                         |
| Fig. 6   | Main    | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S5  | SI      | exp_integration | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Integrate the peaks, decay curves and R1 dispersion [RUN HERE] -> plot [RUN HERE]                                         |
| Fig. S6  | SI      | exp_integration | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Integrate the peaks, decay curves and R1 dispersion [RUN HERE] -> plot [RUN HERE]                                         |
| Fig. S7  | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S8  | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S9  | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S10 | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S11 | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S12 | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S13 | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S14 | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S15 | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |
| Fig. S16 | SI      | exp_fits        | Bruker raw data to phased FIDs [NOT IN REPO] -> Collect the phased FIDs as vd<exp>/fid_phased.fid [NOT IN REPO] -> Network output for every experiment and delay [SAVED RESULT] -> Peak-model fit per window and field [SAVED RESULT] -> Post-processing of some R1 tables [SAVED RESULT] -> plot [RUN HERE] |

## The stages

### Lineage `syn_mosaic`

1. **Simulate spectra with known peaks** [RUN HERE]
   * command: `python analysis/synthetic/1_generate.py --n N   (settings: analysis/synthetic/generator_config.json)`
   * saved result: data/synthetic/spectra/ (results of the 1000 spectra of the paper: mse.txt and fit CSVs of every spectrum; folder 1.0 is complete)
   * note: Draws new random spectra into a new run folder. The 1000 spectra of the paper are not re-created; their results are the saved files.
2. **Network prediction of every spectrum** [RUN HERE]
   * command: `python analysis/synthetic/2_predict.py --run <run>   (needs the trained checkpoint)`
   * saved result: data/synthetic/spectra/*/mse.txt
   * note: With the checkpoint ckpt-214 (sha256 of ckpt-214.index: 32ad96ddde674c3323473abef3521cdc6b1df5259c9e4d7ce568f05d9a2b9cd4; of ckpt-214.data-00000-of-00001: c9a4fbc42dcbb175290dca46e132c21677f9e9ff8ea94b5bb855bf8cf6a9e5ea) the package model reproduces the saved predictions of folder 1.0 exactly (max difference 0). The checkpoint itself is not in git.
3. **Fit the known peak model to prediction and target** [RUN HERE]
   * command: `python analysis/synthetic/3_fit.py --run <run>`
   * saved result: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv
   * note: Re-fitting folder 1.0 reproduces the saved CSVs to about 1e-16.
4. **Evaluate a batch of generated spectra (inputs, targets, predictions with sigma)** [SAVED RESULT]
   * command: `python scripts/eval.py --stage stage2 --ckpt <checkpoints> ...   (needs the checkpoint)`
   * saved result: data/synthetic/saved_runs/<run>/arrays/{inputs,targets,predictions}.npy (6 runs of 10 spectra)
   * note: The saved arrays come from the original analysis; scripts/eval.py is the package version of that step.

### Lineage `syn_stats`

1. **Simulate spectra with known peaks** [RUN HERE]
   * command: `python analysis/synthetic/1_generate.py --n N   (settings: analysis/synthetic/generator_config.json)`
   * saved result: data/synthetic/spectra/ (results of the 1000 spectra of the paper: mse.txt and fit CSVs of every spectrum; folder 1.0 is complete)
   * note: Draws new random spectra into a new run folder. The 1000 spectra of the paper are not re-created; their results are the saved files.
2. **Network prediction of every spectrum** [RUN HERE]
   * command: `python analysis/synthetic/2_predict.py --run <run>   (needs the trained checkpoint)`
   * saved result: data/synthetic/spectra/*/mse.txt
   * note: With the checkpoint ckpt-214 (sha256 of ckpt-214.index: 32ad96ddde674c3323473abef3521cdc6b1df5259c9e4d7ce568f05d9a2b9cd4; of ckpt-214.data-00000-of-00001: c9a4fbc42dcbb175290dca46e132c21677f9e9ff8ea94b5bb855bf8cf6a9e5ea) the package model reproduces the saved predictions of folder 1.0 exactly (max difference 0). The checkpoint itself is not in git.
3. **Fit the known peak model to prediction and target** [RUN HERE]
   * command: `python analysis/synthetic/3_fit.py --run <run>`
   * saved result: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv
   * note: Re-fitting folder 1.0 reproduces the saved CSVs to about 1e-16.

### Lineage `exp_integration`

1. **Bruker raw data to phased FIDs (NMRPipe)** [NOT IN REPO]
   * command: `bash analysis/experimental/1a_nmrpipe.sh FIRST LAST   (nmrpipe/fid.com, nmrpipe/process.com)`
   * note: The raw Bruker data (data/raw/experimental/bruker/<n>/ser) and the phased FIDs (data/raw/experimental/, git-ignored, about 38 MB per sample) are not in the repository. The phase values (p0, p1) are set in nmrpipe/process.com (the example uses p0 = 25.2, p1 = -56.4); the values used for each experiment, and the experiment ranges of the 210-239 and 300-329 samples, are not recorded here (the range is set in analysis/config.json, processing -> experiments).
2. **Collect the phased FIDs as vd<exp>/fid_phased.fid** [NOT IN REPO]
   * command: `python analysis/experimental/1b_organize_fids.py [--first N --last M]`
   * note: Needs the phased FIDs (not in the repository).
3. **Network output for every experiment and delay (pred_, nf_, sigma_)** [SAVED RESULT]
   * command: `python analysis/experimental/2_predict.py   (needs the checkpoint in checkpoints/; writes a new folder outputs/experimental/predictions/<timestamp>/)`
   * saved result: data/experimental/processing/predictions_all_fields/ (pred_ and nf_ of all 29 fields x 8 delays, from an earlier model version) and data/experimental/processing/prediction_example_300/ (experiment 300, delay 0, with sigma; same as the current 2_predict.py output)
   * note: Verified: analysis/experimental/2_predict.py with checkpoints/ckpt-214 (the same checkpoint as in the synthetic analysis, sha256 of ckpt-214.index 32ad96ddde674c3323473abef3521cdc6b1df5259c9e4d7ce568f05d9a2b9cd4) reproduces data/experimental/processing/prediction_example_300 exactly (pred and sigma: max difference 0) from the local phased FIDs of experiment 300. The older predictions_all_fields (all 29 fields) come from an earlier model version (their predictions differ from ckpt-214 by up to 2.5, sigma by up to 96); the checkpoint that produced them is not recorded.
4. **Integrate the peaks, decay curves and R1 dispersion (alanine, histidine)** [RUN HERE]
   * command: `cd analysis/experimental && python 3_integrate.py --predictions-dir ../../data/experimental/processing/predictions_all_fields`
   * saved result: data/experimental/integration/decays/, data/experimental/integration/dispersion/ (the saved results of the original analysis, drawn by the figures)
   * note: Re-running on the saved predictions reproduces the saved R1 dispersion to 1-5 % (median 1-3 %), not exactly: the original windows and baselines were edited by hand over time.
   * re-derive instead of using the saved result:
     `cd analysis/experimental`
     `python 3_integrate.py --predictions-dir ../../data/experimental/processing/predictions_all_fields     # writes a NEW run folder and prints its path`
     `python 5_plot_spectra_decays_r1.py --run <that run folder>     # draws the figure from the re-derived decays and dispersion instead of the saved ones`

### Lineage `exp_fits`

1. **Bruker raw data to phased FIDs (NMRPipe)** [NOT IN REPO]
   * command: `bash analysis/experimental/1a_nmrpipe.sh FIRST LAST   (nmrpipe/fid.com, nmrpipe/process.com)`
   * note: The raw Bruker data (data/raw/experimental/bruker/<n>/ser) and the phased FIDs (data/raw/experimental/, git-ignored, about 38 MB per sample) are not in the repository. The phase values (p0, p1) are set in nmrpipe/process.com (the example uses p0 = 25.2, p1 = -56.4); the values used for each experiment, and the experiment ranges of the 210-239 and 300-329 samples, are not recorded here (the range is set in analysis/config.json, processing -> experiments).
2. **Collect the phased FIDs as vd<exp>/fid_phased.fid** [NOT IN REPO]
   * command: `python analysis/experimental/1b_organize_fids.py [--first N --last M]`
   * note: Needs the phased FIDs (not in the repository).
3. **Network output for every experiment and delay (pred_, nf_, sigma_)** [SAVED RESULT]
   * command: `python analysis/experimental/2_predict.py   (needs the checkpoint in checkpoints/; writes a new folder outputs/experimental/predictions/<timestamp>/)`
   * saved result: data/experimental/processing/predictions_all_fields/ (pred_ and nf_ of all 29 fields x 8 delays, from an earlier model version) and data/experimental/processing/prediction_example_300/ (experiment 300, delay 0, with sigma; same as the current 2_predict.py output)
   * note: Verified: analysis/experimental/2_predict.py with checkpoints/ckpt-214 (the same checkpoint as in the synthetic analysis, sha256 of ckpt-214.index 32ad96ddde674c3323473abef3521cdc6b1df5259c9e4d7ce568f05d9a2b9cd4) reproduces data/experimental/processing/prediction_example_300 exactly (pred and sigma: max difference 0) from the local phased FIDs of experiment 300. The older predictions_all_fields (all 29 fields) come from an earlier model version (their predictions differ from ckpt-214 by up to 2.5, sigma by up to 96); the checkpoint that produced them is not recorded.
4. **Peak-model fit per window and field (R1 of every peak), raw and predicted spectra** [SAVED RESULT]
   * command: `original analysis script fitting.py (not in this repository) with config.json / config_raw.json (not part of the runnable pipeline)`
   * saved result: data/experimental/fitting/ (R1 tables of the four fit sets, and the fit parameters of every window and field)
   * note: Not re-run: its settings (input folders, run names) were edited by hand, so a new fit does not give the saved numbers. analysis/experimental/4_fit.py copies the saved results into a new run folder and says so.
5. **Post-processing of some R1 tables (noise / error scaling)** [SAVED RESULT]
   * command: `noise added to the saved 300 R1 table in the original analysis (scripts not in this repository; the result is the saved file)`
   * saved result: data/experimental/fitting/300_predictions/.../r1_decay_fits_rp_fit_v10.csv (columns R1_fit_perturbed_210_layout, R1_fit_err_perturbed_210_layout)
   * note: See 'About the fit results' in analysis/experimental/README.md.

## Figure by figure

### Fig. 3 (Main): Synthetic data evaluation: example spectrum with sigma band (a), normalized residuals (b), sigma calibration (c), MSE distribution (d), amplitude correlation (e)

* made by `python analysis/figures/make_figures.py Fig3`, i.e. `cd analysis/synthetic && python 4_plot_mosaic.py --eval-run 2025-12-09_13-29-53 --save --no-show`
* lineage: `syn_mosaic`
* reads: (a)-(c) data/synthetic/saved_runs/2025-12-09_13-29-53/arrays; (d) data/synthetic/spectra/*/mse.txt (1000 spectra); (e) data/synthetic/spectra/*/global_amp_corr.csv (1000 spectra)
* note: Panels (b)-(e) are drawn from the saved synthetic data as in the paper. Panel (a) shows spectrum 00 of the saved evaluation run 2025-12-09_13-29-53; the paper shows a zoomed example that could not be identified among the saved ones. To show another example change 'file' (..._00.svg to ..._09.svg) or the run in the job 'syn_mosaic'.

### Fig. 4 (Main): Experimental validation: spectra with sigma band (a-c), decay fits (d, e), R1 dispersion (f), ML vs reference R1 (g)

* made by `python analysis/figures/make_figures.py Fig4`, i.e. `cd analysis/experimental && python 5_plot_spectra_decays_r1.py --save --no-show`
* lineage: `exp_integration`
* reads: (a)-(c) data/experimental/processing/prediction_example_300 (experiment 300, delay 0) and spectrum.ft (ppm axis); (d),(e) data/experimental/integration/decays/pred_alanine, pred_histidine; (f),(g) data/experimental/integration/dispersion/*.csv
* note: The paper figure was touched up after plotting (3.5 x 5.8 in vs 3.5 x 5.5 in here).

### Fig. 6 (Main): Raw vs DL-corrected R1 at 30 ms and 150 ms stabilization delay (a, b) and their uncertainties sigma(R1) (c, d)

* made by `python analysis/figures/make_figures.py Fig6`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: R1 tables of the four fit sets, data/experimental/fitting/{210_predictions,300_predictions,raw_210,raw_300}/global_fit_summary/*.csv

### Fig. S5 (SI): Field-dependent longitudinal relaxation of the H-beta proton of alanine: decay at every field

* made by `python analysis/figures/make_figures.py FigS5`, i.e. `cd analysis/experimental && python 5_plot_decays_per_field.py --kind pred`
* lineage: `exp_integration`
* reads: data/experimental/integration/decays/pred_alanine/*.csv

### Fig. S6 (SI): Field-dependent longitudinal relaxation (histidine window, 7.4-7.65 ppm): decay at every field

* made by `python analysis/figures/make_figures.py FigS6`, i.e. `cd analysis/experimental && python 5_plot_decays_per_field.py --kind pred`
* lineage: `exp_integration`
* reads: data/experimental/integration/decays/pred_histidine/*.csv

### Fig. S7 (SI): Field-dependent R1 of every peak, 150 ms stabilization delay: raw (a) and reconstructed (b)

* made by `python analysis/figures/make_figures.py FigS7`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: R1 tables of raw_210 and 210_predictions

### Fig. S8 (SI): Field-dependent R1 of every peak, 30 ms stabilization delay: raw (a) and reconstructed (b)

* made by `python analysis/figures/make_figures.py FigS8`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: R1 tables of raw_300 and 300_predictions

### Fig. S9 (SI): Decay curves of peaks 8 and 9 at all fields, raw spectrum, 150 ms stabilization delay

* made by `python analysis/figures/make_figures.py FigS9`, i.e. `cd analysis/experimental && python 5_plot_decay_overview.py --window region_3p90_4p20`
* lineage: `exp_fits`
* reads: data/experimental/fitting/raw_210/<run>__exp_<n>_T<field>T__region_3p90_4p20_*/{fit_params.json, per_delay_amplitudes.csv} (29 fields), the R1 table of the set, config.json / config_raw.json
* note: Peaks 8 (tryptophan H-alpha, triplet 4.08 ppm) and 9 (histidine H-alpha, quartet 4.01 ppm), window region_3p90_4p20. As the original visalise.py draws it, the points are the model values A0*exp(-R1*tau) from the fit parameters, the lines are the mono-exponential fits from the R1 table; the measured per-delay amplitudes (per_delay_amplitudes.csv) are not drawn.

### Fig. S10 (SI): Decay curves of peaks 8 and 9 at all fields, reconstructed spectrum, 150 ms stabilization delay

* made by `python analysis/figures/make_figures.py FigS10`, i.e. `cd analysis/experimental && python 5_plot_decay_overview.py --window region_3p90_4p20`
* lineage: `exp_fits`
* reads: data/experimental/fitting/210_predictions/<run>__exp_<n>_T<field>T__region_3p90_4p20_*/{fit_params.json, per_delay_amplitudes.csv} (29 fields), the R1 table of the set, config.json / config_raw.json
* note: Peaks 8 (tryptophan H-alpha, triplet 4.08 ppm) and 9 (histidine H-alpha, quartet 4.01 ppm), window region_3p90_4p20. As the original visalise.py draws it, the points are the model values A0*exp(-R1*tau) from the fit parameters, the lines are the mono-exponential fits from the R1 table; the measured per-delay amplitudes (per_delay_amplitudes.csv) are not drawn.

### Fig. S11 (SI): Decay curves of peaks 8 and 9 at all fields, raw spectrum, 30 ms stabilization delay

* made by `python analysis/figures/make_figures.py FigS11`, i.e. `cd analysis/experimental && python 5_plot_decay_overview.py --window region_3p90_4p20`
* lineage: `exp_fits`
* reads: data/experimental/fitting/raw_300/<run>__exp_<n>_T<field>T__region_3p90_4p20_*/{fit_params.json, per_delay_amplitudes.csv} (29 fields), the R1 table of the set, config.json / config_raw.json
* note: Peaks 8 (tryptophan H-alpha, triplet 4.08 ppm) and 9 (histidine H-alpha, quartet 4.01 ppm), window region_3p90_4p20. As the original visalise.py draws it, the points are the model values A0*exp(-R1*tau) from the fit parameters, the lines are the mono-exponential fits from the R1 table; the measured per-delay amplitudes (per_delay_amplitudes.csv) are not drawn.

### Fig. S12 (SI): Decay curves of peaks 8 and 9 at all fields, reconstructed spectrum, 30 ms stabilization delay

* made by `python analysis/figures/make_figures.py FigS12`, i.e. `cd analysis/experimental && python 5_plot_decay_overview.py --window region_3p90_4p20`
* lineage: `exp_fits`
* reads: data/experimental/fitting/300_predictions/<run>__exp_<n>_T<field>T__region_3p90_4p20_*/{fit_params.json, per_delay_amplitudes.csv} (29 fields), the R1 table of the set, config.json / config_raw.json
* note: Peaks 8 (tryptophan H-alpha, triplet 4.08 ppm) and 9 (histidine H-alpha, quartet 4.01 ppm), window region_3p90_4p20. As the original visalise.py draws it, the points are the model values A0*exp(-R1*tau) from the fit parameters, the lines are the mono-exponential fits from the R1 table; the measured per-delay amplitudes (per_delay_amplitudes.csv) are not drawn.

### Fig. S13 (SI): Peak-resolved R1 correlation 150 ms vs 30 ms, raw spectra

* made by `python analysis/figures/make_figures.py FigS13`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: R1 tables of raw_210 and raw_300

### Fig. S14 (SI): Peak-resolved R1 correlation 150 ms vs 30 ms, predicted spectra

* made by `python analysis/figures/make_figures.py FigS14`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: R1 tables of 210_predictions and 300_predictions

### Fig. S15 (SI): Fitted errors of R1 from the raw and reconstructed spectra

* made by `python analysis/figures/make_figures.py FigS15`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: R1 tables of the four fit sets

### Fig. S16 (SI): R1 correlation 150 ms vs 30 ms, linear and log-log, raw and predicted

* made by `python analysis/figures/make_figures.py FigS16`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: R1 tables of the four fit sets

### Extra-01 (Extra): Fitted amplitudes, target vs predicted (correlation, MAE band)

* made by `python analysis/figures/make_figures.py Extra-01`, i.e. `cd analysis/synthetic && python 4_plot_statistics.py --save --no-show`
* lineage: `syn_stats`
* reads: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv (1000 spectra)

### Extra-02 (Extra): Absolute amplitude error vs target (2D histogram)

* made by `python analysis/figures/make_figures.py Extra-02`, i.e. `cd analysis/synthetic && python 4_plot_statistics.py --save --no-show`
* lineage: `syn_stats`
* reads: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv (1000 spectra)

### Extra-03 (Extra): Amplitude residuals (histogram)

* made by `python analysis/figures/make_figures.py Extra-03`, i.e. `cd analysis/synthetic && python 4_plot_statistics.py --save --no-show`
* lineage: `syn_stats`
* reads: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv (1000 spectra)

### Extra-04 (Extra): QQ plot of the amplitude residuals

* made by `python analysis/figures/make_figures.py Extra-04`, i.e. `cd analysis/synthetic && python 4_plot_statistics.py --save --no-show`
* lineage: `syn_stats`
* reads: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv (1000 spectra)

### Extra-05 (Extra): Residual vs predicted amplitude (homoscedasticity)

* made by `python analysis/figures/make_figures.py Extra-05`, i.e. `cd analysis/synthetic && python 4_plot_statistics.py --save --no-show`
* lineage: `syn_stats`
* reads: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv (1000 spectra)

### Extra-06 (Extra): Cumulative distribution of the absolute amplitude errors

* made by `python analysis/figures/make_figures.py Extra-06`, i.e. `cd analysis/synthetic && python 4_plot_statistics.py --save --no-show`
* lineage: `syn_stats`
* reads: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv (1000 spectra)

### Extra-07 (Extra): Bland-Altman plot of the amplitudes

* made by `python analysis/figures/make_figures.py Extra-07`, i.e. `cd analysis/synthetic && python 4_plot_statistics.py --save --no-show`
* lineage: `syn_stats`
* reads: data/synthetic/spectra/*/global_amp_corr.csv, global_r2_corr.csv (1000 spectra)

### Extra-08 (Extra): One synthetic spectrum: HF and vibrated input, target, prediction, residual, sigma band

* made by `python analysis/figures/make_figures.py Extra-08`, i.e. `cd analysis/synthetic && python 4_plot_single_spectrum.py --save --no-show`
* lineage: `syn_mosaic`
* reads: data/synthetic/single_spectrum/1.0

### Extra-09 (Extra): NMRD profile: R1 vs field, shuttled input vs ML

* made by `python analysis/figures/make_figures.py Extra-09`, i.e. `cd analysis/experimental && python 5_plot_nmrd.py --save --no-show`
* lineage: `exp_integration`
* reads: data/experimental/integration/dispersion/*.csv

### Extra-10 (Extra): Decay curves of H-beta-alanine at all fields, shuttled input (no ML)

* made by `python analysis/figures/make_figures.py Extra-10`, i.e. `cd analysis/experimental && python 5_plot_decays_per_field.py --kind raw`
* lineage: `exp_integration`
* reads: data/experimental/integration/decays/raw_*/*.csv

### Extra-11 (Extra): Decay curves of the histidine window at all fields, shuttled input (no ML)

* made by `python analysis/figures/make_figures.py Extra-11`, i.e. `cd analysis/experimental && python 5_plot_decays_per_field.py --kind raw`
* lineage: `exp_integration`
* reads: data/experimental/integration/decays/raw_*/*.csv

### Extra-12 (Extra): R1 correlation 210 vs 300: raw (a) and predicted (b)

* made by `python analysis/figures/make_figures.py Extra-12`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: data/experimental/fitting/ (R1 tables and fit folders)

### Extra-13 (Extra): R1 210 vs 300, raw fits, all peaks

* made by `python analysis/figures/make_figures.py Extra-13`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: data/experimental/fitting/ (R1 tables and fit folders)

### Extra-14 (Extra): R1 210 vs 300, raw fits, log-log with MPD bands

* made by `python analysis/figures/make_figures.py Extra-14`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: data/experimental/fitting/ (R1 tables and fit folders)

### Extra-15 (Extra): R1 210 vs 300, raw fits, per peak (compact)

* made by `python analysis/figures/make_figures.py Extra-15`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: data/experimental/fitting/ (R1 tables and fit folders)

### Extra-16 (Extra): R1 210 vs 300, raw fits, normalised residual histogram

* made by `python analysis/figures/make_figures.py Extra-16`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: data/experimental/fitting/ (R1 tables and fit folders)

### Extra-17 (Extra): Correlation of the R1 fit errors sigma(R1): raw vs predicted, 4 cases

* made by `python analysis/figures/make_figures.py Extra-17`, i.e. `cd analysis/experimental && python 5_plot_r1_figures.py all`
* lineage: `exp_fits`
* reads: data/experimental/fitting/ (R1 tables and fit folders)

### Extra-18 (Extra): Decay curves of every peak of every fit window, all fields, all four fit sets (580 files)

* made by `python analysis/figures/make_figures.py Extra-18`, i.e. `cd analysis/experimental && python 5_plot_decays_per_window.py all`
* lineage: `exp_fits`
* reads: data/experimental/fitting/ (R1 tables and fit folders)

### Extra-19 (Extra): Decay overview (all fields in one figure) for every fit window of the four fit sets (28 files)

* made by `python analysis/figures/make_figures.py Extra-19`, i.e. `cd analysis/experimental && python 5_plot_decay_overview.py`
* lineage: `exp_fits`
* reads: data/experimental/fitting/ (R1 tables and fit folders)
