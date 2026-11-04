# data/: the only place with data (read-only)

```
data/
  synthetic/
    spectra/<n>.0/            results of the 1000 synthetic spectra (mse.txt, fit CSVs); folder 1.0 is complete (inputs, targets, predictions)
    saved_runs/<run>/arrays/  saved evaluation batches (inputs, targets, predictions with sigma)
  experimental/
    processing/               stage 2: spectrum.ft (ppm axis), fields.txt, predictions_all_fields/ (pred_/nf_ of 29 fields, earlier model),
                              prediction_example_300/ (experiment 300, delay 0, with sigma, current model)
    integration/              stage 3: decays/ and dispersion/ (the saved results of the integration)
    fitting/                  stage 4: saved peak-model fit results (R1 tables and fit folders of four sets)
  raw/                        NOT in git: Bruker raw data and phased FIDs (see data/raw/README.md)
```

Scripts only read from here. Results of a run go to `outputs/`.
