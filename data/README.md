# data/: all the data

This is the only place with data. Scripts read from here and never write to it; results of a run go to `outputs/`.

```
data/
├── raw/experimental/                       NMRPipe-processed FIDs (not in git: `python scripts/download_zenodo_data.py fids` fetches the organized FIDs from Zenodo)
│   ├── organized_fids_210_239/             150 ms sample: vd210 ... vd238, each with fid_phased.fid, plus hf.fid
│   ├── organized_fids_300-329/             30 ms sample:  vd300 ... vd328, each with fid_phased.fid, plus hf.fid
│   ├── bruker/<n>/                         only if you add the Bruker folders (input of 1a_nmrpipe.sh)
│   └── phased_fids/<n>/                    only if you run 1a_nmrpipe.sh (input of 1b_organize_fids.py)
├── experimental/
│   ├── processing/
│   │   ├── predictions_all_fields/         the network arrays for ALL 58 experiments (see below)
│   │   ├── prediction_example_300/         experiment 300, delay 0, ckpt-214 output: the spectrum of Fig. 4 (a-c)
│   │   ├── spectrum.ft                     the ppm axis
│   │   └── fields.txt                      magnetic field of each experiment
│   ├── integration/                        peak areas turned into decay curves and R1 dispersion (alanine, histidine; raw and predicted)
│   └── fitting/                            saved peak-model fit results: raw_210, raw_300, 210_predictions, 300_predictions
│                                           (r1_decay_fits_*.csv in each global_fit_summary/ is what the R1 figures read)
└── synthetic/
    ├── spectra/<n>.0/                      results of the 1000 simulated spectra (mse.txt, fit CSVs); folder 1.0 is complete
    └── saved_runs/<run>/arrays/            saved evaluation batches: inputs, targets, predictions with sigma (Fig. 3 a-c)
```

## The network arrays: `processing/predictions_all_fields/`

1856 files named `<kind>_vd<experiment>_idx<delay>.npy`:

| part | values |
|---|---|
| `kind` | `hf` clean high-field spectrum, `nf` measured vibration-distorted spectrum (network input), `pred` network output, `sigma` its uncertainty |
| `experiment` | 210 to 238 (150 ms sample) and 300 to 328 (30 ms sample); `210+k` and `300+k` are the same field |
| `idx` | relaxation delay 0 to 7 (the delay times are in `analysis/config.json`, section `integration` → `decay_times_s`) |

4 kinds × 29 experiments × 8 delays × 2 samples = 1856. Each file is 4096 points × (real, imaginary), float32, frequency domain.
Which checkpoint produced these particular `pred_`/`sigma_` files is not recorded; `analysis/figures/PROVENANCE.md` states what is known. `2_predict.py` writes the same four arrays (with the delay in ms in the file name; `3_integrate.py` reads both naming styles).

## Where does this come from?

```
Bruker -> (1a_nmrpipe.sh) -> phased FIDs -> (1b_organize_fids.py) -> organized_fids_*   -> (2_predict.py) -> predictions_all_fields
                                                                                          -> (3_integrate.py) -> integration/ -> fitting/ -> figures
```

Every step is explained in [`analysis/README.md`](../analysis/README.md). To run stages 1a and 1b yourself, put the Bruker experiment folders (each with its `ser`) in `data/raw/experimental/bruker/<n>/`.
