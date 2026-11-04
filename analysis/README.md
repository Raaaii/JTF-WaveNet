# Analysis: from raw data to every figure

Everything that turns data into the figures of the manuscript lives here. There are two analyses, **synthetic** (spectra with known peaks) and
**experimental** (real spectra at many magnetic fields), and each is a short chain of numbered scripts:
**raw data → processing → fitting → analysis → plotting**.

```
analysis/
  config.json            ONE config: where data / outputs / checkpoints live, and every setting of every stage
  lib/                   ONE shared helper module (config, run folders, FT helpers)
  synthetic/             1_generate  2_predict  3_fit  4_plot_*              (README.md)
  experimental/          1a_nmrpipe 1b_organize  2_predict  3_integrate  4_fit  5_plot_*   (README.md)
  figures/               make_figures.py: every main-text and SI figure, and the chain from raw data to each (README.md)
data/                    the ONLY place with shipped data (read-only)
outputs/                 the ONLY place anything is written (git-ignored); every run gets a NEW timestamped folder
```

## Start here

Run everything from the repository root, after `pip install -e .`.

**1. I just want the figures** (nothing else needed: no checkpoint, no raw data, about 1 minute)

```bash
python analysis/figures/make_figures.py list          # all figures, with their number in the manuscript (Fig. 3, Fig. S5, ...)
python analysis/figures/make_figures.py paper         # all main-text and SI figures
python analysis/figures/make_figures.py Fig.6 S5      # only the ones you name
```

The figures (SVG) are in a new folder `outputs/figures/<date_time>/`, split into `Main/` and `SI/`, with an `INDEX.md` that lists them.
Nothing is overwritten: every run makes a new folder, and the shipped results in `data/` are never touched.

**2. Where does a figure come from?**

```bash
python analysis/figures/make_figures.py explain Fig.6    # raw data -> processing -> fit -> this figure, and what is re-runnable
```

**3. I want to look at a figure on screen, or draw just one of them**

Every plotting script is small and can be run on its own, e.g. `python analysis/experimental/5_plot_nmrd.py --help`
(list of all scripts in `experimental/README.md` and `synthetic/README.md`).

**4. I want to run the analysis on my own data** (needs the checkpoint, see below)

```bash
# experimental: Bruker data in data/raw/experimental/bruker/  ->  NMRPipe  ->  network  ->  integrate  ->  plots
bash analysis/experimental/1a_nmrpipe.sh 300 328
python analysis/experimental/1b_organize_fids.py
python analysis/experimental/2_predict.py
python analysis/experimental/3_integrate.py --predictions-dir outputs/experimental/predictions/<folder>
# synthetic: simulate spectra -> network -> fit -> plots
N=500 bash analysis/synthetic/run_all.sh          # N = number of spectra
```

Every step writes a **new** folder in `outputs/` and prints where. The peak-model fit of the experimental data is not re-run: `4_fit.py`
copies the saved results (see `experimental/README.md`).

## The stages


|                  | Experimental                                                                                                                              | Synthetic                                                    |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| **1 Raw data**   | `1a_nmrpipe.sh` Bruker data → phased FIDs; `1b_organize_fids.py`                                                                         | `1_generate.py` simulate spectra with known peaks            |
| **2 Processing** | `2_predict.py` network output for every field and delay                                                                                   | `2_predict.py` network output for every spectrum             |
| **3 Analysis**   | `3_integrate.py` peak integrals → decays → R1 dispersion (`3_preview_integration.py` / `3_view_integration.py` show what is integrated) | `3_fit.py` fit the known peak model to prediction and target |
| **4 Fitting**    | `4_fit.py` peak-model fit of every window and field (**saved results**, see experimental/README.md)                                       |                                                              |
| **5 Plotting**   | `5_plot_*.py` every figure                                                                                                                | `4_plot_*.py` every figure                                   |

Every script prints what it reads and writes, accepts `--help`, and can be run on its own. `run_all.sh` in each folder runs the chain.

## Where the data is


| Folder                           | Content                                                                     | In git                                       |
| -------------------------------- | --------------------------------------------------------------------------- | -------------------------------------------- |
| `data/raw/`                      | Bruker raw data, phased FIDs, organized FIDs (stage 1 input)                | **no** (too large; see `data/raw/README.md`) |
| `data/experimental/processing/`  | `spectrum.ft`, `fields.txt`, the network predictions that the analysis uses | yes                                          |
| `data/experimental/integration/` | decay curves and R1 dispersion of alanine and histidine                     | yes                                          |
| `data/experimental/fitting/`     | saved peak-model fit results (R1 tables, fit parameters)                    | yes                                          |
| `data/synthetic/`                | results of the 1000 synthetic spectra, saved evaluation runs                | yes                                          |
| `checkpoints/`                   | trained networks (needed for the`2_predict.py` stages)                      | **no**                                       |
| `outputs/`                       | everything generated by a run                                               | **no**                                       |

Nothing writes into `data/` (the scripts refuse to). To use other locations change the `paths` section of `config.json`.

## Checkpoint (trained network): where to put it

The trained network is **not in git** (7 GB). You need it only for the prediction stages (`2_predict.py`, synthetic and experimental); every figure can be drawn without it.

1. Download the checkpoint (link: *to be added, e.g. Zenodo*).
2. Put its files **directly** in the folder `checkpoints/` in the repository root:

```
JTF-WaveNet/
  checkpoints/
    checkpoint                          <- text file naming the latest one ("ckpt-214")
    ckpt-214.index
    ckpt-214.data-00000-of-00001
```

The scripts restore the latest checkpoint named in the file `checkpoint`; the one used for all results is `ckpt-214`. Check your download:

```
shasum -a 256 checkpoints/ckpt-214.index                   # 32ad96ddde674c3323473abef3521cdc6b1df5259c9e4d7ce568f05d9a2b9cd4
shasum -a 256 checkpoints/ckpt-214.data-00000-of-00001     # c9a4fbc42dcbb175290dca46e132c21677f9e9ff8ea94b5bb855bf8cf6a9e5ea
```

To keep the checkpoint somewhere else, change `"checkpoints"` under `paths` in `analysis/config.json`.

## The rules

1. **One config.** `analysis/config.json` has one section per stage (`synthetic`, `processing`, `integration`, `fitting`). Paths are written once, with
   the names `{data}`, `{outputs}`, `{checkpoints}`. No script contains a file path.
2. **Nothing is overwritten.** Every run (generate, predict, integrate, fit stage, every plot) writes into a new timestamped folder under `outputs/`.
3. **Figures are drawn from saved results.** That is what makes them exactly reproducible; which stages can be re-run and which are saved results is
   stated per figure (`make_figures.py explain <figure>`, `analysis/figures/PROVENANCE.md`).
