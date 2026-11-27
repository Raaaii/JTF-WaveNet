# JTF-WaveNet

A neural network that cleans up NMR spectra. It takes two spectra of the same sample, a clean high-field one (HF) and a low-field one that is distorted by sample vibration (NF), and returns a corrected spectrum **and** an uncertainty (σ) for every point. It works on the complex spectrum in both the time and the frequency domain, hence "JTF".

This repository holds the model, the code to train it, and everything needed to reproduce the figures of the manuscript.

## If you are a reviewer, start here

| You want to... | Do this | You need |
|---|---|---|
| **See every figure of the paper** | `python analysis/figures/make_figures.py paper` | just `pip install -e .` (about 1 minute) |
| **Know where a figure's numbers come from** | `python analysis/figures/make_figures.py explain Fig.6` | same |
| **Find the data** | open [`data/README.md`](data/README.md) | |
| **Re-run the pipeline on the raw NMR data** | follow [`analysis/README.md`](analysis/README.md) | the checkpoint (see below) |
| **Train the network yourself** | see "Training" at the bottom of this page | nothing, the training spectra are simulated |

All results behind the figures are shipped in `data/`, so figures need no model and no raw data. Scripts never write into `data/`. Everything a script produces goes to a **new, time-stamped folder in `outputs/`**, so nothing you already have is ever overwritten.

## What is where

```
JTF-WaveNet/
├── README.md               this page
├── analysis/               every script that turns data into a figure (README inside)
│   ├── config.json         the ONE config: all paths and settings
│   ├── experimental/       real data:   NMRPipe -> network -> integrate -> fit -> plots
│   ├── synthetic/          simulated:   generate -> network -> fit -> plots
│   ├── deconvolution/      a non-ML comparison method (reference deconvolution)
│   └── figures/            make_figures.py = one command for every figure
├── data/                   all the data (README inside)
│   ├── raw/                NMRPipe-processed FIDs of the experiments
│   ├── experimental/       network arrays, integration and fit results
│   └── synthetic/          results for the 1000 simulated spectra
├── outputs/                whatever you run lands here (not in git)
├── checkpoints/            trained network weights (not in git, about 7 GB)
├── src/jtf_wavenet/        the model code
├── train/  configs/        training runs and default settings
└── scripts/                small sanity checks (look at the signal, model shapes, evaluate a checkpoint)
```

## The experimental data in one picture

Two samples were measured at **29 magnetic fields** each, with **8 relaxation delays** per field.
Experiments **210 to 238** are the **150 ms** sample, **300 to 328** the **30 ms** sample. Experiment `210+k` and `300+k` share a field (list in `data/experimental/processing/fields.txt`).

```
Bruker data          data/raw/experimental/bruker/<n>/                      <- you add this (not shipped)
   | bash analysis/experimental/1a_nmrpipe.sh 210 238        (NMRPipe scripts: analysis/experimental/nmrpipe/)
   v
phased FIDs          data/raw/experimental/phased_fids/<n>/fid_phased.fid
   | python analysis/experimental/1b_organize_fids.py        (just copies them into one tidy layout)
   v
organized FIDs       data/raw/experimental/organized_fids_210_239/vd<n>/fid_phased.fid   + hf.fid   <- shipped
                     data/raw/experimental/organized_fids_300-329/vd<n>/fid_phased.fid   + hf.fid
   | python analysis/experimental/2_predict.py              (the network; needs checkpoints/)
   v
network arrays       hf_ nf_ pred_ sigma_   vd<n>_idx<0-7>.npy              <- shipped in data/experimental/processing/
   | python analysis/experimental/3_integrate.py            (peak areas -> decays -> R1)
   v
R1 vs field          data/experimental/integration/   and   data/experimental/fitting/   <- shipped
   | python analysis/figures/make_figures.py paper
   v
figures              outputs/figures/<date_time>/{Main,SI}/*.svg
```

The four arrays per experiment and delay: `hf` is the clean high-field spectrum, `nf` is the measured, vibration-distorted spectrum (the network input), `pred` is the network output and `sigma` its uncertainty. Every array is 4096 points × (real, imaginary), float32, in the frequency domain.

## Install

```bash
git clone https://github.com/Raaaii/JTF-WaveNet.git && cd JTF-WaveNet
python3.10 -m venv .venv && source .venv/bin/activate        # Windows: py -3.10 -m venv .venv ; .venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -e .                                              # Apple Silicon: pip install -e ".[mac]"
python -c "import jtf_wavenet; print('ok')"
```

Optional extras: `".[dev]"`, `".[viz]"`, `".[ml]"`, `".[tracking]"`, `".[apps]"`.

## The checkpoint (only needed to run the network yourself)

The trained weights are too big for git. Put the files directly in `checkpoints/`:
`checkpoint`, `ckpt-214.index`, `ckpt-214.data-00000-of-00001` (ckpt-214 is the one behind all results; hashes are in `analysis/README.md`). A different folder can be set in `analysis/config.json` under `paths`.

## Using the model on your own spectra

- **Input**: `[batch, 4096, 2, 2]` = points × (real, imaginary) × (HF spectrum, NF spectrum), normalised (`2_predict.py` does this for you).
- **Output**: the corrected spectrum `[batch, 4096, 2]` and σ `[batch, 4096, 2]`. Both are in the frequency domain; apply an inverse FFT if you want the FID.
- The easiest way is to put your NMRPipe-phased FIDs in the layout above and run `2_predict.py`.

## Training

Training uses simulated spectra, so no data is needed. Every run has its own folder:

```bash
mkdir -p train/RUN_001
cp configs/default_generator.json train/RUN_001/config.json     # ALL simulation settings live in this one file
python train/RUN_001/train.py                                   # runs stage 1; edit main(stage="stage2") for stage 2
```

- **Stage 1** trains the corrected spectrum with a mean-squared-error loss. **Stage 2** freezes that and trains the uncertainty branch.
- Outputs (checkpoints, logs) are written inside `train/RUN_001/outputs/`.
- Nothing numeric is hard-coded in `src/`; peak numbers, vibration, noise, windowing and baseline are all in the JSON.
- To evaluate a checkpoint on freshly simulated spectra: `python scripts/eval.py --stage stage2 --binning soft --ckpt checkpoints/stage2 --output_dir runs/<name>` (all options are listed at the bottom of `scripts/eval.py`).

## Authors, citation, license

[Rajka Pejanovic](https://www.github.com/raaaii) and [Lucas Siemons](https://www.github.com/l-siemons). MIT License.

```bibtex
@software{jtf_wavenet,
  title  = {Joint time-frequency WaveNet architecture for signal processing: application to vibration artifact suppression in high resolution relaxometry experiments},
  author = {R. Pejanovic, L. Siemons, A. Ruda, V. Thalakottoor, G. Bouvignies, P. Pelupessy, J. A. Villanueva-Garibay, D. F. Hansen, and F. Ferrage},
  year   = {2026},
  url    = {https://github.com/Raaaii/JTF-WaveNet}
}
```
