# Figures of the manuscript

One command draws every main-text and SI figure from the data shipped in `data/` (no model, checkpoint or raw data needed, about 1 minute).
Figure numbers are the numbers in the manuscript.

```bash
python analysis/figures/make_figures.py list          # all figures, with number and title
python analysis/figures/make_figures.py paper         # all main-text and SI figures
python analysis/figures/make_figures.py Fig.6 S5 S13  # only the ones you name
python analysis/figures/make_figures.py explain Fig.6 # raw data -> processing -> fit -> this figure
```

Output: a **new** folder `outputs/figures/<date_time>/` with `Main/`, `SI/` (and `Extra/` for figures not in the manuscript), one SVG per figure
(e.g. `FigS5__decays_alanine_Hbeta.svg`), and `INDEX.md` listing each figure and the command that draws it. Nothing is overwritten.
