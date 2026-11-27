#!/bin/bash
# Experimental analysis from the saved predictions to every figure, saved as SVG in a NEW run folder.
# (Stages 1-2, NMRPipe and the network, need the raw data and the checkpoint; run them separately, see analysis/README.md.)
#
#   bash analysis/experimental/run_all.sh                          # 3 integrate (shipped predictions), 4 fit stage, 5 all plots
#   bash analysis/experimental/run_all.sh final_figure profiles    # 4 fit stage + only these R1 figures
#   bash analysis/experimental/run_all.sh decays                   # 4 fit stage + only the decay figures
set -e
cd "$(dirname "$0")"

python 4_fit.py
RUN=$(ls -d "$(python -c 'import sys; sys.path.insert(0, ".."); from lib.common import load_cfg; print(load_cfg("fitting")["runs_dir"])')"/*/ | tail -1)

FIGS=(); DECAYS=0
for a in "$@"; do if [ "$a" = "decays" ]; then DECAYS=1; else FIGS+=("$a"); fi; done
if [ $# -eq 0 ]; then FIGS=(all); DECAYS=1; fi

if [ ${#FIGS[@]} -gt 0 ]; then python 5_plot_r1_figures.py "${FIGS[@]}" --run "$RUN"; fi
if [ $DECAYS -eq 1 ]; then python 5_plot_decays_per_window.py all --run "$RUN"; python 5_plot_decay_overview.py --run "$RUN"; fi
echo "Done. Everything is in $RUN"
