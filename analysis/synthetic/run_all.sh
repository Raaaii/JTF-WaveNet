#!/bin/bash
# Whole synthetic analysis on a NEW run folder (nothing existing is overwritten).
#
#   N=500 bash analysis/synthetic/run_all.sh          # 1 generate, 2 predict, 3 fit, 4 plot
set -e
cd "$(dirname "$0")"
: "${N:?set N, the number of spectra to generate, e.g. N=500 bash run_all.sh}"

python 1_generate.py --n "$N"                                    # 1) new run folder with N spectra
RUN=$(ls -d "$(python -c 'import sys; sys.path.insert(0, ".."); from lib.common import load_cfg; print(load_cfg("synthetic")["runs_dir"])')"/*/ | tail -1)
python 2_predict.py --run "$RUN"                                 # 2) model predictions (needs the checkpoint)
python 3_fit.py --run "$RUN"                                     # 3) group + global fits
python 4_plot_statistics.py --run "$RUN" --save --no-show                       # 4) statistics
python 4_plot_mosaic.py --run "$RUN" --save --no-show                           #    5-panel figure
echo "Done. Everything is in $RUN"
