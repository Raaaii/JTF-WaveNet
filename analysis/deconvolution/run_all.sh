#!/bin/bash
# Run approaches without windows. From the repository root:
#   bash analysis/deconvolution/run_all.sh                      # all eight approaches, then the comparison figures (several hours)
#   bash analysis/deconvolution/run_all.sh fiddle phase_only    # only these
# Approaches: fiddle phase_only rcrd_complex rcrd_phase  and the same with _hf (line width from the high-field spectrum).
set -e
cd "$(dirname "$0")"
# the input FIDs (organized FIDs + hf.fid) come from Zenodo; fetched once if missing
for D in organized_fids_300-329 organized_fids_210_239; do
  if [ ! -f ../../data/raw/experimental/$D/hf.fid ]; then
    echo "Input FIDs not found, downloading them from Zenodo (76 MB) ..."
    python ../../scripts/download_zenodo_data.py fids
    break
  fi
done
KEYS=${@:-fiddle phase_only rcrd_complex rcrd_phase fiddle_hf phase_only_hf rcrd_complex_hf rcrd_phase_hf}
for K in $KEYS; do
  case $K in
    fiddle|phase_only) D=$K; A="" ;;
    rcrd_complex|rcrd_phase) D=rcrd; A="--variant ${K#rcrd_}" ;;
    *_hf) D=hf_ref; A="--method ${K%_hf}" ;;
    *) echo "unknown approach $K"; exit 1 ;;
  esac
  echo "=== $K"
  (cd $D
   case $K in rcrd_*) python 0_select_lambda.py $A --no-show ;; esac
   python 1_deconvolve.py $A --no-show
   python 1_deconvolve.py $A --sample 210 --no-show
   python 3_check_other_peaks.py $A --no-show
   python 4_compare_210_300.py $A --no-show)
done
if [ -z "$1" ]; then
  (cd figures; python 1_summary_table.py --no-show; python 2_reference_and_kernel_figure.py --no-show; python 3_amplitude_correlation.py --no-show; python 4_r1_correlation.py --no-show; python 5_sigma_isolated_overlapped.py --no-show)
fi
