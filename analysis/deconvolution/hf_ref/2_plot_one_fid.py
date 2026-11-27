#!/usr/bin/env python3
"""Plot one FID: reference, kernel, whole spectrum, two other peaks, before and after.

    python 2_plot_one_fid.py --method fiddle|phase_only|rcrd_complex|rcrd_phase   [--no-show] [--no-save]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import step2_plot_one

if __name__ == "__main__":
    step2_plot_one("hf_ref")
