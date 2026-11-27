#!/usr/bin/env python3
"""Choose lambda0 on the calibration FIDs.

    python 0_select_lambda.py --method fiddle|phase_only|rcrd_complex|rcrd_phase   [--no-show] [--no-save]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import step0_select_lambda

if __name__ == "__main__":
    step0_select_lambda("hf_ref")
