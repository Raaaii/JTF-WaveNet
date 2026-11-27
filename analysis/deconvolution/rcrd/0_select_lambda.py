#!/usr/bin/env python3
"""Choose lambda0 on the calibration FIDs.

    python 0_select_lambda.py [--variant complex|phase]   [--no-show] [--no-save]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import step0_select_lambda

if __name__ == "__main__":
    step0_select_lambda("rcrd")
