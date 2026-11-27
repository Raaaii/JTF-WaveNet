#!/usr/bin/env python3
"""Check the correction on peaks that were not used for the kernel.

    python 3_check_other_peaks.py [--variant complex|phase]   [--no-show] [--no-save]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import step3_check

if __name__ == "__main__":
    step3_check("rcrd")
