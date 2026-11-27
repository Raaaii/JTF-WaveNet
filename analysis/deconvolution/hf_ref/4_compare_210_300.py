#!/usr/bin/env python3
"""R1 of the 150 ms sample against the 30 ms sample, raw and corrected.

    python 4_compare_210_300.py --method fiddle|phase_only|rcrd_complex|rcrd_phase   [--no-show] [--no-save]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import step4_r1

if __name__ == "__main__":
    step4_r1("hf_ref")
