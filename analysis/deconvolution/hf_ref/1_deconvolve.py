#!/usr/bin/env python3
"""Correct every FID of the 30 ms sample (add --sample 210 for the 150 ms sample).

    python 1_deconvolve.py --method fiddle|phase_only|rcrd_complex|rcrd_phase   [--no-show] [--no-save]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import step1_deconvolve

if __name__ == "__main__":
    step1_deconvolve("hf_ref")
