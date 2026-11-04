# data/raw: raw and phased data (NOT in git)

This folder is git-ignored. It holds the data that the figures are ultimately derived from, but that is too large for the repository:

```
data/raw/experimental/
    bruker/<n>/ser ...                 Bruker experiment folders (raw data)                     -> analysis/experimental/1a_nmrpipe.sh
    phased_fids/<n>/fid_phased.fid     phased FIDs written by NMRPipe                           -> analysis/experimental/1b_organize_fids.py
    organized_fids_<range>/vd<n>/fid_phased.fid   + hf.fid   the layout the network reads      -> analysis/experimental/2_predict.py
```

The shipped results derived from these files are in `data/experimental/` (see `analysis/README.md`). Place a copy of the raw / phased data here
to run stages 1 and 2 yourself.
