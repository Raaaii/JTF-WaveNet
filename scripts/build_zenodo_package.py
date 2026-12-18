#!/usr/bin/env python3
"""Maintainers only: build the corrected data.zip for the next Zenodo version (reviewers never need this).

    python scripts/build_zenodo_package.py [--out ~/Desktop/zenodo_upload]

Streams what it keeps out of the published zip (no 7.4 GB download) and adds the local files:
  - network arrays come from this repository (data/experimental/processing/predictions_all_fields, the numbers of the paper), not from the old zip:
    exp_data_tstab30ms = experiments 300-328, exp_data_tstab150ms = 210-238 (the old zip had the two labels swapped and different pred_ files for 300-328)
  - raw_experiemntal_data is renamed raw_experimental_data
  - raw Bruker folders and syn_data are copied unchanged; all old checkpoints are dropped
  - added: checkpoints/ckpt-214 (+ checkpoint file) and organized_fids_* (with hf.fid)
"""
import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

from download_zenodo_data import RECORD, ROOT, RemoteFile

import io

RENAME = {"data/raw_experiemntal_data/": "data/raw_experimental_data/"}
KEEP = ("data/syn_data/",) + tuple(RENAME)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/Desktop/zenodo_upload")
    out = Path(ap.parse_args().out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    f = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORD}"))["files"][0]
    src = zipfile.ZipFile(io.BufferedReader(RemoteFile(f["links"]["self"]), 1 << 22))
    dst = out / "data.zip"
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        members = [i for i in src.infolist() if not i.is_dir() and i.filename.startswith(KEEP) and not i.filename.endswith(".DS_Store")]
        for k, m in enumerate(members):
            name = m.filename
            for a, b in RENAME.items():
                if name.startswith(a):
                    name = b + name[len(a):]
                    break
            z.writestr(name, src.read(m.filename))
            if k % 500 == 0:
                print(f"{k}/{len(members)}", flush=True)
        arr = ROOT / "data/experimental/processing/predictions_all_fields"
        for p in sorted(arr.glob("*.npy")):
            exp = int(p.name.split("_vd")[1].split("_")[0])
            z.write(p, f"data/exp_data_tstab{'30' if exp >= 300 else '150'}ms/{p.name}")
        ck = ROOT / "checkpoints"
        for n in ("ckpt-214.index", "ckpt-214.data-00000-of-00001"):
            z.write(ck / n, f"data/checkpoints/{n}", zipfile.ZIP_STORED)
        z.writestr("data/checkpoints/checkpoint", 'model_checkpoint_path: "ckpt-214"\nall_model_checkpoint_paths: "ckpt-214"\n')
        for d in sorted((ROOT / "data/raw/experimental").glob("organized_fids_*")):
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.name != ".DS_Store":
                    z.write(p, f"data/{d.name}/{p.relative_to(d)}")
    h = hashlib.md5()
    with open(dst, "rb") as fh:
        while c := fh.read(1 << 24):
            h.update(c)
    (out / "data.zip.md5").write_text(f"{h.hexdigest()}  data.zip\n")
    print("wrote", dst, f"{dst.stat().st_size / 1e9:.2f} GB", "md5", h.hexdigest())


if __name__ == "__main__":
    main()
