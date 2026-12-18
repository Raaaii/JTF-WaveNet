#!/usr/bin/env python3
"""Download data from the Zenodo record and put it where the scripts read it (stdlib only, run from anywhere).

    python scripts/download_zenodo_data.py --list                  # what the record contains
    python scripts/download_zenodo_data.py fids                    # organized FIDs + hf.fid (76 MB) -> data/raw/experimental/organized_fids_*/ (input of analysis/deconvolution)
    python scripts/download_zenodo_data.py bruker                  # raw Bruker folders (~135 MB) -> data/raw/experimental/bruker/<n>/
    python scripts/download_zenodo_data.py checkpoint --ckpt 504   # one checkpoint (~270 MB) -> checkpoints/

The record is one 7.4 GB zip. Only the files you ask for are fetched (HTTP range requests), never the whole zip.
Existing files are skipped. Everything else the analysis needs (network arrays, fit results, organized FIDs) is already in this repository.
"""
import argparse
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

RECORD = "25373687"
ROOT = Path(__file__).resolve().parents[1]
RAW = "raw_experimental_data"


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of a URL using range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, buf):
        end = min(self.pos + len(buf), self.size) - 1
        if self.pos > end:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req).read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip():
    import zipfile
    meta = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORD}"))
    f = meta["files"][0]
    print(f"Zenodo {RECORD}: {f['key']} ({f['size'] / 1e9:.1f} GB), reading its index ...")
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(f["links"]["self"]), 1 << 22))


def extract(z, members, dest_of):
    members = [m for m in members if not m.is_dir()]
    total = sum(m.file_size for m in members)
    print(f"{len(members)} files, {total / 1e6:.0f} MB")
    done = 0
    for m in members:
        out = dest_of(m.filename)
        done += m.file_size
        if out.exists() and out.stat().st_size == m.file_size:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with z.open(m) as src, open(out, "wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
        print(f"  {done / total:4.0%}  {out.relative_to(ROOT)}", flush=True)


def real(z):
    """Entries without the macOS junk."""
    return [i for i in z.infolist() if not i.filename.startswith("__MACOSX") and not i.filename.endswith(".DS_Store")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=["fids", "bruker", "checkpoint"])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--ckpt", type=int, help="checkpoint number to fetch (see --list)")
    args = ap.parse_args()
    if not args.what and not args.list:
        ap.print_help()
        return
    z = open_zip()
    entries = real(z)
    global RAW                                   # the first version of the record had the typo "experiemntal"
    RAW = "raw_experimental_data" if any(i.filename.startswith("data/raw_experimental_data/") for i in entries) else "raw_experiemntal_data"
    ckpts = sorted({int(m.group(1)) for i in entries if (m := re.fullmatch(r"data/checkpoints/ckpt-(\d+)\.index", i.filename))})
    if args.list:
        exps = sorted({p[2] for i in entries if (p := i.filename.split("/"))[1:2] == [RAW] and len(p) > 3})
        print(f"raw Bruker folders: {exps[0]} ... {exps[-1]} ({len(exps)} folders)\ncheckpoints: {ckpts}")
        return
    if args.what == "fids":
        found = [i for i in entries if re.match(r"data/organized_fids_[^/]+/", i.filename)]
        if not found:
            sys.exit(f"Zenodo record {RECORD} has no organized FIDs (they are in the newest version of the record).")
        extract(z, found, lambda n: ROOT / "data/raw/experimental" / n[len("data/"):])
    elif args.what == "bruker":
        pre = f"data/{RAW}/"
        extract(z, [i for i in entries if i.filename.startswith(pre)], lambda n: ROOT / "data/raw/experimental/bruker" / n[len(pre):])
    else:
        if args.ckpt is None or args.ckpt not in ckpts:
            sys.exit(f"give --ckpt N with N one of {ckpts}")
        names = {f"data/checkpoints/ckpt-{args.ckpt}.index", f"data/checkpoints/ckpt-{args.ckpt}.data-00000-of-00001"}
        extract(z, [i for i in entries if i.filename in names], lambda n: ROOT / "checkpoints" / Path(n).name)
        (ROOT / "checkpoints/checkpoint").write_text(f'model_checkpoint_path: "ckpt-{args.ckpt}"\nall_model_checkpoint_paths: "ckpt-{args.ckpt}"\n')
        print(f"wrote checkpoints/checkpoint -> ckpt-{args.ckpt}")


if __name__ == "__main__":
    main()
