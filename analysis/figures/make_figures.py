#!/usr/bin/env python3
"""
Make the figures of the manuscript from the data shipped in this repository (no model or checkpoint needed).

    python analysis/figures/make_figures.py list            # every figure: label, Main/SI, title (and what is not available)
    python analysis/figures/make_figures.py explain Fig.6   # from raw data to this figure: every stage, command and saved file
    python analysis/figures/make_figures.py provenance      # write PROVENANCE.md (all figures, all stages)
    python analysis/figures/make_figures.py paper           # all main-text and SI figures that this repository can make
    python analysis/figures/make_figures.py main            # the main-text figures
    python analysis/figures/make_figures.py si              # the SI figures
    python analysis/figures/make_figures.py extra           # figures in the repository that are not in the manuscript
    python analysis/figures/make_figures.py all             # everything
    python analysis/figures/make_figures.py Fig.6 S5 S13    # chosen figures: 'Fig. 6', 'Fig. S5', ... (spacing/case do not matter)

Output: a NEW folder  outputs/figures/<timestamp>/  with  Main/  SI/  Extra/  inside, one SVG per figure named
<label>__<name>.svg (e.g. FigS5__decays_alanine_Hbeta.svg), plus INDEX.md and index.csv. Nothing is overwritten.

The label (figure number in the manuscript) and Main/SI of every figure is set in figures.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTPUTS = REPO / "outputs"
KIND_DIR = {"main": "Main", "si": "SI", "extra": "Extra"}
KIND_NAME = {"main": "Main", "si": "SI", "extra": "Extra"}


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "", text.replace(" ", ""))


def load_registry():
    reg = json.loads((HERE / "figures.json").read_text())
    for f in reg["figures"]:
        f["slug"] = slug(f["label"])
    return reg


def select(reg, tokens):
    figs = reg["figures"]
    chosen, seen = [], set()
    for t in tokens:
        key = t.lower()
        if key == "all":
            hits = figs
        elif key == "paper":
            hits = [f for f in figs if f["kind"] in ("main", "si")]
        elif key in KIND_DIR:
            hits = [f for f in figs if f["kind"] == key]
        else:
            cands = {norm(t), norm("fig" + t)}                # 'S5', 'figS5', 'Fig. S5', '6', 'Fig.6' ...
            hits = [f for f in figs if norm(f["label"]) in cands or norm(f.get("name", "")) == norm(t)]
        if not hits:
            raise SystemExit(f"Unknown figure '{t}'. Use `list` to see the labels.")
        for f in hits:
            if f["label"] not in seen:
                seen.add(f["label"])
                chosen.append(f)
    return chosen


def print_list(reg):
    last = None
    for kind in ("main", "si", "extra"):
        title = {"main": "MAIN TEXT", "si": "SUPPORTING INFORMATION", "extra": "EXTRA (in this repository, not in the manuscript)"}[kind]
        print(f"\n=== {title}")
        for f in [f for f in reg["figures"] if f["kind"] == kind]:
            print(f"  {f['label']:11} {f['title']}")
            if f.get("note"):
                print(f"  {'':11} note: {f['note']}")
    print("\n=== NOT MADE BY THIS REPOSITORY (yet)")
    for u in reg.get("unavailable", []):
        print(f"  {u['label']:11} {u['title']}  [{u['reason']}]")
    n = {k: sum(f["kind"] == k for f in reg["figures"]) for k in KIND_DIR}
    print(f"\n{n['main']} main + {n['si']} SI figures can be made ('paper'), plus {n['extra']} extra. Labels: {HERE / 'figures.json'}")


def snapshot():
    if not OUTPUTS.exists():
        return set(), set()
    skip = OUTPUTS / "figures"
    dirs = {p for p in OUTPUTS.rglob("*") if p.is_dir() and skip not in p.parents and p != skip}
    svgs = {p for p in OUTPUTS.rglob("*.svg") if skip not in p.parents}
    return dirs, svgs


def run_job(name, job):
    """Run one pipeline command; return ({svg file name: path}, new output folders)."""
    before_dirs, before_svgs = snapshot()
    print(f"  [run] {job['cwd']}$ python {' '.join(job['args'])}")
    r = subprocess.run([sys.executable, *job["args"]], cwd=REPO / job["cwd"], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-2500:], sep="\n")
        raise SystemExit(f"Job '{name}' failed.")
    after_dirs, after_svgs = snapshot()
    new = sorted(after_svgs - before_svgs)
    made = {p.name: p for p in new}
    if len(made) != len(new):
        raise SystemExit(f"Job '{name}' wrote files with the same name twice.")
    roots = before_dirs | {OUTPUTS}
    return made, sorted(d for d in after_dirs - before_dirs if d.parent in roots)


STATUS = {"run": "RUN HERE", "saved": "SAVED RESULT", "not_in_repo": "NOT IN REPO"}
STATUS_HELP = {
    "RUN HERE": "can be re-run from files in this repository (a trained checkpoint where stated)",
    "SAVED RESULT": "the result of this stage is shipped in data/ and is what the figure is drawn from; see the note for why it is not re-run",
    "NOT IN REPO": "the input data of this stage is not in the repository (the script or command is)",
}


def plot_command(reg, f):
    job = reg["jobs"][f["job"]]
    return f"cd {job['cwd']} && python {' '.join(job['args'])}", job


def explain_text(reg, f):
    cmd, _ = plot_command(reg, f)
    lines = [f"{f['label']}  {f['title']}", f"  {KIND_NAME[f['kind']]} | made by: python analysis/figures/make_figures.py {f['slug']}", ""]
    lines.append("  FROM RAW DATA TO THE FIGURE")
    for i, sid in enumerate(reg["lineages"][f["lineage"]], 1):
        st = reg["stages"][sid]
        lines.append(f"  {i}. [{STATUS[st['status']]}] {st['title']}")
        lines.append(f"       command: {st['command']}")
        if st.get("saved"):
            lines.append(f"       saved:   {st['saved']}")
        if st.get("note"):
            lines.append(f"       note:    {st['note']}")
        if st.get("rederive"):
            lines.append("       re-derive instead of using the saved result:")
            lines += [f"         $ {c}" for c in st["rederive"]]
    n = len(reg["lineages"][f["lineage"]]) + 1
    lines.append(f"  {n}. [RUN HERE] Plot")
    lines.append(f"       command: {cmd}")
    lines.append(f"       output:  {f.get('file', 'all files written by the command')}")
    lines.append(f"       reads:   {f['reads']}")
    if f.get("note"):
        lines.append(f"       note:    {f['note']}")
    return "\n".join(lines)


def write_provenance(reg):
    md = ["# From raw data to every figure", "",
          "Generated from `analysis/figures/figures.json` by `python analysis/figures/make_figures.py provenance`. "
          "For one figure: `python analysis/figures/make_figures.py explain Fig.6`.", "",
          "Each figure is drawn by a script of this repository (the command is listed). The stages before the plot are marked:", ""]
    md += [f"* **{k}**: {v}" for k, v in STATUS_HELP.items()]
    md += ["", "In short: the figures are drawn **from saved results**. The early stages (Bruker raw data, NMRPipe, phased FIDs) are not in the repository, "
           "the prediction and the peak-model fit are shipped as saved results, and the integration and the synthetic fit can be re-run.", ""]
    md += ["## Overview", "", "| Figure | Main/SI | From | Stages (raw data -> figure) |", "|---|---|---|---|"]
    for f in reg["figures"]:
        if f["kind"] == "extra":
            continue
        chain = " -> ".join(f"{reg['stages'][s]['title'].split(' (')[0]} [{STATUS[reg['stages'][s]['status']]}]" for s in reg["lineages"][f["lineage"]])
        md.append(f"| {f['label']} | {KIND_NAME[f['kind']]} | {f['lineage']} | {chain} -> plot [RUN HERE] |")
    md += ["", "## The stages", ""]
    for lid, sids in reg["lineages"].items():
        md += [f"### Lineage `{lid}`", ""]
        for i, sid in enumerate(sids, 1):
            st = reg["stages"][sid]
            md += [f"{i}. **{st['title']}** [{STATUS[st['status']]}]", f"   * command: `{st['command']}`"]
            if st.get("saved"):
                md.append(f"   * saved result: {st['saved']}")
            if st.get("note"):
                md.append(f"   * note: {st['note']}")
            if st.get("rederive"):
                md.append("   * re-derive instead of using the saved result:")
                md += [f"     `{c}`" for c in st["rederive"]]
        md.append("")
    md += ["## Figure by figure", ""]
    for kind in ("main", "si", "extra"):
        for f in [f for f in reg["figures"] if f["kind"] == kind]:
            cmd, _ = plot_command(reg, f)
            md += [f"### {f['label']} ({KIND_NAME[kind]}): {f['title']}", "",
                   f"* made by `python analysis/figures/make_figures.py {f['slug']}`, i.e. `{cmd}`",
                   f"* lineage: `{f['lineage']}`", f"* reads: {f['reads']}"]
            if f.get("note"):
                md.append(f"* note: {f['note']}")
            md.append("")
    md += ["## Not in this repository (yet)", ""] + [f"* **{u['label']}** {u['title']}: {u['reason']}" for u in reg.get("unavailable", [])]
    (HERE / "PROVENANCE.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {HERE / 'PROVENANCE.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", help="list | explain <figure> | provenance | paper | main | si | extra | all | figure labels")
    ap.add_argument("--keep-intermediate", action="store_true",
                    help="keep the pipelines' own output folders under outputs/ (otherwise deleted after copying)")
    args = ap.parse_args()
    reg = load_registry()
    if not args.what or args.what == ["list"]:
        print_list(reg)
        return
    if args.what == ["provenance"]:
        write_provenance(reg)
        return
    if args.what[0] == "explain":
        targets = select(reg, args.what[1:] or ["paper"])
        print("\n\n".join(explain_text(reg, f) for f in targets))
        return
    figs = select(reg, args.what)

    out = OUTPUTS / "figures" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True)
    print(f"[SAVE] {out}   ({len(figs)} figure(s))")

    rows, by_job = [], {}
    for f in figs:
        by_job.setdefault(f["job"], []).append(f)
    for jname, flist in by_job.items():
        made, new_dirs = run_job(jname, reg["jobs"][jname])
        for f in flist:
            kind_dir = out / KIND_DIR[f["kind"]]
            if f.get("bundle"):
                target = kind_dir / f"{f['slug']}__{f['name']}"
                target.mkdir(parents=True, exist_ok=True)
                for p in made.values():
                    shutil.copy2(p, target / p.name)
                rows.append((f, f"{target.relative_to(out)}/ ({len(made)} files)"))
                continue
            if f["file"] not in made:
                raise SystemExit(f"{f['label']}: expected {f['file']} from job '{jname}', got {sorted(made)[:5]}...")
            kind_dir.mkdir(exist_ok=True)
            dst = kind_dir / f"{f['slug']}__{f['name']}.svg"
            shutil.copy2(made[f["file"]], dst)
            rows.append((f, str(dst.relative_to(out))))
        if not args.keep_intermediate:
            for d in new_dirs:
                shutil.rmtree(d, ignore_errors=True)

    order = {f["label"]: i for i, f in enumerate(reg["figures"])}
    rows.sort(key=lambda r: order[r[0]["label"]])
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "kind", "title", "file", "source_command", "note"])
        for f, path in rows:
            job = reg["jobs"][f["job"]]
            w.writerow([f["label"], KIND_NAME[f["kind"]], f["title"], path,
                        f"cd {job['cwd']} && python {' '.join(job['args'])}", f.get("note", "")])
    md = ["# Figures", "", f"Made {datetime.now():%Y-%m-%d %H:%M} by `analysis/figures/make_figures.py` from the data in `data/`.", "",
          "From raw data to each figure: `python analysis/figures/make_figures.py explain <label>` (or analysis/figures/PROVENANCE.md).", "",
          "| Label | Main/SI | Title | File | Lineage |", "|---|---|---|---|---|"]
    md += [f"| {f['label']} | {KIND_NAME[f['kind']]} | {f['title']} | `{p}` | {f['lineage']} |" for f, p in rows]
    notes = [(f["label"], f["note"]) for f, _ in rows if f.get("note")]
    if notes:
        md += ["", "## Notes", ""] + [f"* **{l}**: {n}" for l, n in notes]
    if any(t in ("paper", "all", "main", "si") for t in (a.lower() for a in args.what)):
        md += ["", "## Not made by this repository (yet)", ""] + [f"* **{u['label']}** {u['title']}: {u['reason']}" for u in reg.get("unavailable", [])]
    (out / "INDEX.md").write_text("\n".join(md) + "\n")
    if (HERE / "PROVENANCE.md").exists():
        shutil.copy2(HERE / "PROVENANCE.md", out / "PROVENANCE.md")       # the chain from raw data to every figure
    print(f"\nDone: {len(rows)} figure(s) in {out}\n      see INDEX.md for the list")


if __name__ == "__main__":
    main()
