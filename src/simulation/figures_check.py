"""Render the publication figures in a disposable copy and compare RGB pixels."""

import argparse
import os
from pathlib import Path
import shutil
from workspace_paths import CODE as c, geo_env
import tempfile
import subprocess
import sys
from PIL import Image, ImageChops

v = c / "local_workspace/analysis_snapshot"
r = c.parent / "hong-kong-heatwave-manuscript/revised"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--geo-python", required=True, type=Path)
parser.add_argument("--results", type=Path)
args = parser.parse_args()
with tempfile.TemporaryDirectory() as td:
    project = Path(td) / c.name / "work"
    src = project / "Source_data"
    shutil.copytree(v / "Source_data", src, ignore=shutil.ignore_patterns("Rendered", "plots", "__pycache__"))
    # Use the mapped stock matching the published design scores in the local archive.
    import pandas as pd
    data = src / "Figure_source_data"
    mapped = c / "local_workspace/03_Revision_Run/IntegratedHK/Use4/revision/Source_data/Figure_source_data"
    if mapped.is_dir():
        for entry in mapped.iterdir():
            if entry.is_file() and entry.name not in {"stages207.csv", "scores.csv.gz", "windows.csv"}:
                shutil.copyfile(entry, data / entry.name)
        for name in ("trace.csv", "stability.csv", "metrics.csv"):
            shutil.copyfile(mapped / "Service_sensitivity" / name, data / "Service_sensitivity" / name)
    public = c / "result/figure_source_data"
    for item in public.iterdir():
        if item.is_file() and (data / item.name).is_file():
            shutil.copyfile(item, data / item.name)
    if args.results:
        pd.testing.assert_frame_equal(pd.read_csv(args.results / "stages207.csv"),
                                      pd.read_csv(data / "design_stages.csv"), check_like=True)
        stock = pd.read_parquet(data / "stock85.parquet")
        for name in sorted((args.results / "maps").glob("0*.parquet")):
            shutil.copyfile(name, data / name.name)
        updated = pd.read_parquet(args.results / "maps/0085.parquet")
        pd.testing.assert_index_equal(stock.index, updated.index)
        stock[updated.columns] = updated
        burden = pd.read_parquet(args.results / "residential_burden.parquet")
        pd.testing.assert_index_equal(stock.index, burden.index)
        stock["0085_pop_Kh"] = burden.person_Kh
        stock.to_parquet(data / "stock85.parquet")
        exposure = pd.read_csv(args.results / "residential_exposure.csv").query("year == 2022")
        windows = pd.read_csv(data / "windows.csv").set_index(["domain", "high"])
        latest = exposure.set_index(["domain", "high"]).loc[windows.index]
        windows["person_Kh"] = latest.resident_person_Kh
        windows["Kh_person"] = latest.resident_Kh
        windows.to_csv(data / "windows.csv")
    shutil.copyfile(data / "design_stages.csv", data / "stages207.csv")
    out = src / "Rendered"
    out.mkdir(exist_ok=False)
    ppt = Path(td) / r.parent.name / r.name / "Figures"
    ppt.mkdir(parents=True)
    shutil.copy(r / "Figures/Fig1.pptx", ppt)
    geo = args.geo_python.resolve(strict=True)
    settings = geo_env(geo)
    # The unbundled figure scripts still read the original archive layout.
    # Run published scripts with their normal project-relative paths.
    plots = project / "plot"
    shutil.copytree(c / "plot", plots, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))
    shutil.copytree(data, project / "result/figure_source_data")
    scripts = sorted(plots.glob("*.py"))
    public_names = {p.name for p in scripts} | {"Fig3_6.py"}
    scripts += sorted(p for p in (src / "Plotting_code").glob("*.py") if p.name not in public_names)
    for p in scripts:
        exe = sys.executable if p.stem in ["Fig3", "Fig6", "Fig7", "Fig8", "Fig1", "S25"] else geo
        res = subprocess.run(
            [exe, "-B", p],
            cwd=td,
            capture_output=True,
            env=dict(settings if exe == geo else os.environ, MPLBACKEND="Agg", PYTHONUTF8="1"),
        )
        print(
            p.name,
            res.returncode,
            res.stderr.decode(errors="replace")[-330:] if res.returncode else "",
            flush=True,
        )
        res.check_returncode()
    for generated in (project / "output/figures/beri").glob("*"):
        shutil.copyfile(generated, out / generated.name)
    # The service analysis also supplies the cross-event stability panel.
    service = src / "Figure_source_data/Service_sensitivity"
    subprocess.run([sys.executable, "-B", service / "plot.py"], cwd=td, check=True)
    for name in ("S14", "S23", "S24"):
        for extension in (".png", ".pdf"):
            shutil.copyfile(service / "plots" / (name + extension), out / (name + extension))
    same = []
    diff = []
    for p in (r / "Figures").glob("*/*.png"):
        if not (out / p.name).exists():
            diff.append(p.name)
            continue
        with Image.open(p) as x, Image.open(out / p.name) as y:
            (
                same
                if x.size == y.size
                and not ImageChops.difference(x.convert("RGB"), y.convert("RGB")).getbbox()
                else diff
            ).append(p.name)
    print("matched", len(same), "mismatch", diff, "pdf", len(list(out.glob("*.pdf"))))
    expected = {f"Fig{i}" for i in range(1, 10)} | {f"S{i}" for i in range(1, 26)}
    if diff or {Path(n).stem for n in same} != expected or {p.stem for p in out.glob("*.pdf")} != expected:
        raise ValueError("Incomplete or changed figure set")
