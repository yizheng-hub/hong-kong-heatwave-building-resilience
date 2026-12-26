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

v = c / "revision"
r = c.parent / "hong-kong-heatwave-manuscript/revised"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--geo-python", required=True, type=Path)
parser.add_argument("--results", type=Path)
args = parser.parse_args()
with tempfile.TemporaryDirectory() as td:
    project = Path(td) / c.name / "revision"
    src = project / "Source_data"
    shutil.copytree(v / "Source_data", src, ignore=shutil.ignore_patterns("Rendered", "__pycache__"))
    if args.results:
        import pandas as pd

        data = src / "Figure_source_data"
        shutil.copyfile(args.results / "stages207.csv", data / "stages207.csv")
        stock = pd.read_parquet(data / "stock85.parquet")
        for name in sorted((args.results / "maps").glob("0*.parquet")):
            shutil.copyfile(name, data / name.name)
        updated = pd.read_parquet(args.results / "maps/0085.parquet")
        pd.testing.assert_index_equal(stock.index, updated.index)
        stock[updated.columns] = updated
        stock.to_parquet(data / "stock85.parquet")
    out = src / "Rendered"
    out.mkdir(exist_ok=False)
    ppt = Path(td) / r.parent.name / r.name / "Figures"
    ppt.mkdir(parents=True)
    shutil.copy(r / "Figures/Fig1.pptx", ppt)
    geo = args.geo_python.resolve(strict=True)
    settings = geo_env(geo)
    for p in sorted((src / "Plotting_code").glob("*.py")):
        exe = sys.executable if p.stem in ["Fig3_6", "Fig7", "Fig1"] else geo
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
    if diff or len(same) != 31 or {p.stem for p in out.glob("*.pdf")} != {Path(n).stem for n in same}:
        raise ValueError("Incomplete or changed figure set")
