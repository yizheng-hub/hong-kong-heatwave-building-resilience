"""Rebuild the revision inventory and weather in a temporary tree. No EnergyPlus calls."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import os
import tempfile
import pandas as pd
from workspace_paths import geo_env, CODE, WORK, RUN


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(left, right):
    if sha(left) != sha(right):
        if left.suffix != ".csv":
            raise ValueError(left.name)
        pd.testing.assert_frame_equal(pd.read_csv(left), pd.read_csv(right), rtol=1e-10, atol=1e-10)


def check(tmp, repaired=None, model=None):
    paths = []
    with (CODE / "data/SOURCE_MANIFEST.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for name in row["repository_path"].split(";"):
                p = CODE / name.strip()
                if not p.exists() or (p.is_dir() and not any(p.iterdir())):
                    raise FileNotFoundError(p)
                paths.append(p)
    source = WORK / "02_Revision_A"
    inputs = json.loads((source / "inputs.json").read_bytes())
    for n, h in inputs.items():
        p = (CODE.parent if Path(n).parts[0] == CODE.name else WORK) / n
        if sha(p) != h:
            raise ValueError(n)
    print("Source locations", len(paths), "pinned inputs", len(inputs), flush=True)

    def stage(old, folder, changes):
        folder.mkdir(exist_ok=True, parents=True)
        text = old.read_text(encoding="utf-8-sig")
        for before, after in changes.items():
            if text.count(before) != 1:
                raise ValueError((old, before))
            text = text.replace(before, after)
        (folder / old.name).write_text(text, encoding="utf8")

    def run(folder, script):
        subprocess.run([sys.executable, "-B", script], cwd=folder, check=True, stdout=subprocess.DEVNULL)

    import raw_links

    raw_links.hours(tmp)
    model = (
        model
        or CODE
        / "intermediate/verification/clean_chain/model_inputs/all_sector_building_model_inputs.parquet"
    )
    repaired = repaired or CODE / "intermediate/prepared_stock/source/building_stock_repaired.geoparquet"
    raw_links.buildings(tmp, repaired, model)
    first = tmp / "02_Revision_A"
    stage(
        source / "prepare.py",
        first,
        {
            "ROOT = OUT.parent": f"ROOT = Path({str(WORK)!r})",
            "R = ROOT / 'hong-kong-heatwave-building-resilience'": f"R = Path({str(CODE)!r})",
            "path.relative_to(ROOT)": "path.relative_to(ROOT if path.is_relative_to(ROOT) else R.parent)",
        },
    )
    run(first, "prepare.py")
    if len(list(first.glob("*.csv"))) != 13:
        raise ValueError("Inventory coverage")
    for f in first.glob("*.csv"):
        compare(f, source / f.name)
    print("Inventory CSV", len(list(first.glob("*.csv"))), flush=True)
    stock = tmp / "03_Revision_Run/stock"
    stage(
        RUN / "stock/stock.py",
        stock,
        {
            "I/'prepared_stock/building_component_map.parquet'": "D.parents[1]/'building_component_map.parquet'",
            "I/'prepared_stock/building_hourly_component_map.parquet'": "D.parents[1]/'building_hourly_component_map.parquet'",
            "I=A.parent/'hong-kong-heatwave-building-resilience/intermediate'": f"I=Path({str(CODE/'intermediate')!r})",
            "p.relative_to(A.parent)": "p.relative_to(A.parent if p.is_relative_to(A.parent) else I.parent.parent)",
        },
    )
    run(stock, "stock.py")
    if len(list(stock.glob("*.csv"))) != 5:
        raise ValueError("Stock coverage")
    for f in stock.glob("*.csv"):
        compare(f, RUN / "stock" / f.name)
    print("Stock CSV", len(list(stock.glob("*.csv"))), flush=True)
    weather = stock.parent / "weather"
    stage(
        RUN / "weather/build.py",
        weather,
        {
            "R/'intermediate/source_derived/weather/polyu_hourly_weather_hko_anchored.parquet'": "O.parents[1]/'polyu_hourly_weather_hko_anchored.parquet'",
            "R/'intermediate/simulation_outputs/upstream/01_inputs/hourly_weather'": "O.parents[1]",
            "R=O.parents[1]/'hong-kong-heatwave-building-resilience'": f"R=Path({str(CODE)!r})",
        },
    )
    stage(
        RUN / "weather/full.py",
        weather,
        {
            "R/'intermediate/simulation_outputs/upstream/01_inputs/hourly_weather'": "O.parents[1]",
            "R.parent/'02_Revision_A/X1_events.csv'": "O.parents[1]/'02_Revision_A/X1_events.csv'",
        },
    )
    for name in ("additional.py", "nasa_20230630_20230708.json"):
        shutil.copyfile(RUN / "weather" / name, weather / name)
    for name in ("build.py", "additional.py", "full.py"):
        run(weather, name)
    files = list((weather / "events").glob("*.epw")) + [weather / "2023_annual_int.epw"]
    if len(files) != 17:
        raise ValueError("Weather coverage")
    for f in files + [weather / "events/schedule.csv"]:
        compare(f, RUN / "weather" / f.relative_to(weather))
    print("Verified 17 weather files and event schedule")


if __name__ == "__main__":
    os.environ.update(geo_env(sys.executable))
    if not __debug__:
        raise RuntimeError("Run without -O")
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder))
