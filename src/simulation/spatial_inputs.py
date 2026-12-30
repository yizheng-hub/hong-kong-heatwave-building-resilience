"""Rebuild spatial joins in isolated directories, preserving the published cohort."""

import tempfile
import subprocess
from pathlib import Path
import sys
import os
import pandas as pd
from workspace_paths import geo_env, RUN


def rebuild(tmp):
    def stage(rel, replacements):
        original = RUN / rel
        script = tmp / rel
        script.parent.mkdir(parents=True, exist_ok=True)
        source = original.read_text(encoding="utf-8-sig")
        for before, after in replacements.items():
            if before not in source:
                raise ValueError(before)
            source = source.replace(before, after)
        script.write_text(source, encoding="utf8")
        subprocess.run([sys.executable, "-B", script], cwd=RUN, check=True, stdout=subprocess.DEVNULL)

    def compare(rel):
        pd.testing.assert_frame_equal(
            pd.read_parquet(tmp / rel), pd.read_parquet(RUN / rel), rtol=1e-9, atol=1e-8
        )
        print("Verified", rel, flush=True)

    stage(
        "v2/source.py",
        {
            "from base import *": f"import sys;sys.path.insert(1,{str(RUN)!r});from base import *",
            "out=F/'v2'": "out=Path(__file__).resolve().parent",
        },
    )
    stage("v2/map.py", {"from v2.source import *": "from source import *"})
    stage("v2/evidence.py", {"from v2.map import *": "from map import *"})
    # Use the original floor allocation only. The old annual weights use a different design set.
    stage(
        "v2/propagation.py",
        {
            "from v2.map import *": "from map import *",
            "    designs=pd.read_csv": """    for tag,mask in offers(p):
        p[tag]=mask
    p.to_parquet(folder/'components.parquet')
    return
    designs=pd.read_csv""",
        },
    )
    for filename in ("class", "support", "evidence", "conditional/components"):
        compare("v2/" + filename + ".parquet")
    for name in ("geometry", "domain"):
        changes = {"F=D.parents[1]": f"F=Path({str(RUN)!r})"}
        if name == "domain":
            for file in ("conditional/components.parquet", "evidence.parquet"):
                changes[f"V/'{file}'"] = repr(str(tmp / "v2" / file))
        stage("branch6/stock/" + name + ".py", changes)
        compare("branch6/stock/" + name + ".parquet")
    compare("branch6/stock/components.parquet")
    maps = tmp / "review137/maps"
    maps.mkdir(parents=True)
    stage(
        "review137/base_map.py",
        {
            "o=Path('review137/maps')": f"o=Path({str(maps)!r})",
            "o/'0085.parquet'": "Path('review137/maps/0085.parquet')",
        },
    )
    compare("review137/maps/footprints.parquet")
    stage(
        "review195_map/map.py",
        {"'branch6/stock/components.parquet'": repr(str(tmp / "branch6/stock/components.parquet"))},
    )
    compare("review195_map/layers.parquet")
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp / "review195_map/shares.csv"), pd.read_csv(RUN / "review195_map/shares.csv")
    )


if __name__ == "__main__":
    os.environ.update(geo_env(sys.executable))
    with tempfile.TemporaryDirectory() as tmp:
        rebuild(Path(tmp))
