"""Recreate upstream stock and population tables in temporary storage, without simulation."""

from pathlib import Path
import sys
import os
import subprocess
import tempfile
import pandas as pd
from workspace_paths import geo_env, CODE


def check(root):
    src = CODE / "src/workflows/stages"
    stock = root / "stock"
    pop = root / "population"
    arch = root / "archetypes"
    model = root / "model_inputs"

    def run(name, *args):
        print(name, flush=True)
        subprocess.run(
            [sys.executable, "-B", src / (name + ".py"), *args],
            cwd=CODE,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    run("prepare_building_stock", "--output-dir", stock)
    run("prepare_population_context", "--foundation-dir", stock, "--output-dir", pop)
    run("prepare_stock_archetypes", "--foundation-dir", stock, "--output-dir", arch)
    run(
        "build_building_response_and_exposure",
        "--prepare-inputs-only",
        "--building-stock",
        stock / "building_stock_repaired.geoparquet",
        "--census-context",
        pop / "residential_building_census_context.geoparquet",
        "--archetype-assignments",
        arch / "building_archetype_assignments.csv",
        "--archetype-catalog",
        arch / "archetype_catalog_simulation.csv",
        "--output-dir",
        model,
    )
    import pyarrow.parquet as pq

    for name in (
        "building_population_and_archetypes.parquet",
        "all_sector_building_model_inputs.parquet",
    ):
        old = CODE / "intermediate/verification/clean_chain/model_inputs" / name
        cols = pq.ParquetFile(old).schema_arrow.names
        if cols != pq.ParquetFile(model / name).schema_arrow.names:
            raise ValueError(name)
        for j in range(0, len(cols), 12):
            subset = cols[j : j + 12]
            pd.testing.assert_frame_equal(
                pd.read_parquet(model / name, columns=subset),
                pd.read_parquet(old, columns=subset),
                rtol=1e-9,
                atol=1e-10,
            )
        print(name, "OK", flush=True)

    import upstream_check

    upstream_check.check(
        root,
        stock / "building_stock_repaired.geoparquet",
        model / "all_sector_building_model_inputs.parquet",
    )


if __name__ == "__main__":
    os.environ.update(geo_env(sys.executable))
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
