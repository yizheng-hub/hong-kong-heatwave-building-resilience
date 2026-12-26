"""Rebuild event weather, WRF links and physical floor allocations offline."""

import sys
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xarray as xr
from workspace_paths import geo_env, CODE, RUN

os.environ.update(geo_env(sys.executable))
import geopandas as gp

sys.path.insert(0, str(CODE / "src"))
from utils import e8_preflight as weather
from utils.e8_completion_stock import stock_components, POPULATION_FIELD

inter = CODE / "intermediate"
prepared = inter / "prepared_stock"


def hours(out):
    from workflows.stages import prepare_and_audit_inputs as prep

    original = prep.POLYU_HOURLY_WEATHER
    prep.POLYU_HOURLY_WEATHER = out / original.name
    status = prep.prepare_polyu_hourly_weather(offline=True)
    if status.get("rows") != 8760:
        raise ValueError(status)
    pd.testing.assert_frame_equal(
        pd.read_parquet(out / original.name), pd.read_parquet(original), check_exact=True
    )
    catalog = pd.read_csv(CODE / "result/figure_source_data/Figure1a_heatwave_catalog.csv").set_index(
        "event_id"
    )
    daily = pd.read_csv(CODE / "data/weather/hko_kp_daily_1992_2025.csv", parse_dates=["date"])
    for tag in "0049 0052 0054 0058 0066 0068 0085 0090".split():
        key = "HKO_LI_" + tag
        row = catalog.loc[key]
        start = pd.Timestamp(row.start_date) - pd.Timedelta(days=14)
        end = pd.Timestamp(row.end_date) + pd.Timedelta(days=2)
        cache = weather.nasa_cache_path(CODE, key, start, end)
        raw, _ = weather.acquire_nasa_hourly(cache, start, end, 22.311, 114.172, False)
        if not weather.audit_hourly_weather(raw, start, end)[0]:
            raise ValueError(cache)
        data, report = weather.anchor_hourly_to_hko_daily(raw, daily)
        if report["hko_anchor_qc"] != "passed":
            raise ValueError(report)
        name = f"{key}_{weather.WEATHER_PROCESSING_VERSION}.parquet"
        data.to_parquet(out / name, index=False)
        pd.testing.assert_frame_equal(
            pd.read_parquet(out / name),
            pd.read_parquet(inter / "simulation_outputs/upstream/01_inputs/hourly_weather" / name),
            check_exact=True,
        )
        print(key, len(data), flush=True)


def buildings(out, stock, inputs):
    key = "BUILDINGSTRUCTUREID"
    fields = [
        key,
        "main_class",
        "sub_class",
        "gfa_value_m2",
        "residential_gfa_m2",
        "commercial_gfa_m2",
        "floors_value",
        "residential_prototype_id",
        "commercial_prototype_id",
        "pre_weather_simulation_candidate",
    ]
    t = pd.read_parquet(inputs, columns=fields + [POPULATION_FIELD, "hkbfetd_residential_value"])
    t = t[t.pre_weather_simulation_candidate].reset_index(drop=True)
    g = gp.read_parquet(stock, columns=[key, "geometry", "residential_evidence_score"])
    xy = g.geometry.centroid.to_crs(4326)
    path = (
        CODE
        / "data/weather/cmip6_wrf_prd/data/daily_max_data/SSP245/daily_max/ssp245_t2_1120_era5_corrected_dailymax.nc"
    )
    with xr.open_dataset(path, engine="netcdf4") as ds:
        lat, lon, land = [ds[k].values for k in ["XLAT", "XLONG", "LU_INDEX"]]
    scale = np.cos(np.deg2rad(xy.y.mean())) * 111.32
    ids = np.flatnonzero(np.isfinite(land) & ~np.isclose(land, 16.0))
    tree = cKDTree(np.c_[lon.ravel()[ids] * scale, lat.ravel()[ids] * 110.57])
    pos = tree.query(np.c_[xy.x * scale, xy.y * 110.57])[1]
    g["wrf_south_north"], g["wrf_west_east"] = np.unravel_index(ids[pos], lat.shape)
    g = g.set_index(key).loc[t[key]].reset_index()
    h = t[fields].copy()
    frac = np.select(
        [t.main_class == "Residential", t.main_class == "Mixed-use"],
        [1.0, t.hkbfetd_residential_value],
        default=g.residential_evidence_score,
    )
    h["residential_gfa_m2"] = t.gfa_value_m2 * frac
    h["commercial_gfa_m2"] = t.gfa_value_m2 - h.residential_gfa_m2
    for col in ["wrf_south_north", "wrf_west_east"]:
        h[col] = g[col]

    def save(name, frame):
        name += ".parquet"
        frame.to_parquet(out / name, index=False)
        pd.testing.assert_frame_equal(
            frame, pd.read_parquet(prepared / name), rtol=1e-10, atol=1e-9, check_dtype=False
        )
        print(name, len(frame), flush=True)

    save("building_hourly_component_map", h)
    _, parts = stock_components(h, t[[key, POPULATION_FIELD]])
    save("building_component_map", parts)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        hours(out)
        buildings(
            out,
            prepared / "source/building_stock_repaired.geoparquet",
            inter / "verification/clean_chain/model_inputs/all_sector_building_model_inputs.parquet",
        )
