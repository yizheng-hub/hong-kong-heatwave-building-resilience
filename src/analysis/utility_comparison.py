"""Reproduce Table S14 from household-weighted monthly loads and residential sales."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "result/figure_source_data"
DISTRICTS = {"CW": "Central and Western", "E": "Eastern", "S": "Southern",
             "W": "Wan Chai", "Lamma": "Lamma Island"}
# Cumulative Hong Kong residential sales, GWh. CLP Holdings quarterly statements
# (Jan–Mar and Jan–Sep 2023, p. 1) and interim (p. 6) and annual results (p. 4).
# HK Electric, Consumption Data by Districts and Customer Type, 2023, GWh.
sales = pd.read_csv(DATA.parents[1] / "data/energy/SOURCE_residential_sales_2023.csv")
sales = sales.set_index(["supplier", "area", "period"], verify_integrity=True).energy_GWh.sort_index()
CLP = sales.loc[("CLP", "CLP")].loc[["Jan-Mar", "Jan-Jun", "Jan-Sep", "Jan-Dec"]].to_numpy()
HKE = {code: sales.loc[("HK Electric", code)].loc[["H1", "H2"]].to_numpy() for code in DISTRICTS}


def monthly(geography, layers, support, annual, loads):
    """Rebuild the six regional series from the local spatial and simulation tables."""
    district = pd.read_parquet(geography).query("point == 1").set_index("id", verify_integrity=True).district
    homes = pd.read_parquet(layers).query("CT_HH > 0")
    area = district.loc[homes.index].fillna("missing")
    if "missing" in area.values:
        raise ValueError("Missing district for residential component")
    areas = area.where(area.isin(DISTRICTS), "CLP").to_numpy()
    counts = homes.groupby(["CT_cell", areas]).CT_HH.sum().unstack(fill_value=0)
    designs = pd.read_csv(support)
    cell = designs.pid + "__" + designs.floor
    share = designs.hh / designs.hh.groupby(cell).transform("sum")
    weights = counts.loc[cell].reset_index(drop=True).mul(share, axis=0)
    np.testing.assert_allclose(weights.sum(axis=1), designs.hh)
    eligible = pd.read_csv(annual).query("status == 'local'").set_index("idx", verify_integrity=True)
    if len(eligible) != 100:
        raise ValueError("Expected 100 eligible residential designs")
    ref = designs.loc[eligible.index]
    pd.testing.assert_frame_equal(ref[["pid","slot","arm"]], eligible[["pid","slot","arm"]])
    np.testing.assert_allclose(ref.hh, eligible.hh)
    totals = pd.read_csv(loads).query("status == 'local'").pivot(index="key", columns="month", values="total_el")
    series = totals.loc[eligible.key, list(range(1, 13))].to_numpy()
    if not np.isfinite(series).all():
        raise ValueError("Incomplete monthly loads")
    valid = weights.loc[eligible.index]
    model = valid.T @ series / 1e6
    model.columns = [f"month_{i}_GWh" for i in range(1, 13)]
    np.testing.assert_allclose(model.sum().sum(), eligible.total_GWh.sum())
    model.insert(0, "eligible_households", valid.sum())
    model.insert(0, "households", weights.sum())
    return model.rename(index=DISTRICTS).rename_axis("area").sort_index()


def compare(model):
    rows = []

    def add(name, record, sales, length):
        amounts = record.iloc[2:].to_numpy().reshape(-1, length).sum(axis=1)
        for j in range(4 if length == 3 else 1):
            period = f"Q{j+1}" if length == 3 else "H1"
            rows.append([name, period, sales[j], amounts[j], 100*sales[j]/sum(sales),
                         100*amounts[j]/sum(amounts), 100*record.eligible_households/record.households])

    add("CLP", model.loc["CLP"], np.diff(CLP, prepend=0), 3)
    add("HK Electric", model.drop(index="CLP").sum(), np.sum(list(HKE.values()), axis=0), 6)
    for code, name in DISTRICTS.items():
        add(name, model.loc[name], HKE[code], 6)
    return pd.DataFrame(rows, columns=["area", "period", "observed_GWh", "modelled_GWh",
                                       "observed_pct", "modelled_pct", "coverage_pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", nargs=5, metavar=("GEOGRAPHY", "LAYERS", "SUPPORT", "ANNUAL", "LOADS"),
                        help="Also verify the regional series against the five local input tables.")
    args = parser.parse_args()
    model = pd.read_csv(DATA / "utility_monthly.csv", index_col="area")
    if args.local:
        pd.testing.assert_frame_equal(monthly(*args.local), model, rtol=1e-10, atol=1e-9)
    table = compare(model)
    pd.testing.assert_frame_equal(table, pd.read_csv(DATA / "utility_comparison.csv"), rtol=1e-10, atol=1e-9)
    print(table.round(3).to_string(index=False))
