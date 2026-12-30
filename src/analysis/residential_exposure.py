"""Recompute room-level residential heat exposure for the four complete events."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "result/figure_source_data"
YEARS = {52: 2009, 58: 2014, 68: 2018, 85: 2022}
KEY = ["pid", "floor", "slot", "arm"]


def save_rooms(folder, year, rooms):
    """Store each outage in the same design order used in the public tables."""
    designs = pd.read_csv(DATA / "design_stages.csv")
    order = designs.loc[(designs.event.map(YEARS) == year) & (designs.domain == "R"), KEY]
    keys = list(order.itertuples(index=False, name=None))
    if len(keys) != 480 or set(keys) != set(rooms):
        raise ValueError(f"Incomplete residential trajectories in {year}")
    np.save(folder / f"rooms_{year}.npy", np.stack([rooms[k] for k in keys]))


def cell_means(designs, rooms):
    """Average within each dwelling type and floor position, before spatial allocation."""
    if rooms.shape != (480, 96, 2, 2) or not np.isfinite(rooms).all():
        raise ValueError("Expected 480 complete daily schedules for two rooms")
    # Dimensions: design, quarter-hour, living room / bedroom, temperature / people.
    excess = np.maximum(rooms[..., 0] - 32, 0)
    present = rooms[..., 1]
    if (present < 0).any():
        raise ValueError("Negative room population")
    # Every schedule includes at least one interval with the entire household present.
    size = present.sum(axis=2).max(axis=1)
    if (size <= 0).any():
        raise ValueError("Missing household size")
    occupied = present > 0.15 * size[:, None, None]
    # All positive residential presences qualify in these events.
    np.testing.assert_array_equal(occupied, present > 0)
    area = (excess * occupied * np.array([44, 38]) / 82).sum(axis=(1, 2)) * 0.25
    np.testing.assert_allclose(area, designs.DH32, atol=1e-9, rtol=1e-9)
    burden = (excess * present).sum(axis=(1, 2)) * 0.25
    households = designs.hh
    cells = designs.pid + "__" + designs.floor
    aggregate = pd.DataFrame(dict(
        households=households, population=households * size,
        area=households * area, resident=households * burden,
    )).groupby(cells).sum()
    return pd.DataFrame(dict(
        area=aggregate.area / aggregate.households,
        resident=aggregate.resident / aggregate.population,
    ))


def population_weights(stock, layers):
    rows = []
    for high in [False, True]:
        for domain in ["HK", "Mong_Kok", "Ho_Man_Tin", "Tsim_Sha_Tsui"]:
            use = stock.people > 0
            if high:
                use &= stock.high
            if domain != "HK":
                use &= stock.region.eq(domain)
            group = layers.loc[layers.index.isin(stock.index[use])]
            counts = group.groupby("cell").population.sum()
            np.testing.assert_allclose(counts.sum(), stock.people[use].sum(), atol=1e-6, rtol=0)
            rows.append(counts.rename("population").reset_index().assign(domain=domain, high=high))
    return pd.concat(rows, ignore_index=True)


def calculate(stages, weights, rooms):
    rows = []
    for event, year in YEARS.items():
        designs = stages.loc[(stages.event == event) & (stages.domain == "R")]
        if designs.duplicated(KEY).any() or not designs.hh.gt(0).all():
            raise ValueError("Invalid residential design weights")
        means = cell_means(designs, rooms[str(year)])
        joined = weights.join(means, on="cell", validate="many_to_one")
        if joined.isna().any().any():
            raise ValueError("Missing population or thermal response")
        for (domain, high), part in joined.groupby(["domain", "high"], sort=False):
            n = part.population.sum()
            area = part.population @ part.area
            resident = part.population @ part.resident
            rows.append([year, domain, high, n, area / n, resident / n, area, resident])
    return pd.DataFrame(rows, columns=[
        "year", "domain", "high", "population", "area_Kh", "resident_Kh",
        "area_person_Kh", "resident_person_Kh",
    ]), means


def verify(folder=None):
    stages = pd.read_csv(DATA / "design_stages.csv")
    weights = pd.read_csv(DATA / "resident_weights.csv")
    with np.load(DATA / "room_occupancy.npz") as source:
        rooms = dict(source)
    if folder is not None:
        stock = pd.read_parquet(folder / "maps/stock.parquet")
        layers = pd.read_parquet(folder / "maps/layers.parquet")
        layers = layers.loc[layers.cell.str.startswith("res_")]
        actual = population_weights(stock, layers)
        pd.testing.assert_frame_equal(actual, weights, check_dtype=False, rtol=1e-10, atol=1e-9)
        weights = actual
        for year in YEARS.values():
            raw = np.load(folder / f"pairs/rooms_{year}.npy")
            np.testing.assert_allclose(raw, rooms[str(year)], rtol=1e-10, atol=1e-9)
            rooms[str(year)] = raw
    table, last = calculate(stages, weights, rooms)
    pd.testing.assert_frame_equal(
        table, pd.read_csv(DATA / "residential_exposure.csv"), rtol=1e-10, atol=1e-9
    )
    if folder is not None:
        burden = (layers.population * layers.cell.map(last.resident)).groupby(level=0).sum()
        burden = burden.reindex(stock.index).where(stock.people > 0)
        original = pd.read_parquet(DATA.parents[1] / "local_workspace/analysis_snapshot/Source_data/Figure_source_data/stock85.parquet")["0085_pop_Kh"]
        np.testing.assert_allclose(burden, original, rtol=1e-10, atol=1e-9)
        burden.rename("person_Kh").to_frame().to_parquet(folder / "residential_burden.parquet")
        table.to_csv(folder / "residential_exposure.csv", index=False)
    print(table.loc[~table.high, ["year", "domain", "area_Kh", "resident_Kh", "resident_person_Kh"]]
          .to_string(index=False))


if __name__ == "__main__":
    verify()
