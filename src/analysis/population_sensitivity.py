"""Population allocation sensitivity for Section S12, using existing room data."""
import numpy as np
import pandas as pd

from residential_exposure import DATA, YEARS, KEY, calculate


def household_weights(layers, census, designs, rooms):
    """Allocate SSUG totals across residential floor layers, then release group sums.

    layers has one row per component and floor position, with columns cell,
    ssug, region, land_code and hh (represented households). census is a
    Series of 2021 counts indexed by SSUG. Both inputs use the same SSUG codes.
    """
    if not census.index.is_unique or census.isna().any() or (census < 0).any():
        raise ValueError("Invalid census totals")
    if not layers.hh.gt(0).all():
        raise ValueError("Expected residential layers with positive household counts")
    x = layers.reset_index(drop=True)
    group = x.ssug
    if not group.dropna().isin(census.index).all():
        raise ValueError("Unknown SSUG")
    # Household size is constant across the four complete events.
    sizes = []
    for event, year in YEARS.items():
        d = designs.loc[(designs.event == event) & (designs.domain == "R")].copy()
        d["size"] = rooms[str(year)][..., 1].sum(axis=2).max(axis=1)
        sizes.append(d.set_index(KEY)["size"].sort_index())
    for other in sizes[1:]:
        pd.testing.assert_series_equal(sizes[0], other)
    cell = d.pid + "__" + d.floor
    size = (d.hh * d["size"]).groupby(cell).sum() / d.hh.groupby(cell).sum()
    weight = x.hh * x.cell.map(size)
    if not weight.gt(0).all():
        raise ValueError("Missing or invalid household size")
    preferred = x.land_code.isin([1, 2, 3])
    has_preferred = preferred.groupby(group).transform("sum").gt(0)
    eligible = group.notna() & (preferred | ~has_preferred)
    weight = weight.where(eligible, 0.0)
    den = weight.groupby(group).transform("sum")
    assigned = (group.map(census) * weight / den).where(eligible, 0.0)
    totals = assigned.groupby(group).sum().reindex(census.index, fill_value=0.0)
    expected = census.where(census.index.isin(group[eligible]), 0.0)
    np.testing.assert_allclose(totals, expected, atol=1e-7, rtol=0)
    rows = []
    for domain in ("HK", "Mong_Kok", "Ho_Man_Tin", "Tsim_Sha_Tsui"):
        keep = assigned.gt(0)
        if domain != "HK":
            keep &= x.region.eq(domain)
        counts = assigned[keep].groupby(x.cell[keep]).sum()
        rows.append(counts.rename("population").reset_index().assign(domain=domain))
    return pd.concat(rows, ignore_index=True)


def compare(stages, rooms, alternative):
    baseline = pd.read_csv(DATA / "resident_weights.csv").query("not high")
    outputs = []
    for mode, weights in (("floor_area", baseline), ("households", alternative.assign(high=False))):
        if weights.duplicated(["domain", "cell"]).any() or not weights.population.gt(0).all():
            raise ValueError("Check population weights")
        table, _ = calculate(stages, weights, rooms)
        outputs.append(table.assign(allocation=mode))
    out = pd.concat(outputs, ignore_index=True)
    totals = out.loc[out.domain == "HK", "population"]
    np.testing.assert_allclose(totals, 7407969, atol=1e-6, rtol=0)
    return out[["year", "domain", "allocation", "population", "resident_Kh", "resident_person_Kh"]]


def verify_population():
    stages = pd.read_csv(DATA / "design_stages.csv")
    weights = pd.read_csv(DATA / "resident_weights_households.csv")
    with np.load(DATA / "room_occupancy.npz") as archive:
        out = compare(stages, dict(archive), weights)
    expected = pd.read_csv(DATA / "population_sensitivity.csv")
    pd.testing.assert_frame_equal(out, expected, rtol=1e-10, atol=1e-9)
    return out


if __name__ == "__main__":
    print(verify_population().to_string(index=False))
