"""Hourly and daily peak checks for HKUST staff housing (Table S15 and Fig. S25)."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "Source_data/Figure_source_data"
FEEDERS = {"T3–4": "D0653", "T8–14": "D0701", "P–S": "D0698"}
TRAIN = pd.date_range("2023-05-01", periods=56 * 24, freq="h")
TEST = pd.date_range("2023-07-10", periods=28 * 24, freq="h")
EVENTS = {2022: pd.date_range("2022-07-19", periods=15 * 24, freq="h"),
          2023: pd.date_range("2023-07-22", periods=7 * 24, freq="h")}


def simulated(inputs):
    """Reconstruct hourly household-weighted power from the local simulation archive."""
    from workspace_paths import RUN, historical, long_path

    annual = pd.read_csv(inputs[0]).query("pid == 'res_private_highrise' and status == 'local'")
    if len(annual) != 22 or annual.key.duplicated().any():
        raise ValueError("Expected 22 annual schedules")
    groups = {"annual": (annual, pd.date_range("2023-01-01", periods=8760, freq="h"))}
    for (year, hours), ledger in zip(EVENTS.items(), inputs[1:]):
        rows = pd.read_csv(ledger)
        rows = rows[rows.case.str.contains("res_private_highrise__.*__HW_RATED__")]
        if len(rows) != 96 or rows.case.duplicated().any():
            raise ValueError(f"Expected 96 designs for {year}")
        groups[str(year)] = (rows, hours)

    result = {}
    for label, (rows, hours) in groups.items():
        total = np.zeros(len(hours))
        weights = rows.hh if label == "annual" else rows.units
        stamps = pd.date_range(hours[0], periods=len(hours) * 4, freq="15min")
        for row, weight in zip(rows.itertuples(), weights):
            annual_run = label == "annual"
            path = RUN / row.receipt if annual_run else historical(row.source)
            meta = json.loads(long_path(path).read_bytes())
            key = row.key if annual_run else row.hash
            expected = meta["series_hash"] if annual_run else row.series
            raw = long_path(historical(meta["series"])).read_bytes()
            if meta["key"] != key or hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Unexpected simulation series for {label}")
            with np.load(io.BytesIO(raw)) as series:
                select = slice(None) if annual_run else series["event"].astype(bool)
                if not pd.DatetimeIndex(series["stamp"][select]).equals(stamps):
                    raise ValueError(f"Unexpected timestamps for {label}")
                total += weight * series["power"][select].reshape(-1, 4).mean(1)
        result[label] = total / weights.sum() / 1000
    return result


def meter(archive, key):
    # Raw cumulative energy. Retain zero increments and require both hourly endpoints.
    name, = [s for s in archive.namelist() if "Raw Dataset" in s and s.endswith("GUI_NO." + key + ".xlsx")]
    data = pd.read_excel(io.BytesIO(archive.read(name)), usecols=["time", "number"])
    values = pd.Series(pd.to_numeric(data.number, errors="coerce").values,
                       index=pd.to_datetime(data.time)).sort_index()
    values = values.mask(values.index.duplicated(keep=False))
    values = values[~values.index.duplicated()]
    delta = values.diff()
    valid = (values.index.to_series().diff() == pd.Timedelta(hours=1)) & (values.index.minute == 0)
    hourly = delta.where(valid & (delta >= 0))
    hourly.index -= pd.Timedelta(hours=1)
    return hourly


def error(obs, predicted):
    return 100 * np.sqrt(np.mean((obs - predicted)**2)) / obs.mean()


def peaks(obs, predicted):
    a, b = [v.reshape(-1, 24) for v in (obs, predicted)]
    mape = 100 * np.mean(abs(b.max(1) / a.max(1) - 1))
    # Compare every pair of tied peak hours within a day on a circular 24 h clock.
    delta = abs(np.arange(24)[:, None] - np.arange(24))
    close = np.minimum(delta, 24 - delta) <= 1
    hit = sum(close[x == x.max()][:, y == y.max()].any() for x, y in zip(a, b))
    first = close[a.argmax(1), b.argmax(1)].sum()
    return mape, hit, first


def evaluate(archive, power):
    annual = pd.Series(power["annual"], index=pd.date_range("2023-01-01", periods=8760, freq="h"))
    rows, profiles = [], []
    for label, key in FEEDERS.items():
        series = meter(archive, key)
        fit = series.reindex(TRAIN).dropna()
        obs = series.reindex(TEST).values
        if not np.isfinite(obs).all() or not (obs.reshape(-1, 24).max(1) > 0).all():
            raise ValueError("Incomplete or zero-demand test day")
        scale = fit.sum() / annual.loc[fit.index].sum()
        prediction = annual.loc[TEST].values * scale
        grouped = fit.groupby(fit.index.dayofweek * 24 + fit.index.hour)
        if len(grouped) != 168 or grouped.count().min() < 4:
            raise ValueError("Incomplete benchmark training")
        baseline = grouped.mean().loc[TEST.dayofweek * 24 + TEST.hour].values
        row = dict(feeder=label, training_hours=len(fit), test_hours=len(obs), scale=scale,
                   bias_pct=100 * (prediction.sum() / obs.sum() - 1))
        for kind, values in [("model", prediction), ("baseline", baseline)]:
            row["hourly_" + kind] = error(obs, values)
            row["daily_" + kind], row["within_hour_" + kind], row["first_" + kind] = peaks(obs, values)
        daily = obs.reshape(-1, 24)
        row["tied_days"] = ((daily == daily.max(1, keepdims=True)).sum(1) > 1).sum()
        for year, idx in EVENTS.items():
            x = series.reindex(idx).values
            if not np.isfinite(x).all():
                raise ValueError(f"Incomplete event {label} {year}")
            y = power[str(year)]
            x, y = x / x.mean(), y / y.mean()
            row[f"event_{year}"] = error(x, y)
            profiles.extend((label, year, h, a, b) for h, (a, b) in enumerate(zip(
                x.reshape(-1, 24).mean(0), y.reshape(-1, 24).mean(0))))
        rows.append(row)
    return {"housing_peaks": pd.DataFrame(rows),
            "housing_profiles": pd.DataFrame(profiles, columns=["feeder", "year", "hour", "measured", "simulated"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meter-archive", type=Path, required=True)
    parser.add_argument("--simulation-inputs", type=Path, nargs=3,
                        metavar=("ANNUAL", "HEATWAVE_2022", "HEATWAVE_2023"))
    parser.add_argument("--output", type=Path, help="Write derived tables instead of comparing with published values")
    args = parser.parse_args()
    model = "housing_power.npz"
    if args.simulation_inputs:
        power = simulated(args.simulation_inputs)
    else:
        with np.load(DATA / model) as data:
            power = dict(data)
    with ZipFile(args.meter_archive) as archive:
        result = evaluate(archive, power)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output / model, **power)
        for name, table in result.items():
            table.to_csv(args.output / (name + ".csv"), index=False, lineterminator="\n")
    else:
        with np.load(DATA / model) as data:
            for key, series in power.items():
                np.testing.assert_allclose(series, data[key], rtol=1e-10, atol=1e-10)
        for name, table in result.items():
            pd.testing.assert_frame_equal(table, pd.read_csv(DATA / (name + ".csv")), rtol=1e-10, atol=1e-10)
    print(result["housing_peaks"].round(2).to_string(index=False))
