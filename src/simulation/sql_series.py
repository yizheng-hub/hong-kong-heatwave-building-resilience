"""Extract paired service and energy fields from fresh EnergyPlus SQL files."""

import sqlite3
import numpy as np
import pandas as pd
from workspace_paths import RUN, CODE

events = pd.read_csv(RUN / "weather/events/schedule.csv").set_index("event")
cop = (
    pd.read_csv(
        CODE / "intermediate/foundation_pipeline/02_building_response/prototype_physics_parameters.csv"
    )
    .set_index("prototype_id")
    .baseline_ac_cop
)


def extract(path, case):
    pid, level, branch, slot = case.split("__")
    home = pid.startswith("res_")
    zones = (
        ["LIVING", "BEDROOM"]
        if home
        else ["SOUTHPERIMETER", "EASTPERIMETER", "NORTHPERIMETER", "WESTPERIMETER", "CORE"]
    )
    names = [
        "Zone Mean Air Temperature",
        "Zone Air Humidity Ratio",
        "Zone Air Relative Humidity",
        "Zone People Occupant Count",
        "Lights Electricity Energy",
        "Electric Equipment Electricity Energy",
        "Zone Ventilation Mass Flow Rate",
        "Schedule Value",
        "Electricity:Facility",
    ]
    rates = [
        "Zone Ideal Loads Supply Air " + s + " Cooling Rate" for s in ["Total", "Sensible", "Latent"]
    ]
    keep = set(names + rates)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        columns = {
            i: (n, k or "")
            for i, n, k in db.execute(
                "select ReportDataDictionaryIndex,Name,KeyValue from ReportDataDictionary where ReportingFrequency='Zone Timestep'"
            )
            if n in keep
        }
        ids = ",".join(map(str, columns))
        values = np.array(
            db.execute(
                f"select TimeIndex,ReportDataDictionaryIndex,Value from ReportData where ReportDataDictionaryIndex in ({ids}) order by TimeIndex,ReportDataDictionaryIndex"
            ).fetchall()
        )
        data = values.reshape(-1, len(columns), 3)
        assert (data[:, :, 1] == sorted(columns)).all() and (data[:, :, 0] == data[:, :1, 0]).all()
        raw = {columns[k]: data[:, j, 2] for j, k in enumerate(sorted(columns))}
        times = dict(
            (i, (y, m, d, h, minute))
            for i, y, m, d, h, minute in db.execute(
                "select TimeIndex,Year,Month,Day,Hour,Minute from Time where WarmupFlag=0"
            )
        )
    finally:
        db.close()
    if branch == "ANNUAL":
        clock = pd.date_range("2023-01-01", periods=35040, freq="15min")
        ev = off = np.zeros(len(clock), bool)
    else:
        row = events.loc["HKO_LI_" + slot.split("-")[0]]
        start, end, loss = [
            pd.Timestamp(row[k]).tz_localize(None) for k in ("start", "stop_exclusive", "loss")
        ]
        clock = pd.date_range(
            start - pd.Timedelta(days=14), end + pd.Timedelta(days=2), freq="15min", inclusive="left"
        )
        ev = (clock >= start) & (clock < end)
        off = (branch == "HW_O24_SYNC") & (clock >= loss) & (clock < loss + pd.Timedelta(days=1))
    assert len(data) == len(clock)
    for i, t, u in zip(data[:, 0, 0], clock, clock + pd.Timedelta(minutes=15)):
        assert times[i] == (t.year, t.month, t.day, u.hour if u.hour + u.minute else 24, u.minute)
    series = dict(stamp=clock.asi8, event=ev, off=off)
    cooling = np.zeros(len(clock))
    for z in zones:
        q = [sum(raw[r, j + z + "IDEALLOADS"] for j in ("", "ALT")) for r in rates]
        cooling += q[0]
        series[z] = np.column_stack(
            [
                *(raw[n, z] for n in names[:3]),
                *q,
                raw[names[3], z],
                raw[names[4], z + "LIGHTS"] / 900,
                raw[names[5], z + "PLUGLOADS"] / 900,
                raw[names[6], z],
                raw[names[7], z + "_AC"],
                raw[names[7], z + "_OCCUPANCY"],
            ]
        )
    noncool = raw["Electricity:Facility", ""] / 900
    series.update(power=noncool + cooling / cop[pid], noncool_W=noncool, cooling_W=cooling)
    return series
