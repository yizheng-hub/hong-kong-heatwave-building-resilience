"""Read-only replay of the 2022 feedback sequence from existing EnergyPlus SQL."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from workspace_paths import RUN, historical

sys.path.insert(0, str(RUN))
from branch6.event.inputs import inputs
from branch6.moist import eventbudget as physics

ROOT = RUN / "review205"
SHADOW = "\nShadowCalculation,PolygonClipping,Periodic,20,15000,SutherlandHodgman,512,SimpleSkyDiffuseModeling,No,Yes,Yes;\n"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def replay(row, solve=None):
    case = row["case"]
    folder = ROOT / case
    if row.get("pilot"):
        folder = RUN / "review203c36/control42/pilot43"
        zero = read(historical(row["path"]))
    else:
        zero = read(folder / "zero.json")
    s, df, area, cond, weather, _, time = inputs(case, False)
    s = s.replace("Timestep,12;", "Timestep,4;") + SHADOW
    physics.inputs = lambda k: (s, df, area, cond, weather, 15, time)
    base = historical(zero["temp"])
    assert (base / "in.idf").read_text() == s
    assert (base / "schedules.csv").read_text() == df.to_csv(
        index=False, header=False, lineterminator="\n", float_format="%.8g"
    )
    assert sha(weather) == sha(base / "w.epw")
    coupled = s
    for n, zone in enumerate(area, 41):
        coupled += (
            f"Schedule:File,return{zone},AnyNumber,schedules.csv,{n},0,8760,Comma,No,15;\n"
            f"OtherEquipment,Feedback{zone},None,{zone},return{zone},EquipmentLevel,1,,,0,0,0;\n"
        )
    coupled += "Output:Variable,*,Other Equipment Convective Heating Rate,Timestep;\n"
    common = np.loadtxt(base / "schedules.csv", delimiter=",")
    plan = np.zeros((len(time), 5))
    positions = df.index.get_indexer(time)
    assert min(positions) >= 0
    history, plans, residuals = [], [], []
    projected = False
    count = int(row["cycles"])
    for i in range(count + 1):
        check = read(folder / f"{i}.checked") if i else None
        v = check["receipt"] if i else zero
        loc = historical(v["temp"])
        if solve is not None:
            # Recreate the scheduled return from the preceding SQL, including zero padding.
            annual = df.copy()
            if i:
                cols = ["return" + z for z in area]
                annual[cols] = 0.0
                annual.loc[time, cols] = plan
            schedule = annual.to_csv(index=False, header=False, lineterminator="\n", float_format="%.8g")
            loc = solve(case, i, v["key"], coupled if i else s, schedule, weather, loc)
        receipt = read(loc / "receipt.json")
        assert receipt["key"] == v["key"]
        for name in ("in.idf", "schedules.csv", "w.epw", "eplusout.sql"):
            assert sha(loc / name) == receipt["files"][name], (case, i, name)
        if i:
            assert (loc / "in.idf").read_text() == coupled and sha(loc / "w.epw") == sha(weather)
            schedule = np.loadtxt(loc / "schedules.csv", delimiter=",")
            np.testing.assert_array_equal(schedule[:, :40], common)
            np.testing.assert_allclose(schedule[positions, 40:], plan, atol=1e-7, rtol=1e-7)
            assert (
                not schedule[: positions[0], 40:].any() and not schedule[positions[-1] + 1 :, 40:].any()
            )
        if solve is None:
            zones, heat = physics.inspect(case, loc)
        else:
            data = physics.load(loc)
            if i:
                for j, room in enumerate(area):
                    np.testing.assert_allclose(
                        data[0]["Other Equipment Convective Heating Rate", "FEEDBACK" + room.upper()],
                        plan[:, j],
                        rtol=1e-7,
                        atol=1e-7,
                    )
            zones, heat = physics.inspect(case, loc, data)
            for z in zones.values():
                assert z["BDF"] <= 0.01 and z["water"] <= 0.01 and z["max_oversat"] <= 2e-6

        for room, z in zones.items():
            for metric in ("err_day", "err_sub", "unsat_J", "kg", "kWh_required", "kWh_released"):
                np.testing.assert_allclose(
                    z[metric], (check or zero)["zones"][room][metric], rtol=1e-8, atol=1e-8
                )
        goal = np.column_stack([heat[z] for z in area])
        day, sub, unsat = [max(z[k] for z in zones.values()) for k in ("err_day", "err_sub", "unsat_J")]
        history.append((day, sub, abs(goal - plan).sum()))
        passed = max(day, sub, unsat) <= 0.01
        limit = day <= 0.003 and sub > 0.01
        proposal = np.where(goal > 0, plan, 0.0)

        def daily(x):
            return x.reshape(-1, 96, 5).sum(axis=1) * 900

        use = (
            not projected
            and ((plan > 0) & (goal == 0)).any()
            and np.max(daily(abs(proposal - goal)) / np.maximum(1.0, daily(goal))) <= 0.01
        )
        stalled = (
            not use
            and max(day, sub) > 0.01
            and i >= 3
            and np.all(np.minimum(history[-1], history[-2]) >= history[-3])
        )
        if i == count:
            assert v["key"] == row["last"] and passed == (row["candidate"] == "True")
            assert passed or limit or stalled
            return count + 1
        assert not (passed or limit or stalled) and (i < 24 or (i == 24 and use))
        plans.append(plan.copy())
        residuals.append(goal - plan)
        trial = plan + 0.35 * residuals[-1]
        if i:
            dr = np.diff(np.stack(residuals[-6:]), axis=0)
            dx = np.diff(np.stack(plans[-6:]), axis=0)
            beta = np.linalg.lstsq(dr.reshape(len(dr), -1).T, residuals[-1].ravel(), rcond=1e-7)[0]
            trial -= np.einsum("i,ijk->jk", beta, dx + 0.35 * dr)
        if use:
            plan = proposal
            projected = True
        elif max(day, sub) <= 0.01:
            plan = np.where(goal == 0.0, 0.0, plan)
        else:
            plan = np.maximum(trial, 0)


def cases():
    if not __debug__:
        raise RuntimeError("Run without -O")
    protocol = read(ROOT / "protocol.json")
    assert sha(RUN / "branch6/event/feedback19.py") == protocol["rules"]
    assert sha(RUN / "branch6/moist/eventbudget.py") == protocol["physics"]
    with (ROOT / "ledger.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 74 and set(protocol["keys"]) == {r["case"] for r in rows}
    pilot = read(RUN / "review203c36/control42/pilot43/protocol.json")
    with (RUN / "review203c36/branches44.csv").open() as f:
        source = next(r for r in csv.DictReader(f) if r["case"] == pilot["case"])
    final = read(RUN / "review203c36/control42/pilot43/diagnostic.json")
    return [dict(source, pilot=True, cycles=10, candidate="True", last=final["receipt"]["key"]), *rows]


if __name__ == "__main__":
    pilot, *rows = cases()
    assert replay(pilot) == 11
    print("Verified office pilot", flush=True)
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=4) as pool:
        total = 0
        for j, n in enumerate(pool.map(replay, rows), 1):
            total += n
            print(j, total, flush=True)
    assert total == 801
