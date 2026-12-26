"""Rebuild revision inputs in memory from prepared stock, calendar and behavioural sources."""

import ast
import csv
from functools import lru_cache
import hashlib
import inspect  # Used by the archived daily generator.
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd

from workspace_paths import RUN

os.chdir(RUN)
sys.path.insert(0, str(RUN))
from branch6.event import inputs as ec
from branch6.year import inputs as yc
from review139 import behavior
from build import table
from feedback_check import SHADOW

rooms = ["Living", "Bedroom", "Service"]
reuse = json.loads((RUN / "branch6/event/reuse.json").read_bytes())
strata = pd.read_csv("review149/census/strata.csv")
fridge = (
    pd.read_csv("review139/annual/EMSD_TJ.csv").refrigeration.sum()
    / 3600
    * 1e12
    / strata.hh23.sum()
    / 8760
)
proto = pd.read_csv("review140/housing/proto.csv").set_index("res_proto")


def function(file, name, **deps):
    # Load the model function alone. Importing old dispatch modules activates historical state checks.
    text = (RUN / file).read_text(encoding="utf-8-sig")
    node = next(x for x in ast.parse(text).body if isinstance(x, ast.FunctionDef) and x.name == name)
    env = dict(globals(), **deps)
    exec(compile(ast.Module(body=[node], type_ignores=[]), file, "exec"), env)
    return env[name]


def bind(fn, **kwargs):
    from types import FunctionType

    return FunctionType(
        fn.__code__, dict(fn.__globals__, **kwargs), fn.__name__, fn.__defaults__, fn.__closure__
    )


def serialize(df):
    return df.to_csv(index=False, header=False, lineterminator="\n", float_format="%.8g")


p = SimpleNamespace(eq=np.testing.assert_allclose, table=table)
daily = SimpleNamespace(b=behavior, generator=function("review140/daily.py", "generator", b=behavior))
rank = function("review141/behavior/behavior.py", "rank", y=daily)
draw = function("review141/behavior/behavior.py", "draw", y=daily, arm="Y0")
survey = SimpleNamespace(y=daily, draw=draw, proto=proto)
house = SimpleNamespace(household=function("review139/house.py", "household"))
curve = function("review149/inputs.py", "curve", b=survey)
group = function("review149/inputs.py", "group", b=survey, s=strata)
# Same two-state rule as the accepted no-mixed-occupancy cases.
split_source = (RUN / "review162/split.py").read_text(encoding="utf-8-sig")
assert split_source.count("=={72.,96.,120.}") == 1
split_env = {}
exec(split_source.replace("=={72.,96.,120.}", "in ({72.,96.,120.},{72.,120.})"), split_env)


def residential(case, arm):
    pid, floor, branch, tag = case.split("__")
    annual = branch == "ANNUAL"
    s, d, area, cond, weather, m, t = yc.inputs(case) if annual else ec.inputs(case, case in reuse)
    assert m == 15
    loss = ec.dates(case)[2] if "O24" in branch else None
    b = curve(pid, floor, int(tag.split("-")[-1]), t, arm, loss)[0]
    d["Metabolic"] = 120.0
    d.loc[t, b.columns] = b
    mask = np.zeros(len(d), bool)
    if not annual:
        start, end, _ = ec.dates(case)
        mask = (d.index >= start) & (d.index < end)
    for z in cond:
        d[z + "_base"] = d[z + "_ac"] * (~mask)
        d["Alt" + z + "_ac"] = d[z + "_ac"] * mask

    def line(prefix):
        return next(q for q in s.splitlines() if q.startswith(prefix))

    s = s.replace(
        line("Schedule:Compact, ActivitySchedule,"),
        f"Schedule:File, Metabolic, AnyNumber, schedules.csv, {len(d.columns)}, 0, 8760, Comma, No, 15;",
    )
    people = group(pid, arm)[0]
    for z in rooms:
        activity = "Metabolic" if z == "Bedroom" else "AwakeActivity"
        s = s.replace(
            line("People, " + z + "People,"),
            f"People, {z}People, {z}, {z}_occupancy, People, {people:.8f}, , , 0.3, autocalculate, {activity};",
        )
    s += "Schedule:Compact, AwakeActivity, AnyNumber, Through: 12/31, For: AllDays, Until: 24:00, 120;\n"
    row = table.loc[pid]
    plug = line("ElectricEquipment, ServicePlugLoads,")
    den = row.equipment_w_m2 + fridge / area["Service"]
    s = s.replace(plug, plug.replace(f", {row.equipment_w_m2:.4f},", f", {den:.10f},"))
    s = re.sub(
        r"EnergyManagementSystem:ProgramCallingManager,runGuard(?:Alt)?(?:Living|Bedroom),[^;]+;", "", s
    )
    for z in cond:
        kw = area[z] * row.cooling_capacity_w_m2 / 1000
        for prefix in ("", "Alt"):
            hvac = line("ZoneHVAC:IdealLoadsAirSystem, " + prefix + z + "IdealLoads,")
            s = s.replace(
                hvac,
                hvac.replace("LimitCapacity, ,", f"LimitFlowRateAndCapacity, {kw*11.2/60/3.5:.10f},"),
            )
    s = s.replace("Humidistat, , None;", "ConstantSensibleHeatRatio, 0.86, None;")
    s = re.sub(r"EnergyManagementSystem:(?:Actuator|Sensor|Program),[^;]+;", "", s)
    if arm == "M":
        s = split_env["separate"](s, d)
    return s + SHADOW, d, weather, t


def jobs():
    def read(file):
        with (RUN / file).open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    for row in read("review202_status/annual.csv"):
        yield row["arm"], f"{row['pid']}__middle__ANNUAL__{row['slot']}", row["key"]
    for row in read("review203_plan/restored.csv"):
        arm, case = Path(row["receipt"]).stem.split("_", 1)
        yield ("M" if arm == "S15" else arm), case, row["key"]
    for event in sorted((RUN / "review203").glob("0???")):
        folder = event / ("qualified" if event.name == "0049" else "results")
        for receipt in sorted(folder.glob("*.json")):
            arm, case = receipt.stem.split("_", 1)
            yield arm, case, receipt
    for receipt in sorted(RUN.glob("review203_hot*/pairs0*/results/*.json")):
        arm, case = receipt.stem.split("_", 1)
        yield arm, case, receipt
    for row in read("review203c36/branches44.csv"):
        if row["status"] in ("pass", "isolated"):
            yield "Z", row["case"], row["key"]


@lru_cache(None)
def weather_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(job, emit=None):
    arm, case, expected = job
    if isinstance(expected, Path):
        expected = json.loads(expected.read_bytes())["key"]
    if arm == "Z":
        s, d, _, _, w, _, t = ec.inputs(case, False)
        s = s.replace("Timestep,12;", "Timestep,4;") + SHADOW
    else:
        s, d, w, t = residential(case, arm)
    start = d.index.get_loc(t[0])
    stop = start + len(t)
    assert d.index[start:stop].equals(t)
    if arm == "Z":
        zero = "0," * (len(d.columns) - 1) + "0\n"
    else:
        zero = "0," * 22 + "120" + ",0" * (len(d.columns) - 23) + "\n"
    if start:
        for chunk in (d.iloc[:start], d.iloc[stop:]):
            if len(chunk):
                assert (
                    serialize(chunk.iloc[:1]) == zero
                    and np.equal(chunk.to_numpy(), chunk.iloc[0].to_numpy()).all()
                )
    schedule = zero * start + serialize(d.iloc[start:stop]) + zero * (len(d) - stop)
    actual = hashlib.sha256(("primary" + s + schedule + weather_hash(w) + ENGINE).encode()).hexdigest()
    if expected != actual:
        raise ValueError((arm, case, expected, actual))
    if emit is not None:
        emit(case, 0, actual, s, schedule, w, None)
    return actual


from replay import engine_id
from workspace_paths import ENGINE as engine_dir

ENGINE = engine_id(engine_dir)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    if not __debug__:
        raise RuntimeError("Run without -O")
    todo = list(jobs())
    assert len(todo) == 14857
    keys = set()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, key in enumerate(pool.map(check, todo, chunksize=4), 1):
            keys.add(key)
            if i % 500 == 0:
                print(i, flush=True)
    assert len(keys) == 14857
    print("Verified", len(keys))
