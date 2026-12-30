"""Pair independently verified event trajectories. Retain all failed and absent designs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from workspace_paths import RUN, historical, long_path
from replay import EVENTS
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.residential_exposure import YEARS, save_rooms


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def series(p, key=None, fresh_root=None):
    v = read(p)
    if key:
        assert v["key"] == key, p
    if fresh_root is not None:
        from fresh_results import fresh

        case = p.stem.split("_", 1)[1]
        return fresh(fresh_root, v, case)
    src = long_path(historical(v["series"]))
    assert digest(src) == v["series_hash"], p
    with np.load(src) as f:
        return {k: f[k] for k in f.files}


def metrics(row, lookup, sp, commercial):
    zones = (
        ["SOUTHPERIMETER", "EASTPERIMETER", "NORTHPERIMETER", "WESTPERIMETER", "CORE"]
        if commercial
        else ["LIVING", "BEDROOM"]
    )
    weights = np.array([15, 15, 15, 15, 40]) / 400 if commercial else np.array([44, 38]) / 328

    def mat(x, i):
        return np.stack([x[z][:, i] for z in zones], axis=1)

    def total(x):
        return (x @ weights).sum()

    def score(b, h):
        return 1 / (1 + b / h) if h > 0 else np.nan

    n = lookup("HW_RATED")
    if n is None:
        return row
    e = n["event"].astype(bool)

    def energy(x):
        return x["power"][e].sum() / 4000

    occ = mat(n, 11) > 0.15
    permit = mat(n, 10) > 0
    req = occ & permit
    active = req & e[:, None]

    def excess(x):
        return np.maximum(mat(x, 0) - sp, 0)

    h = total(active)
    b = total(excess(n) * active)
    row.update(H=h, B=b, N=score(b, h))
    if commercial:
        row.update(E=energy(n), setpoint=sp)
    for sc in ["HW_C70", "HW_O24_SYNC"]:
        x = lookup(sc)
        if x is None:
            continue
        for col in ["stamp", "event"]:
            np.testing.assert_array_equal(x[col], n[col])
        if sc == "HW_C70":
            np.testing.assert_array_equal(req, (mat(x, 11) > 0.15) & (mat(x, 10) > 0))
            delta = excess(x) - excess(n)
            db = total(delta * active)
            row.update(
                C=score(total(excess(x) * active), h),
                dB=db,
                dE=energy(x) - energy(n),
                dX=total((excess(x) > 0.5) & active) - total((excess(n) > 0.5) & active),
            )
            if commercial:
                row["dQ"] = (x["cooling_W"][e] - n["cooling_W"][e]).sum() / 4000
            else:
                first = total(delta * active * ~np.roll(permit, 1, axis=0))
                row.update(dMean=db / h, baseline=energy(n), dBfirst=first, dBafter=db - first)
        else:
            off = x["off"].astype(bool)
            ix = np.flatnonzero(off)
            assert len(ix) == 96 and ix[-1] - ix[0] == 95 and ix[-1] + 96 < len(e)
            post = np.zeros_like(e)
            post[ix[-1] + 1 : ix[-1] + 97] = True
            o = occ & off[:, None]
            r = req & post[:, None]
            dh = total(o * np.maximum(mat(x, 0) - 32, 0))
            s = total(r * excess(x))
            row.update(
                Hocc=total(o),
                DH32=dh,
                hR=total(r),
                S=s,
                S0=total(r * excess(n)),
                O=score(dh, total(o)),
                R=score(s, total(r)),
            )
    row["four_local"] = np.mean([row.get(k, np.nan) for k in "NCOR"])
    return row


def housing(tag, pool, fresh_root, rooms=None):
    designs = pd.read_csv(RUN / "review201/annual_support.csv")
    deps = pd.read_csv(RUN / "review201/dependencies.csv", dtype={"event": str})
    deps = deps.query("event==@tag and domain=='residential' and condition=='main'").set_index("label")
    hot = {"0085": "17", "0090": "23", "0068": "68"}.get(tag)
    if hot:
        folder = RUN / ("review203_hot" + hot)
        reviews = read(folder / "N_review.json")["results"]
    else:
        reviews = {}

    def one(u):
        label = f"{u.arm}_{u.pid}__{u.floor}__HW_RATED__{tag}-{u.slot}"
        row = dict(
            label=label,
            pid=u.pid,
            floor=u.floor,
            hh=u.hh,
            arm=u.arm,
            area=u.stock_area,
            pop=u.allocated_population,
        )
        status = deps.at[label, "status"]
        if status == "local":
            root = (
                RUN / "review203_effect/history68"
                if tag == "0068"
                else RUN / "review201" / tag / "results"
            )
        elif status == "unmatched":
            root = RUN / "review203" / tag / ("qualified" if tag == "0049" else "results")
        else:
            return row
        reviewed = label in reviews

        def path(sc):
            parent = folder / ("pairs" + tag) / "results" if reviewed and sc != "HW_RATED" else root
            return parent / (label.replace("HW_RATED", sc) + ".json")

        def lookup(sc):
            p = path(sc)
            a = read(p.with_suffix(".verified"))
            assert digest(p) == a["receipt"]
            if status == "local":
                assert deps.at[p.stem, "key"] == a["key"]
            else:
                ok = read(p.with_suffix(".ok"))
                assert ok["receipt"] == a["receipt"] and ok["verified"] == digest(
                    p.with_suffix(".verified")
                )
            if not a["passed"]:
                if not reviewed:
                    return None
                item = reviews[label] if sc == "HW_RATED" else read(p.with_suffix(".audit17"))["extra"]
                assert item["temperature_review"] and item["key"] == a["key"]
            data = series(p, a["key"], fresh_root)
            if sc == "HW_O24_SYNC" and rooms is not None:
                off = data["off"].astype(bool)
                rooms[u.pid, u.floor, u.slot, u.arm] = np.stack(
                    [data[z][off][:, [0, 6]] for z in ("LIVING", "BEDROOM")], axis=1
                )
            return data

        p = path("HW_RATED")
        if not p.exists():
            return row
        sp = read(p.with_suffix(".verified")).get("setpoint", 26.0)
        if reviewed:
            sp = reviews[label]["setpoint"]
        return metrics(row, lookup, sp, False)

    return pd.DataFrame(pool.map(one, designs.itertuples()))


def business(pool, fresh_root):
    branches = pd.read_csv(RUN / "review203c36/branches44.csv", dtype=str).set_index(
        "case", verify_integrity=True
    )
    designs = pd.read_csv(RUN / "stock/designs.csv").set_index(
        ["prototype_id", "floor_position", "slot"]
    )
    weights = (
        pd.read_csv(RUN / "review195_ct/CT_dependencies.csv")
        .query("arm=='commercial' and stock_area>0")
        .set_index(["pid", "floor", "slot"])
    )

    def one(case):
        pid, floor, _, tag = case.split("__")
        event, slot = tag.split("-")
        slot = int(slot)
        idx = (pid, floor, slot)
        row = dict(
            case=case, event=event, pid=pid, floor=floor, slot=slot, area=weights.at[idx, "stock_area"]
        )

        def lookup(sc):
            ref = branches.loc[case.replace("HW_RATED", sc)]
            if ref.status not in ("pass", "local_joint_limits"):
                return None
            p = historical(ref.path)
            assert digest(p) == ref.receipt
            if sc == "HW_RATED":
                row["ref_m2"] = read(p)["dual"]["area"]
            return series(p, ref.key, fresh_root)

        return metrics(row, lookup, designs.at[idx, "setpoint"], True)

    return pd.DataFrame(pool.map(one, branches.index[branches.sc == "HW_RATED"]))


def rebuild(out, fresh_root=None):
    out.mkdir()
    with ThreadPoolExecutor(5) as pool:
        for tag in ["commercial", *EVENTS]:
            if tag == "commercial":
                frame = business(pool, fresh_root)
                source = RUN / "review203c36/groups44.csv"
                key = "case"
            else:
                rooms = {} if int(tag) in YEARS else None
                frame = housing(tag, pool, fresh_root, rooms)
                if rooms is not None:
                    save_rooms(out, YEARS[int(tag)], rooms)
                source = RUN / f"review203_effect/support31/{tag}.csv"
                key = "label"
            ref = pd.read_csv(source, dtype={"event": str})
            frame = frame.set_index(key, verify_integrity=True)
            assert ref[key].is_unique and set(frame.index) == set(ref[key])
            frame = frame.loc[ref[key]].reset_index()
            if tag == "commercial":
                frame = frame[ref.columns]
            frame.to_csv(out / (tag + ".csv"), index=False)
            pd.testing.assert_frame_equal(
                frame, ref[frame.columns], check_dtype=False, rtol=1e-9, atol=1e-9
            )
            print(tag, len(frame), frame.four_local.count(), flush=True)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as root:
        rebuild(Path(root) / "pairs")
