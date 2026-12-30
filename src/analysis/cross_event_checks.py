"""Reproduce design comparisons from the two sets of simulation summaries.

Run from the repository root with Python 3.11, NumPy and pandas:
    python -B src/analysis/cross_event_checks.py

The optional argument is the path to the unabridged case summary CSV.
The compact file retains the columns listed in FIELDS. Rejected runs count
toward attempted cases, with their numerical simulation outputs suppressed.
No EnergyPlus installation or individual building/meter records are required.

In supplementary_design_cases.csv.gz, pid, floor, slot and arm identify the
prototype, floor, operating design and household group. Profile and sp (deg C)
vary the routine and setpoint. Cap is the percentage of rated cooling capacity.
Span is outage duration (h), hr is local start hour (-1 indicates peak outdoor
temperature for outages). D is mean excess per requested cooling hour (K).
S and S0 are post-restoration and matched uninterrupted deficits (K h).
DH32 is occupied outage overheating (K h). H, Hocc and hR are eligible hours.
MaxT and max_room are maxima (deg C) with and without the service room.
Ok is acceptance before optional temperature exclusions. Groups encodes shared
inputs for routines (A), outage timing (B), capacity (C) and extra events (D).
Balanced denotes the stratified sample. Original14 denotes recurrent tenements.
"""

import json
from itertools import combinations
from math import ceil
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "result/figure_source_data"
KEY = ["pid", "floor", "slot", "arm"]
RUN = KEY + ["event", "profile", "sp"]
SETTINGS = json.loads((DATA.parents[1] / "config/beri.json").read_text(encoding="utf8"))
STAGES = SETTINGS["stages"]
EXTRA = {int(k): v for k, v in SETTINGS["additional_events"].items()}
TOLERANCE = SETTINGS["score_tolerance"]
TENEMENT = "res_old_lowrise_tenement"
FIELDS = RUN + [
    "cap", "hr", "span", "groups", "original14", "balanced", "ok",
    "maxT", "max_room", "H", "D", "Hocc", "DH32", "S", "S0", "hR",
]


def lowest(values, k):
    """Share unfilled places equally among all designs tied at the boundary."""
    assert values.notna().all() and 0 < k <= len(values)
    values = values.round(SETTINGS["rank_decimals"])
    cutoff = values.nsmallest(k).iloc[-1]
    below, tied = values < cutoff, values == cutoff
    weights = below.astype(float) + tied * ((k - below.sum()) / tied.sum())
    np.testing.assert_allclose(weights.sum(), k)
    return weights


def compare(history, outcome):
    """Group the individual historical medians on the same set of designs."""
    assert history.index.equals(outcome.index)
    k = ceil(len(history) / 10)
    target = lowest(outcome, k)
    assert target.isin([0, 1]).all()
    rows = [history.groupby(level=level).transform("median")
            for level in [["pid"], ["pid", "floor"]]]
    return np.array([target.dot(lowest(x, k)) / k for x in [*rows, history]])


def reference_designs(stages):
    """Hold out each entire event. Distinguish recurrence from mean overlap."""
    for domain, n, expected in [("B", 68, [31.38, 71.13, 76.79]),
                                ("R", 313, [26.45, 52.22, 75.78])]:
        table = stages.loc[stages.domain == domain].pivot(
            index=KEY, columns="event", values="four_local").dropna()
        assert table.shape == (n, 8)
        folds = np.array([compare(table.drop(columns=e).median(axis=1), table[e])
                          for e in table])
        print(domain, "overlap (%) by type, type and floor, individual design")
        print(pd.DataFrame(100 * folds, index=table.columns,
                           columns=["type", "type_floor", "design"]).round(2))
        means = (folds.mean(axis=0) * 100).round(2)
        np.testing.assert_allclose(means, expected)
        print("Mean (%)", *means, "individual above type and floor in",
              sum(folds[:, 2] > folds[:, 1]), "of 8 events")
        if domain == "R":
            housing = table
    persistent = housing.apply(lambda x: lowest(x, 32)).eq(1).all(axis=1)
    ids = housing.index[persistent]
    assert len(ids) == 14 and (ids.get_level_values("pid") == TENEMENT).all()
    return housing.median(axis=1), ids


def matched_designs(stages):
    q = stages[(stages.domain == "R") & (stages.event == 85)].copy()
    assert len(q) == 480 and q.four_local.notna().all()
    q["weak"] = q[STAGES].idxmin(axis=1)
    q["rounded"] = q.four_local.round(3)
    q["number"] = np.arange(len(q))
    rounded = q.merge(q, on="rounded").query("number_x < number_y")
    assert (len(rounded), (rounded.weak_x != rounded.weak_y).sum()) == (291, 154)
    p = q.merge(q, on=["pid", "floor", "arm"]).query("slot_x < slot_y")
    delta = (p.four_local_x - p.four_local_y).abs()
    pairs = p.loc[delta <= TOLERANCE]
    co = (pairs.weak_x + pairs.weak_y).isin(["CO", "OC"])
    diff = (pairs.DH32_x - pairs.DH32_y).abs()
    counts = (len(pairs), (pairs.weak_x != pairs.weak_y).sum(), co.sum())
    assert counts == (93, 52, 28) and round(diff[co].median(), 2) == 4.75
    print("Matched pairs, different weakest stages, C/O contrasts:", *counts)
    print("Median absolute DH32 difference among C/O contrasts (K h):",
          round(diff[co].median(), 2), "pairs exactly at threshold:", (delta == TOLERANCE).sum())


def tenement_contrast(stages, persistent):
    rows = stages.set_index(KEY).loc[persistent].reset_index()

    def matrix(values):
        return rows.assign(value=values).pivot(index=KEY, columns="event", values="value")

    integral = rows.B + rows.dB
    hours = matrix(rows.H)
    c, o = matrix(integral / rows.H), matrix(rows.DH32 / rows.Hocc)
    opposing = {(i, j): ((c[j] - c[i]) * (o[j] - o[i]) < 0).sum()
                for i, j in combinations(c, 2)}
    assert len(opposing) == 28 and max(opposing, key=opposing.get) == (66, 90)
    assert (c[90] < c[66]).sum() == 12 and (o[90] > o[66]).sum() == 14
    total = matrix(integral)
    assert (total[90] < total[66]).sum() == 2
    print("Aug 2017 and Jul 2023: median requested hours",
          *hours[[66, 90]].median().round(2), "median accumulated deficit (K h)",
          *total[[66, 90]].median().round(2))


def case_panels(raw, group, capacity=70):
    """Match uninterrupted and peak-start outage runs before computing scores."""
    sub = raw[raw.groups.str.contains(group) & raw.ok]
    def powered(cap, stage):
        part = sub[(sub.span == 0) & (sub.cap == cap)].copy()
        assert (part.H > 0).all()
        part[stage] = 1 / (1 + part.D)
        return part[RUN + [stage, "max_room"]].rename(columns={"max_room": "max_" + stage})
    q = sub[(sub.hr == -1) & (sub.span == 24) & (sub.Hocc > 0) & (sub.hR > 0)]
    q = q.merge(powered(100, "N"), on=RUN, validate="1:1")
    q = q.merge(powered(capacity, "C"), on=RUN, validate="1:1")
    q["O"] = 1 / (1 + q.DH32 / q.Hocc)
    q["R"] = 1 / (1 + q.S / q.hR)
    q["BERI"] = q[STAGES].mean(axis=1, skipna=False)
    assert q.BERI.notna().all()
    assert (np.diff(np.sort(q[STAGES].to_numpy()), axis=1)[:, 0] > 1e-9).all()
    q["weak"] = q[STAGES].idxmin(axis=1)
    q["room_peak"] = q[["max_room", "max_N", "max_C"]].max(axis=1)
    return q


def additional_events(raw, history):
    q = case_panels(raw, "D")
    # Keep the original sampling frame, including designs with no usable event.
    sampled = raw[raw.groups.str.contains("D") & raw.balanced].set_index(KEY).index.unique()
    table = q[q.balanced].pivot(index=KEY, columns="event", values="BERI")
    table = table.reindex(sampled)
    complete = table.dropna()
    common = complete.loc[complete.index.isin(history.index)]
    assert (len(table), len(complete), common.shape) == (80, 62, (59, 4))
    baseline = history.loc[common.index]
    tied = lowest(baseline.groupby(level=["pid", "floor"]).transform("median"), 6)
    np.testing.assert_allclose(tied[tied > 0], np.full(7, 6 / 7))
    rows = []
    for e, date in EXTRA.items():
        _, group, design = compare(baseline, common[e])
        rho = baseline.rank().corr(common[e].rank())
        rows.append([date, table[e].count(), rho, design * 100, group * 100])
    result = pd.DataFrame(rows, columns=["event", "scored of 80", "rho",
                                         "individual %", "type and floor %"])
    print("Additional events, lowest six in the 59 common designs")
    print(result.round(3).to_string(index=False))
    scores = result[["individual %", "type and floor %"]]
    np.testing.assert_allclose(scores.mean(), [75, 50])
    np.testing.assert_allclose(scores.iloc[:, 0] / 100, np.array([5, 4, 4, 5]) / 6)
    np.testing.assert_allclose(scores.iloc[:, 1] / 100, np.array([3, 2, 5, 4]) / 7)
    print("Mean overlap (%)", *scores.mean().round(2))
    # These targeted tenements are separate from the stratified ranking panel.
    profiles = q[q.original14].pivot(index=KEY, columns="event", values="weak").dropna()
    changed = profiles.nunique(axis=1).gt(1).sum()
    assert (len(profiles), changed) == (13, 8)
    print("Tenements changing weakest stage in the four additional events:",
          changed, "of", len(profiles))


def routines(raw):
    q = case_panels(raw, "A")
    ten = q[q.original14]
    pairs = ten[ten.event == 66].merge(ten[ten.event == 90], on=KEY + ["profile", "sp"],
                                       validate="1:1", suffixes=("_17", "_23"))
    opposite = (pairs.C_23 > pairs.C_17) & (pairs.O_23 < pairs.O_17)
    cool = (pairs.room_peak_17 <= 45) & (pairs.room_peak_23 <= 45)
    assert (len(pairs), opposite.sum(), cool.sum(), opposite[cool].sum()) == (167, 151, 147, 131)
    print("Opposing changes for routine and setpoint combinations:",
          opposite.sum(), "of", len(pairs), "and", opposite[cool].sum(), "of",
          cool.sum(), "when living and sleeping rooms stayed at or below 45 deg C")


def outage_timing(raw):
    """The nine starts and durations are runs with actual restoration."""
    def largest(values, start):
        return (values[start] >= values.max(axis=1) - 1e-7).sum()

    sub = raw[raw.groups.str.contains("B") & raw.ok]
    base = sub[sub.span == 0][RUN + ["maxT"]].rename(columns={"maxT": "baseline_max"})
    q = sub[sub.span > 0].merge(base, on=RUN, validate="m:1")
    q["extra"] = q.S - q.S0
    q["no_hot"] = (q.maxT <= 45) & (q.baseline_max <= 45)
    by = KEY + ["event"]
    assert not q.duplicated(by + ["span", "hr"]).any()
    assert set(q.span) == {6, 12, 24} and set(q.hr) == {-1, 9, 21}
    q = q[q.groupby(by).hr.transform("size") == 9]
    strict = q[q.groupby(by).no_hot.transform("all")]
    ten = q[q.original14]
    strict_ten = strict[strict.pid == TENEMENT]
    counts = strict.drop_duplicates(by).pid.value_counts().to_dict()
    assert counts == {"res_public_rental": 8, "res_subsidised_sale": 4,
                      "res_private_highrise": 1, TENEMENT: 4}
    print("Strict sample by design and event:", counts)
    # One operating design (slot 3) crossed with two floors and two household groups.
    panel = q[q.balanced & (q.slot == 3)]
    assert panel.drop_duplicates(by).groupby("pid").size().tolist() == [8] * 5
    samples = [
        ("Persistent tenements", ten, (28, 18, 23)),
        ("Five housing types", panel, (40, 32, 38)),
        ("Strict sample (four housing types)", strict, (17, 11, 15)),
        ("Tenements within strict sample", strict_ten, (4, 2, 4)),
    ]
    for label, frame, expected in samples:
        day = frame[frame.span == 24]
        dh = day.pivot(index=by, columns="hr", values="DH32")
        extra = day.pivot(index=by, columns="hr", values="extra")
        measured = (len(dh), largest(dh, -1), largest(extra, 21))
        assert measured == expected, (label, measured)
        print(label, "pairs, highest DH32 at peak start, highest extra deficit at 21:00:",
              *measured)
        if frame is ten:
            print("Median 24 h DH32 (K h), starts 09:00, peak, 21:00:",
                  *dh[[9, -1, 21]].median().round(2))
    peak = ten[ten.hr == -1].pivot(index=by, columns="span", values=["DH32", "extra"])
    assert (peak["DH32"][24] > peak["DH32"][6]).sum() == 28
    assert (peak["extra"][24] < peak["extra"][6]).sum() == 19


def capacities(raw, stages):
    low, high = (case_panels(raw, "C", cap) for cap in (70, 85))
    index = KEY + ["event"]
    sampled = raw[raw.groups.str.contains("C") & (raw.cap == 70)].set_index(index).index
    old = stages[stages.domain == "R"].set_index(index).loc[sampled]
    reference = low.set_index(index).reindex(sampled)
    assert len(sampled) == 176 and reference.BERI.count() == 174
    np.testing.assert_allclose(reference.BERI, old.four_local, rtol=0, atol=1e-10, equal_nan=True)
    valid = reference.BERI.notna()
    np.testing.assert_allclose(reference.loc[valid, STAGES], old.loc[valid, STAGES],
                               rtol=0, atol=1e-10)
    print("Reproduced all four stage scores for", valid.sum(), "of", len(sampled),
          "comparisons. Both incomplete combinations remained incomplete.")
    pairs = low[low.balanced].merge(high[high.balanced], on=RUN, validate="1:1",
                                    suffixes=("_70", "_85"))
    reduction = 1 / pairs.C_70 - 1 / pairs.C_85
    changed = (pairs.weak_70 != pairs.weak_85).sum()
    assert len(pairs) == 158 and (reduction > 1e-8).all()
    assert round(reduction.median(), 3) == .242 and changed == 33
    print("Capacity pairs:", len(pairs), "median reduction (K):",
          round(reduction.median(), 3), "weakest stage changed:", changed)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the numerical checks.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path,
                        default=DATA / "supplementary_design_cases.csv.gz")
    source = parser.parse_args().summary
    raw = pd.read_csv(source, usecols=FIELDS, float_precision="round_trip")
    assert not raw.duplicated(RUN + ["cap", "span", "hr"]).any()
    assert (len(raw), raw.ok.sum()) == (3428, 3354)
    print("Supply simulations, total and accepted (shared cases counted in each experiment)")
    for tag, n, passed in [("A", 1296, 1295), ("B", 600, 600),
                           ("C", 704, 699), ("D", 1056, 988)]:
        part = raw[raw.groups.str.contains(tag)]
        assert (len(part), part.ok.sum()) == (n, passed)
        print(tag, len(part), part.ok.sum())
    stages = pd.read_csv(DATA / "design_stages.csv", float_precision="round_trip")
    history, persistent = reference_designs(stages)
    flagged = raw.set_index(KEY).index.isin(persistent)
    assert (flagged == raw.original14).all()
    matched_designs(stages)
    tenement_contrast(stages, persistent)
    additional_events(raw, history)
    routines(raw)
    outage_timing(raw)
    capacities(raw, stages)


if __name__ == "__main__":
    main()
