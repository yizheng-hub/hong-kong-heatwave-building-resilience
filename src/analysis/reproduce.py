"""Recalculate design scores and persistence from the published simulation aggregates."""
from pathlib import Path
from math import ceil
from itertools import combinations
import hashlib
import json
import numpy as np
import pandas as pd
from residential_exposure import verify
from population_sensitivity import verify_population

if not __debug__:
    raise RuntimeError("Run without -O")
data = Path(__file__).resolve().parents[2] / "result/figure_source_data"
for name, expected in {'design_stages.csv': '7a4073633618fe173cd981f90d78a688c856e4271d513d966a0808b154f11d17', 'scores.csv.gz': '6c987280807d5adbed931ccb679fe6139545f0341bef55925427cfee2f2af7f3'}.items():
    assert hashlib.sha256((data/name).read_bytes()).hexdigest() == expected, name
s = pd.read_csv(data/"design_stages.csv").fillna({"arm":"-"})
key = ["pid","floor","slot","arm"]
assert len(s)==5200 and not s.duplicated(["event",*key]).any()
settings = json.loads((data.parents[1] / "config/beri.json").read_text(encoding="utf8"))
assert sorted(s.event.unique()) == settings["historical_events"]
assert (s.groupby("event").size() == settings["designs"]).all()
g = s.dropna(subset=["four_local"]).copy()
assert (g[["H","Hocc","hR"]]>0).all().all()
D = np.column_stack([g.B/g.H,(g.B+g.dB)/g.H,g.DH32/g.Hocc,g.S/g.hR])
scores = 1/(1+D)
np.testing.assert_allclose(scores,g[settings["stages"]],atol=1e-10,rtol=1e-10)
g["score"] = scores.mean(axis=1)
np.testing.assert_allclose(g.score,g.four_local,atol=1e-10,rtol=1e-10)
g["weakest"] = g[settings["stages"]].idxmin(axis=1)
for domain, n, low, changed in [("R",313,14,14),("B",68,3,2)]:
    part = g[g.domain==domain]
    x = part.pivot(index=key,columns="event",values="score").dropna()
    assert x.shape==(n,8)
    k = ceil(n/10)
    selected = x.round(10).rank(method="max")<=k
    assert (selected.sum()==k).all()
    overlap = [sum(selected[a]&selected[b])/k for a,b in combinations(x.columns,2)]
    held_out = []
    for event in x:
        training = x.drop(columns=event).median(axis=1).round(10)
        shortlist = training.rank(method="max") <= k
        assert shortlist.sum() == k
        held_out.append((shortlist & selected[event]).sum()/k)
    print(domain, "mean held-out overlap", np.mean(held_out))
    assert round(100*np.mean(held_out), 1) == (75.8 if domain == "R" else 76.8)
    persistent = x.index[selected.all(axis=1)]
    weak = part.pivot(index=key,columns="event",values="weakest").loc[persistent]
    assert len(weak)==low and (weak.nunique(axis=1)>1).sum()==changed
    print(domain,"eligible",len(part),"common",n,"mean pairwise overlap",np.mean(overlap),
          "persistently low",low,"weakest stage changed",changed)
a = pd.read_csv(data/"scores.csv.gz",float_precision="round_trip")
assert len(a)==215611
np.testing.assert_allclose(a[settings["stages"]].mean(axis=1),a.BERI,rtol=1e-10,atol=1e-10)
print("2022 scored components",len(a))

verify()
verify_population()
