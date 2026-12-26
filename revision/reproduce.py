"""Recalculate design scores and persistence from the published simulation aggregates."""
from pathlib import Path
from math import ceil
from itertools import combinations
import hashlib
import numpy as np
import pandas as pd
from residential_exposure import verify

if not __debug__:
    raise RuntimeError("Run without -O")
data = Path(__file__).resolve().parent / "Source_data/Figure_source_data"
for name, expected in {'stages207.csv': '80c699d3f9469e42a927a5055e82153ffcb7cfee35f949415e4071d5a3a2f727', 'scores.csv.gz': 'daf19b54c68198d83fcf169d6c0cbfcaa506e01a7a9a32ab988518e01bc73cc7'}.items():
    assert hashlib.sha256((data/name).read_bytes()).hexdigest() == expected, name
s = pd.read_csv(data/"stages207.csv").fillna({"arm":"-"})
key = ["pid","floor","slot","arm"]
assert len(s)==5200 and not s.duplicated(["event",*key]).any()
assert s.groupby("event").size().tolist()==[650]*8
g = s.dropna(subset=["four_local"]).copy()
assert (g[["H","Hocc","hR"]]>0).all().all()
D = np.column_stack([g.B/g.H,(g.B+g.dB)/g.H,g.DH32/g.Hocc,g.S/g.hR])
scores = 1/(1+D)
np.testing.assert_allclose(scores,g[list("NCOR")],atol=1e-10,rtol=1e-10)
g["score"] = scores.mean(axis=1)
np.testing.assert_allclose(g.score,g.four_local,atol=1e-10,rtol=1e-10)
g["weakest"] = g[list("NCOR")].idxmin(axis=1)
for domain, n, low, changed in [("R",313,14,14),("B",64,3,2)]:
    part = g[g.domain==domain]
    x = part.pivot(index=key,columns="event",values="score").dropna()
    assert x.shape==(n,8)
    k = ceil(n/10)
    selected = x.round(10).rank(method="max")<=k
    assert (selected.sum()==k).all()
    overlap = [sum(selected[a]&selected[b])/k for a,b in combinations(x.columns,2)]
    persistent = x.index[selected.all(axis=1)]
    weak = part.pivot(index=key,columns="event",values="weakest").loc[persistent]
    assert len(weak)==low and (weak.nunique(axis=1)>1).sum()==changed
    print(domain,"eligible",len(part),"common",n,"mean pairwise overlap",np.mean(overlap),
          "persistently low",low,"weakest stage changed",changed)
a = pd.read_csv(data/"scores.csv.gz",float_precision="round_trip")
assert len(a)==215610
np.testing.assert_allclose(a[list("NCOR")].mean(axis=1),a.BERI,rtol=1e-10,atol=1e-10)
print("2022 scored components",len(a))

verify()
