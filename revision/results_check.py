"""Recompute annual and event summaries without editing the original tables."""

import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from workspace_paths import RUN, CODE, historical


def mapped(name):
    p = historical(name)
    if os.name == "nt" and len(str(p)) >= 250 and p.drive.endswith(":"):
        return Path("\\\\?\\" + str(p))
    return p


def compare(x, path):
    pd.testing.assert_frame_equal(
        x.reset_index(drop=True), pd.read_csv(path), check_dtype=False, atol=1e-9, rtol=1e-9
    )


def check(tmp, fresh_root=None):
    os.chdir(RUN)
    annual = RUN / "review203_final/annual.py"
    text = annual.read_text(encoding="utf8").split("d.to_csv(")[0]
    text = text.replace(
        "Path(v['series']).drive.upper()=='F:'", "historical(v['series']).is_relative_to(RUN)"
    )
    text = text.replace(
        " v=json.loads(Path(r.receipt).read_bytes())",
        " v=json.loads(Path(r.receipt).read_bytes())\n original=v['series']",
    )
    text = text.replace("sha(v['series'])", "sha(mapped(original))").replace(
        "np.load(v['series'])", "np.load(mapped(original))"
    )
    env = dict(globals())
    if fresh_root is not None:
        from fresh_results import fresh
        from contextlib import nullcontext

        env.update(fresh=fresh, fresh_root=fresh_root, nullcontext=nullcontext)
        text = text.replace(
            "np.load(mapped(original))",
            "nullcontext(fresh(fresh_root,v,f'{r.pid}__middle__ANNUAL__{r.slot}'))",
        )
    exec(compile(text, str(annual), "exec"), env)
    compare(env["d"].rename_axis("month").reset_index(), annual.parent / "annual_keys.csv")
    env["d"].to_csv(tmp / "annual_keys.csv", index_label="month")
    print("Verified annual aggregates", flush=True)

    from pair_inputs import rebuild

    pairs = tmp / "pairs"
    rebuild(pairs, fresh_root)
    housing = []
    for path in sorted(pairs.glob("0*.csv")):
        housing.append(pd.read_csv(path).assign(event=path.stem))
    r = pd.concat(housing)
    r["slot"] = r.label.str.rsplit("-", n=1).str[-1].astype(int)
    script = RUN / "review205/check.py"
    text = script.read_text(encoding="utf8").split("if __name__")[0]
    text = (
        text.replace("ref.path", "mapped(ref.path)")
        .replace("Path(v['temp'])", "mapped(v['temp'])")
        .replace("Path(z0['temp'])", "mapped(z0['temp'])")
    )
    text = text.replace("sha(v['series'])", "sha(mapped(v['series']))").replace(
        "np.load(v['series'])", "np.load(mapped(v['series']))"
    )
    text = text.replace("old/'groups44.csv'", "pairs/'commercial.csv'")
    env = dict(__file__=str(script), mapped=mapped, pairs=pairs)
    if fresh_root is not None:
        env.update(fresh=fresh, fresh_root=fresh_root)
        text = text.replace(
            "rated=data(read(mapped(ref.path)))", "rated=fresh(fresh_root,read(mapped(ref.path)),key)"
        )
        text = (
            text.replace("x=data(v)", "x=fresh(fresh_root,v,k)")
            .replace("loc=mapped(v['temp'])", "loc=fresh_root/v['key']")
            .replace("base=mapped(z0['temp'])", "base=fresh_root/z0['key']")
        )
    exec(compile(text, str(script), "exec"), env)
    rows = []
    for case in json.loads((script.parent / "protocol.json").read_bytes())["keys"]:
        if (script.parent / case / "candidate.json").exists():
            rows.extend(env["assess"](case))
    assert len(rows) == 126
    post = pd.DataFrame(rows)
    if fresh_root is None:
        compare(post, script.parent / "post.csv")
    else:
        pd.testing.assert_frame_equal(
            post.drop(columns="sql"),
            pd.read_csv(script.parent / "post.csv").drop(columns="sql"),
            check_dtype=False,
            atol=1e-8,
            rtol=1e-8,
        )
    post.to_csv(tmp / "post.csv", index=False)
    c = env["g"].reset_index()
    c.to_csv(tmp / "post_groups.csv", index=False)
    c["event"] = c.event.astype(int)
    compare(c, script.parent / "post_groups.csv")
    print("Verified commercial feedback and paired groups", flush=True)
    f = pd.concat([r.assign(domain="R"), c.assign(domain="B", arm="commercial")])
    f["event"] = f.event.astype(int)
    cols = "event pid domain floor slot arm area hh B dB DH32 S H Hocc hR four_local N C O R".split()
    assert len(f) == 5200
    f[cols].assign(event=f.event.map("{:04d}".format)).to_csv(tmp / "stages207.csv", index=False)
    compare(f[cols], CODE / "revision/Source_data/Figure_source_data/stages207.csv")
    for k, b, h in zip("NCOR", [f.B, f.B + f.dB, f.DH32, f.S], [f.H, f.H, f.Hocc, f.hR]):
        np.testing.assert_allclose((h / (h + b)).where(h > 0), f[k], atol=1e-10)
    np.testing.assert_allclose(f[list("NCOR")].mean(axis=1, skipna=False), f.four_local, atol=1e-10)
    print("Verified all stage rows including missing values")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    import argparse, map_check

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        check(folder)
        map_check.check(folder)
    else:
        with tempfile.TemporaryDirectory() as folder:
            check(Path(folder))
            map_check.check(Path(folder))
