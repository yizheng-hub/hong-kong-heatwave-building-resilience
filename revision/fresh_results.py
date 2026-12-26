"""Regenerate the signed experiments and validate new SQL before using fresh outputs."""

from pathlib import Path
import argparse
import os
import tempfile
import numpy as np
from workspace_paths import CODE, BACKUP, historical
from continue_feedback import Worker, cases, replay, read, sha
from sql_series import extract
import shutil


def fresh(root, receipt, case):
    dest = root / receipt["key"]
    manifest = read(dest / "receipt.json")
    sql = dest / "eplusout.sql"
    assert manifest["key"] == receipt["key"] and sha(sql) == manifest["files"]["eplusout.sql"]
    actual = extract(sql, case)
    ref = historical(receipt["series"])
    if os.name == "nt" and ref.drive.endswith(":"):
        ref = Path("\\\\?\\" + str(ref))
    assert sha(ref) == receipt["series_hash"]
    with np.load(ref) as old:
        for name, val in actual.items():
            if name in ("event", "off", "stamp"):
                np.testing.assert_array_equal(val, old[name])
            else:
                np.testing.assert_allclose(
                    val, old[name], rtol=1e-7, atol=1e-7, err_msg=case + " " + name
                )
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "check"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    root = args.output.resolve()
    if root.is_relative_to(CODE.parent) or root.is_relative_to(BACKUP):
        parser.error("Use a separate directory")
    if args.action == "run":
        root.mkdir(parents=True, exist_ok=True)
    worker = Worker(root)
    if args.action == "check":
        worker.read_only = True
    import regenerate

    todo = list(regenerate.jobs())
    assert len(todo) == 14857
    keys = set()
    for n, job in enumerate(todo, 1):
        key = regenerate.check(job, worker)
        assert key not in keys
        keys.add(key)
        if n % 100 == 0:
            print("Base", n, flush=True)
    for row in cases():
        print(row["case"], replay(row, worker), flush=True)
    assert len(list(root.glob("*/receipt.json"))) == 15666
    import results_check, map_check

    with tempfile.TemporaryDirectory(dir=root) as td:
        folder = Path(td)
        results_check.check(folder, root)
        map_check.check(folder)
        shutil.copytree(folder, root / ("verified_" + folder.name))


if __name__ == "__main__":
    main()
