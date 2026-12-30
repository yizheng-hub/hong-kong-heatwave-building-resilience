"""Use archived solver files as fixtures. Never launch a solver."""

from pathlib import Path
import json
import shutil
import tempfile
from unittest.mock import patch
import pyarrow as pa
from workspace_paths import RUN, historical
from continue_feedback import Worker, cases, replay, read, sha
from fresh_results import fresh
from regenerate import check, jobs


def restore(folder, receipt):
    source = historical(receipt["archive"])
    dest = folder / receipt["key"]
    dest.mkdir()
    names = ("in.idf", "schedules.csv", "w.epw", "eplusout.sql", "eplusout.err", "eplusout.end")
    for name in names:
        with pa.input_stream(str(source / (name + ".zst")), compression="zstd") as z:
            (dest / name).write_bytes(z.read())
    files = {n: sha(dest / n) for n in names}
    assert all(files[n] == read(source / "manifest.json")["receipt"]["files"][n] for n in names)
    (dest / "receipt.json").write_text(json.dumps(dict(key=receipt["key"], files=files)))
    return dest


def test(root):
    worker = Worker(root)
    worker.read_only = True
    job = next(jobs())
    annual = read(
        RUN / "review196_candidate/results/Split_res_old_lowrise_tenement__middle__ANNUAL__0.json"
    )
    dest = restore(root, annual)
    check(job, worker)
    fresh(root, annual, job[1])
    original = (dest / "eplusout.err").read_bytes()
    try:
        (dest / "eplusout.err").write_bytes(b"** Warning ** changed")
        worker.check_warnings(annual["key"], dest)
    except ValueError:
        pass
    else:
        raise AssertionError("Changed warnings accepted")
    (dest / "eplusout.err").write_bytes(original)
    (dest / "in.idf").write_text("damaged")
    try:
        check(job, worker)
    except ValueError:
        pass
    else:
        raise AssertionError("Corrupt input accepted")
    row = next(r for r in cases() if r["case"] == "com_restaurant__top__HW_O24_SYNC__0085-0")
    source = RUN / "review205" / row["case"]
    restore(root, read(source / "zero.json"))
    try:
        replay(row, worker)
    except FileNotFoundError as e:
        assert e.args[0].name == read(source / "1.checked")["receipt"]["key"]
    else:
        raise AssertionError("Missing next round accepted")
    for i in range(1, int(row["cycles"]) + 1):
        record = read(source / f"{i}.checked")["receipt"]
        restore(root, record)
    assert replay(row, worker) == int(row["cycles"]) + 1
    fresh(root, read(source / "candidate.json")["receipt"], row["case"])
    # Exercise output promotion with a fixture in place of the executable.
    rebuilt = root / "mock"
    rebuilt.mkdir()
    worker.output = rebuilt
    worker.read_only = False

    def fixture(args, *, cwd, **kwargs):
        assert args[0].name == "energyplus.exe"
        for name in ("eplusout.sql", "eplusout.err", "eplusout.end"):
            shutil.copyfile(root / cwd.name / name, cwd / name)

    with patch("subprocess.run", side_effect=fixture) as calls:
        assert replay(row, worker) == calls.call_count == int(row["cycles"]) + 1
    assert replay(row, worker) == int(row["cycles"]) + 1
    fresh(rebuilt, read(source / "candidate.json")["receipt"], row["case"])
    print("Annual, corruption rejection, partial and completed feedback restart passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, patch(
        "subprocess.run", side_effect=AssertionError("Unexpected launch")
    ):
        test(Path(tmp))
