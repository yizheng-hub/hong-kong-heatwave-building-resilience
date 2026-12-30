"""Reconstruct the formal feedback path. Only explicit run launches the engine."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile
import pyarrow as pa
import numpy as np
from feedback_check import cases, replay, sha, read
from replay import engine_id, digest, catalog
from workspace_paths import ENGINE, CODE, BACKUP, RUN, OVERFLOW


class Worker:
    def __init__(self, output=None):
        if not __debug__:
            raise RuntimeError("Run without -O")
        self.output = output
        self.read_only = False
        self.engine = engine_id(ENGINE)
        self.index = None

    def check_warnings(self, key, folder):
        if self.index is None:
            self.index = catalog(RUN, OVERFLOW)
        source = self.index[key][1]
        if source.suffix == ".zip":
            with zipfile.ZipFile(source) as z:
                manifest = json.loads(z.read("manifest.json"))
                packed = z.read("eplusout.err.zst")
        else:
            manifest = read(source / "manifest.json")
            packed = (source / "eplusout.err.zst").read_bytes()
        with pa.input_stream(pa.BufferReader(packed), compression="zstd") as stream:
            old = stream.read()
        assert digest(old) == manifest["receipt"]["files"]["eplusout.err"]

        def messages(data):
            return [line.strip() for line in data.splitlines() if line.strip().startswith(b"** ")]

        if messages(old) != messages((folder / "eplusout.err").read_bytes()):
            raise ValueError((key, "Changed EnergyPlus diagnostics"))

    def __call__(self, case, i, key, idf, schedule, weather, archive):
        actual = digest(("primary" + idf + schedule + sha(weather) + self.engine).encode())
        if self.output is None:
            assert (archive / "in.idf").read_text() == idf
        if actual != key:
            if not i:
                raise ValueError((case, i, "Base input mismatch"))
            # Only allow serialization noise verified against the archived feedback schedule.
            reference = (archive / "schedules.csv").read_text()
            np.testing.assert_allclose(
                np.loadtxt(schedule.splitlines(), delimiter=","),
                np.loadtxt(reference.splitlines(), delimiter=","),
                rtol=1e-7,
                atol=1e-7,
            )
            if digest(("primary" + idf + reference + sha(weather) + self.engine).encode()) != key:
                raise ValueError(key)
            schedule = reference
        if self.output is None:
            return archive
        dest = self.output / key
        if dest.exists():
            record = read(dest / "receipt.json")
            if record["key"] != key:
                raise ValueError(dest)
            for n in (
                "in.idf",
                "schedules.csv",
                "w.epw",
                "eplusout.sql",
                "eplusout.err",
                "eplusout.end",
            ):
                if record["files"][n] != sha(dest / n):
                    raise ValueError(dest / n)
            if (
                (dest / "in.idf").read_text() != idf
                or (dest / "schedules.csv").read_text() != schedule
                or sha(dest / "w.epw") != sha(weather)
            ):
                raise ValueError(dest)
            self.check_warnings(key, dest)
            return dest
        if self.read_only:
            raise FileNotFoundError(dest)
        if (self.output / "STOP.json").exists() or shutil.disk_usage(self.output).free < 10 * 2**30:
            raise RuntimeError("Stopped before launch")
        with tempfile.TemporaryDirectory(dir=self.output) as td:
            work = Path(td) / key
            work.mkdir()
            (work / "in.idf").write_bytes(idf.encode())
            (work / "schedules.csv").write_bytes(schedule.encode())
            shutil.copyfile(weather, work / "w.epw")
            with (work / "stdout.log").open("xb") as log:
                subprocess.run(
                    [ENGINE / "energyplus.exe", "-w", "w.epw", "in.idf"],
                    cwd=work,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            if "EnergyPlus Completed Successfully" not in (work / "eplusout.end").read_text():
                raise RuntimeError((case, i))
            if any(
                tag in (work / "eplusout.err").read_bytes()
                for tag in (b"** Severe  **", b"**  Fatal  **")
            ):
                raise RuntimeError((case, i, "Solver errors"))
            self.check_warnings(key, work)
            files = {
                n: sha(work / n)
                for n in (
                    "in.idf",
                    "schedules.csv",
                    "w.epw",
                    "eplusout.sql",
                    "eplusout.err",
                    "eplusout.end",
                )
            }
            (work / "receipt.json").write_text(
                json.dumps(dict(key=key, case=case, iteration=i, files=files))
            )
            work.rename(dest)
        return dest


def verify(row):
    return replay(row, Worker())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "run"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case")
    args = parser.parse_args()
    selected = [r for r in cases() if not args.case or args.case == r["case"]]
    if not selected:
        parser.error("Unknown case")
    if args.action == "verify":
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(4) as pool:
            for r, n in zip(selected, pool.map(verify, selected)):
                print(r["case"], n, flush=True)
    else:
        if not args.output:
            parser.error("Specify output directory")
        path = args.output.resolve()
        if path.is_relative_to(CODE.parent) or path.is_relative_to(BACKUP):
            parser.error("Use isolated storage")
        path.mkdir(parents=True, exist_ok=True)
        worker = Worker(path)
        for r in selected:
            print(r["case"], replay(r, worker), flush=True)
