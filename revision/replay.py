"""Portable EnergyPlus input replay. Listing and verification never start a solver."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

import pyarrow as pa

CODE = Path(__file__).resolve().parents[1]
ENGINE = "EnergyPlus-26.1.0-6f2e40d102-Windows-x86_64"
FILES = ("in.idf", "schedules.csv", "w.epw")
EVENTS = "0049 0052 0054 0058 0066 0068 0085 0090".split()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def engine_id(engine):
    pins = json.loads(Path(__file__).with_name("engine_hashes.json").read_bytes())
    for name, expected in pins.items():
        with (engine / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Engine mismatch: " + name)
    return "".join(pins[n] for n in ("energyplus.exe", "energyplusapi.dll", "Energy+.idd"))


def catalog(run, overflow):
    cases = {}

    def add(group, path, key):
        if not re.fullmatch("[a-f0-9]{64}", key) or not path.exists():
            raise ValueError(path)
        if key in cases:
            raise ValueError(("Duplicate", path, cases[key]))
        cases[key] = (group, path)

    annual = {r["key"] for r in rows(run / "review203_final/annual_keys.csv")}
    for p in (run / "review202").glob("s*/*/results/archive/*/manifest.json"):
        add("annual", p.parent, p.parent.name)
    for row in rows(run / "review201/dependencies.csv"):
        if row["event"] == "annual" and row["key"]:
            add("annual", (run / row["evidence"]).parent / "archive" / row["key"], row["key"])
    if set(cases) != annual or len(annual) != 120:
        raise ValueError("Annual design inventory mismatch")

    for row in rows(run / "review203_plan/restored.csv"):
        key = row["key"]
        add("prior", (run / row["receipt"]).parent / "archive" / key, key)
    for event in EVENTS:
        for folder in (run / "review203" / event, overflow / event):
            for path in (folder / "packs").glob("*.zip"):
                add("housing", path, path.stem)
    for folder in (run / "review203c29/v1", overflow / "commercial42"):
        for path in (folder / "packs").glob("*.zip"):
            add("commercial", path, path.stem)
    for p in (overflow / "commercial42/pilot43/archive").glob("*/manifest.json"):
        add("pilot", p.parent, p.parent.name)
    for row in rows(run / "review205/ledger.csv"):
        folder = overflow / "review205" / row["case"] / "archive"
        paths = list(folder.glob("*/manifest.json"))
        if len(paths) != int(row["calls"]):
            raise ValueError(folder)
        for p in paths:
            add("feedback", p.parent, p.parent.name)
    for path in run.glob("review203_hot*/pairs0*/packs/*.zip"):
        add("supplement", path, path.stem)
    ids = sorted(f"{group} {key}" for key, (group, _) in cases.items())
    if digest("\n".join(ids).encode()) != "c7d8e2860a155e7e9d581f989166eb079760c5b3547986e461d7477a939f61d8":
        raise ValueError("Incomplete or changed experiment catalog")
    return cases


def inputs(path, key, engine):
    def unpack(read):
        manifest = json.loads(read("manifest.json"))
        receipt = manifest["receipt"]
        if receipt["key"] != key:
            raise ValueError(path)
        result = {}
        for name in FILES:
            packed = read(name + ".zst")
            if [digest(packed), len(packed)] != manifest["packed"][name]:
                raise ValueError((path, name))
            with pa.input_stream(pa.BufferReader(packed), compression="zstd") as f:
                raw = f.read()
            if digest(raw) != receipt["files"][name]:
                raise ValueError((path, name))
            result[name] = raw
        return result

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            data = unpack(z.read)
    else:
        data = unpack(lambda name: (path / name).read_bytes())
    model = b"".join(data[n].replace(b"\r\n", b"\n") for n in FILES[:2])
    if digest(b"primary" + model + (digest(data["w.epw"]) + engine).encode()) != key:
        raise ValueError("Input fingerprint mismatch: " + key)
    if re.search(rb"[a-zA-Z]:[\\/]", data["in.idf"]):
        raise ValueError("Absolute path in model: " + key)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=CODE / "local_workspace")
    parser.add_argument("--backup", type=Path, default=Path(os.environ.get("HK_HEATWAVE_BACKUP", CODE.parent / "HK-Heatwave-Backup")))
    parser.add_argument("--engine", type=Path, default=CODE / "software/energyplus" / ENGINE)
    parser.add_argument("--key")
    parser.add_argument("--batch", action="store_true", help="Process one whole group in a new output directory")
    parser.add_argument("--group")
    parser.add_argument("--output", type=Path)
    parser.add_argument("action", choices=["list", "verify", "prepare", "run"], nargs="?", default="verify")
    args = parser.parse_args()
    engine = args.engine.resolve()
    fingerprint = engine_id(engine)
    workspace, backup = args.workspace.resolve(), args.backup.resolve()
    if os.name == "nt":
        # The longest historical series paths exceed the legacy Windows limit.
        def extended(p):
            return Path("\\\\?\\" + str(p)) if p.drive.endswith(":") else p
        workspace, backup = extended(workspace), extended(backup)
    cases = catalog(workspace / "03_Revision_Run", backup / "R1_203_Overflow")
    selected = [(key, group, p) for key, (group, p) in sorted(cases.items())
                if (not args.group or group == args.group) and (not args.key or key == args.key)]
    if not selected:
        parser.error("No matching case")
    if args.action in ("prepare", "run"):
        if not args.output or not (bool(args.key) ^ args.batch) or (args.batch and not args.group):
            parser.error("Specify --output plus either --key or --group with --batch")
        output = args.output.resolve()
        if any(output.is_relative_to(p.resolve()) for p in (args.workspace, args.backup, engine)):
            parser.error("Select an output outside the input archives and engine")
        if args.batch and output.exists():
            parser.error("Batch output must be new")
    for j, (key, group, path) in enumerate(selected, 1):
        if args.action == "list":
            print(group, key)
            continue
        data = inputs(path, key, fingerprint)
        if args.action == "verify":
            if j % 1000 == 0 or j == len(selected):
                print("Verified", j, "of", len(selected), flush=True)
            continue
        if (output / "STOP.json").exists():
            raise RuntimeError("Stop requested")
        out = output / key
        out.mkdir(parents=True, exist_ok=False)
        for name, raw in data.items():
            (out / name).write_bytes(raw)
        if args.action == "run":
            if (output / "STOP.json").exists():
                raise RuntimeError("Stop requested")
            if shutil.disk_usage(out).free < 10 * 2**30:
                raise RuntimeError("Insufficient free space")
            with (out / "stdout.log").open("xb") as log:
                subprocess.run([engine / "energyplus.exe", "-w", "w.epw", "in.idf"],
                               cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
            if "EnergyPlus Completed Successfully" not in (out / "eplusout.end").read_text():
                raise RuntimeError("Review solver output")


if __name__ == "__main__":
    main()
