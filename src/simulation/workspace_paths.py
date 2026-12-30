"""Paths for the local revision workspace. Historical drive names are receipt aliases only."""
import json
import os
from pathlib import Path
import subprocess

CODE = Path(__file__).resolve().parents[2]
WORK = CODE / "local_workspace"
RUN = WORK / "03_Revision_Run"
BACKUP = Path(os.environ.get("HK_HEATWAVE_BACKUP", CODE.parent / "HK-Heatwave-Backup")).resolve()
OVERFLOW = BACKUP / "R1_203_Overflow"
SCRATCH = Path(os.environ.get("HK_HEATWAVE_SCRATCH", BACKUP.parent / "HK-Heatwave-Scratch")).resolve()
HISTORY = WORK / "AR1"
ENGINE = CODE / "software/energyplus/EnergyPlus-26.1.0-6f2e40d102-Windows-x86_64"
PIN = WORK / "machine_volumes.json"


def long_path(path):
    """Absolute extended-length path for Windows file I/O, including UNC shares."""
    name = os.path.abspath(path)
    if os.name != "nt" or name.startswith("\\\\?\\"):
        return Path(name)
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def geo_env(python):
    """Select the data files shipped with this Conda interpreter, without editing the system."""
    prefix = Path(python).resolve().parent
    env = os.environ.copy()
    for var, folder, marker in (("GDAL_DATA", "gdal", "header.dxf"), ("PROJ_DATA", "proj", "proj.db")):
        for base in (prefix / "Library/share", prefix / "share"):
            candidate = base / folder
            if (candidate / marker).is_file():
                env[var] = str(candidate)
                if var == "PROJ_DATA":
                    env["PROJ_LIB"] = str(candidate)
                break
        else:
            if not (Path(env.get(var, "")) / marker).is_file():
                raise FileNotFoundError(f"{var}: missing {marker} for {python}. Restore environment.lock.yml")
    return env


def historical(path):
    p = Path(path)
    if ".." in p.parts:
        raise ValueError(path)
    for old, new in (("D:/AR1", HISTORY), ("D:/HK-Heatwave-Backup", BACKUP),
                     ("F:/HK Heatwave Resilience/03_Revision_Run", RUN)):
        if p.is_relative_to(old):
            return new / p.relative_to(old)
    if any(p.is_relative_to(folder) for folder in (HISTORY, BACKUP, RUN)):
        return p
    raise ValueError(path)


def volumes():
    roots = {"F": RUN, "D": BACKUP, "scratch": SCRATCH}
    if not OVERFLOW.is_dir() or not (HISTORY / "r6").is_dir():
        raise FileNotFoundError("Check the backup and revision archives")
    if any(SCRATCH.is_relative_to(p) or p.is_relative_to(SCRATCH) for p in (HISTORY, RUN, BACKUP)):
        raise ValueError("Use an independent scratch folder")
    if not SCRATCH.is_dir() or SCRATCH.drive != BACKUP.drive or RUN.drive == BACKUP.drive:
        raise ValueError("Legacy two-volume dispatch requires separate project and backup drives, scratch on backup drive")
    cmd = "Get-Volume | Where-Object DriveLetter | Select-Object DriveLetter,HealthStatus,UniqueId | ConvertTo-Json"
    data = json.loads(subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd]))
    by_letter = {row["DriveLetter"]: row for row in (data if isinstance(data, list) else [data])}
    result = {k: by_letter[p.drive[0].upper()] for k,p in roots.items()}
    if any(r["HealthStatus"] not in (0, "Healthy") or not r["UniqueId"] for r in result.values()):
        raise RuntimeError("Unhealthy or unidentified volume")
    if result["F"]["UniqueId"] == result["D"]["UniqueId"]:
        raise RuntimeError("Shared volume")
    return result


def volume():
    current = volumes()
    if json.loads(PIN.read_bytes()) != {k:r["UniqueId"] for k,r in current.items()}:
        raise RuntimeError("Volume changed")
    return {k:current[k] for k in ("F", "D")}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    if args.register:
        with_data = {k:r["UniqueId"] for k,r in volumes().items()}
        with PIN.open("x") as f:
            json.dump(with_data, f)
    volume()
    print("Volume check passed")
