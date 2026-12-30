"""Check the complete local revision archive without launching EnergyPlus."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from workspace_paths import CODE, BACKUP, geo_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geo-python", required=True, type=Path)
    parser.add_argument("--backup", type=Path, default=BACKUP)
    args = parser.parse_args()
    geo = args.geo_python.resolve(strict=True)
    backup = args.backup.resolve(strict=True)
    overrides = dict(
        HK_HEATWAVE_BACKUP=str(backup),
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )

    geo_settings = dict(geo_env(geo), **overrides)
    env = dict(os.environ, **overrides)

    def run(script, *args, python=sys.executable):
        print("Checking", script, flush=True)
        settings = geo_settings if python == geo else env
        subprocess.run([python, "-B", CODE / "src/simulation" / script, *args], cwd=CODE, env=settings, check=True)

    run("../check_inputs.py", "--full-local", python=geo)
    run("stock_check.py", python=geo)
    run("spatial_inputs.py", python=geo)
    run("replay.py", "verify")
    run("continue_feedback.py", "verify")
    for name in ("regenerate", "check_restart", "../analysis/reproduce"):
        run(name + ".py")
    with tempfile.TemporaryDirectory() as td:
        results = Path(td) / "results"
        run("results_check.py", "--output", results)
        run("figures_check.py", "--geo-python", geo, "--results", results)
    run("../analysis/cross_event_checks.py")


if __name__ == "__main__":
    main()
