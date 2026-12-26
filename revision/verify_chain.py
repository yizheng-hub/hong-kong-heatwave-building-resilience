"""Check the complete local revision archive without launching EnergyPlus."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from workspace_paths import CODE, BACKUP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geo-python", required=True, type=Path)
    parser.add_argument("--backup", type=Path, default=BACKUP)
    args = parser.parse_args()
    geo = args.geo_python.resolve(strict=True)
    backup = args.backup.resolve(strict=True)
    env = dict(
        os.environ,
        HK_HEATWAVE_BACKUP=str(backup),
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )

    def run(script, *args, python=sys.executable):
        print("Checking", script, flush=True)
        subprocess.run([python, "-B", CODE / "revision" / script, *args], cwd=CODE, env=env, check=True)

    run("../src/check_inputs.py", "--full-local", python=geo)
    run("stock_check.py", python=geo)
    run("upstream_check.py", python=geo)
    run("replay.py", "verify")
    for name in ("regenerate", "feedback_check", "results_check", "map_check", "reproduce"):
        run(name + ".py")
    run("figures_check.py", "--geo-python", geo)
    run("Internal_review/verify.py")


if __name__ == "__main__":
    main()
