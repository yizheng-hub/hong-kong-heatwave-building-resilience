from __future__ import annotations

import argparse
import subprocess
import os
import tempfile
import sys

from data_preparation.paths import project_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the project analysis and figure workflow.")
    parser.add_argument("--kernel", default="hk-heatwave", help="Jupyter kernel name")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without drawing figures")
    parser.add_argument("--full-local", action="store_true", help="Verify the complete local raw/runtime inventory")
    parser.add_argument("--report", help="Optional JSON validation report path, relative to the project root")
    parser.add_argument("--legacy", action="store_true", help="Run the original 23-figure notebook")
    parser.add_argument("--figures", action="store_true", help="Render the eight figures with public inputs")
    args = parser.parse_args()

    paths = project_paths()
    if args.figures and (args.check_only or args.legacy or args.full_local or args.report):
        parser.error("--figures is for the published analysis and cannot be combined with validation-only options")
    if not (args.legacy or args.full_local or args.report):
        subprocess.run([sys.executable, "-B", paths.root / "src/run_analysis.py", "--published"], check=True)
        if args.figures:
            for script in ("Fig3", "Fig6", "Fig7", "Fig8", "S25", "S3_17"):
                command = [sys.executable, "-B", paths.root / "plot" / (script + ".py")]
                if script == "S3_17":
                    command.append("--published")
                work = paths.intermediate / "beri"
                work.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=work) as scratch:
                    env = dict(os.environ, TMPDIR=scratch, TMP=scratch, TEMP=scratch, MPLBACKEND="Agg")
                    subprocess.run(command, cwd=paths.root, env=env, check=True)
            for stem in ("Fig3", "Fig6", "Fig7", "Fig8", "S8", "S10", "S15", "S25"):
                for suffix in (".png", ".pdf"):
                    path = paths.figures / "beri" / (stem + suffix)
                    if not path.is_file() or not path.stat().st_size:
                        raise FileNotFoundError(path)
        return 0
    validation = [sys.executable, str(paths.root / "src" / "check_inputs.py")]
    if args.full_local:
        validation.append("--full-local")
    if args.report:
        validation.extend(["--report", args.report])
    subprocess.run(validation, check=True)
    if args.check_only or not args.legacy:
        return 0

    paths.figures.mkdir(parents=True, exist_ok=True)
    for existing_figure in paths.figures.glob("*.png"):
        existing_figure.unlink()
    command = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        str(paths.notebook),
        "--output",
        "plot.executed.ipynb",
        "--output-dir",
        str(paths.intermediate),
        "--ExecutePreprocessor.timeout=1800",
        f"--ExecutePreprocessor.kernel_name={args.kernel}",
    ]
    subprocess.run(command, cwd=paths.root, check=True)
    png_files = sorted(paths.figures.glob("*.png"))
    if len(png_files) != 23:
        raise RuntimeError(f"Expected 23 PNG figures, found {len(png_files)}.")
    subprocess.run(
        [sys.executable, str(paths.root / "src" / "data_preparation" / "build_data_dictionary.py")],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(paths.root / "src" / "data_preparation" / "build_checksums.py")],
        check=True,
    )
    subprocess.run(validation, check=True)
    print(f"Generated {len(png_files)} PNG figures in {paths.figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
