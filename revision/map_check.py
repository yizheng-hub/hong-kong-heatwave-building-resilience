"""Rebuild component scores from the revision tables in an isolated output directory."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import pandas as pd
from workspace_paths import RUN, CODE

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        shutil.copyfile(RUN / "review205_map/score.py", folder / "score.py")
        subprocess.run(
            [sys.executable, "-B", folder / "score.py", "review205/post_groups.csv"], cwd=RUN, check=True
        )
        (result,) = folder.glob("update_*")
        figures = CODE / "revision/Source_data/Figure_source_data"
        events = sorted(result.glob("0*.parquet"))
        if len(events) != 8:
            raise ValueError("Expected eight event maps")
        for p in events:
            actual = pd.read_parquet(p)
            pd.testing.assert_frame_equal(
                actual, pd.read_parquet(figures / p.name), rtol=1e-10, atol=1e-10
            )
            print(p.stem, len(actual), actual.BERI.count())
        score = pd.read_parquet(result / "0085.parquet")
        fixed = pd.read_parquet(figures / "stock85.parquet")
        pd.testing.assert_frame_equal(score, fixed[score.columns], rtol=1e-10, atol=1e-10)
        counts = pd.read_parquet(result / "median8.parquet")
        pd.testing.assert_frame_equal(
            counts, pd.read_parquet(RUN / "review205_map" / result.name / "median8.parquet")
        )
        print("All events", counts.BERI.count())
