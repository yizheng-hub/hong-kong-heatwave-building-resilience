"""Rebuild component scores from the revision tables in an isolated output directory."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import pandas as pd
from workspace_paths import RUN, CODE


def check(pairs=None):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        source = (RUN / "review205_map/score.py").read_text(encoding="utf8")
        groups = RUN / "review205/post_groups.csv"
        if pairs is not None:
            groups = pairs / "post_groups.csv"
            source = source.replace(
                "Path('review203c36/groups44.csv')", repr(str(pairs / "pairs/commercial.csv"))
            )
            source = source.replace(
                "f'review203_effect/support31/{e}.csv'",
                repr(str(pairs / "pairs")) + " + '/' + e + '.csv'",
            )
        (folder / "score.py").write_text(source, encoding="utf8")
        subprocess.run([sys.executable, "-B", folder / "score.py", groups], cwd=RUN, check=True)
        (result,) = folder.glob("update_*")
        figures = CODE / "local_workspace/analysis_snapshot/Source_data/Figure_source_data"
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
            counts, pd.read_parquet(RUN / "review205_map" / "update_0b6504f240b9" / "median8.parquet")
        )
        print("All events", counts.BERI.count())
        if pairs is not None:
            from residential_exposure import verify

            shutil.copytree(result, pairs / "maps")
            verify(pairs)


if __name__ == "__main__":
    check()
