"""Small isolated fixtures for migration. No EnergyPlus or project data required."""

from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
import unittest
import subprocess
import os
from unittest.mock import patch
from migrate import MAIN, ARCHIVE, migrate, long_path
from workspace_paths import geo_env


class MigrationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=long_path(gettempdir()))
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "src"
        self.backup = self.src / ARCHIVE
        self.dest = self.src.parent / "new PC"
        for name in [
            MAIN[0] + "/local_workspace/03_Revision_Run",
            MAIN[1] + "/revised",
            ARCHIVE + "/R1_203_Overflow",
        ]:
            (self.src / name).mkdir(parents=True)
        self.rel = Path(MAIN[0]) / ".git" / ("a" * 105) / ("z" * 105) / "测试.txt"
        self.file = long_path(self.src / self.rel)
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"OK")
        (self.backup / "inventory.jsonl").write_bytes(b"data")

    def run_migration(self, action, part="all"):
        migrate(action, self.dest, part, self.backup, self.src)

    def test_roundtrip(self):
        self.assertGreater(len(str(self.file)), 260)
        self.run_migration("copy", "project")
        self.run_migration("copy", "backup")
        self.run_migration("verify")
        copied = long_path(self.dest / self.rel)
        copied.unlink()
        with self.assertRaises(ValueError):
            self.run_migration("verify")
        self.run_migration("copy")
        self.run_migration("verify")
        copied.write_bytes(b"NO")
        for op in ["verify", "copy"]:
            with self.assertRaises(ValueError):
                self.run_migration(op)
        self.assertEqual(copied.read_bytes(), b"NO")
        self.assertEqual(self.file.read_bytes(), b"OK")

    def test_overlap_and_space(self):
        with self.assertRaises(ValueError):
            migrate("copy", self.src / MAIN[0] / "nested", "all", self.backup, self.src)
        with patch("shutil.disk_usage") as space:
            space.return_value.free = 0
            with self.assertRaises(OSError):
                self.run_migration("copy")
        self.assertFalse((self.dest / MAIN[0]).exists())

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_launcher(self):
        launcher = Path(__file__).resolve().parents[2] / "Migrate.cmd"
        subprocess.run(
            [launcher, "copy", self.dest, "--part", "backup", "--backup", self.backup], check=True
        )
        subprocess.run([launcher, "verify", self.dest, "--part", "backup"], check=True)
        (self.dest / ARCHIVE / "unexpected").touch()
        with self.assertRaises(ValueError):
            self.run_migration("verify", "backup")

    def test_geo(self):
        for name in ("gdal/header.dxf", "proj/proj.db"):
            p = self.src / "Library/share" / name
            p.parent.mkdir(parents=True)
            p.touch()
        with patch.dict("os.environ", GDAL_DATA="missing", PROJ_LIB="missing"):
            env = geo_env(self.src / "python.exe")
            self.assertTrue((Path(env["GDAL_DATA"]) / "header.dxf").is_file())
            self.assertTrue((Path(env["PROJ_LIB"]) / "proj.db").is_file())


if __name__ == "__main__":
    unittest.main()
