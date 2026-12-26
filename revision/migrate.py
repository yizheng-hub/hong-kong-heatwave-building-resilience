"""Copy or verify the complete local project with only Python 3.11+."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from workspace_paths import CODE, BACKUP, long_path

MAIN = (CODE.name, "hong-kong-heatwave-manuscript")
ARCHIVE = "HK-Heatwave-Backup"


def allocation_unit(root):
    if os.name != "nt":
        return os.statvfs(root).f_frsize
    sectors, size, free, total = (ctypes.c_uint32() for _ in range(4))
    if not ctypes.windll.kernel32.GetDiskFreeSpaceW(
        root.anchor, ctypes.byref(sectors), ctypes.byref(size), ctypes.byref(free), ctypes.byref(total)
    ):
        raise ctypes.WinError()
    return sectors.value * size.value


def tree(root):
    """Stable traversal, including hidden files and empty directories."""

    def visit(folder):
        with os.scandir(folder) as entries:
            items = sorted(entries, key=lambda f: f.name)
        for item in items:
            info = item.stat(follow_symlinks=False)
            if (
                item.is_symlink()
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise ValueError(f"Link or reparse point: {item.path}")
            path = Path(item.path)
            if item.is_dir():
                yield path, None
                yield from visit(path)
            elif item.is_file():
                yield path, info.st_size
            else:
                raise ValueError(path)

    if (
        root.is_symlink()
        or getattr(root.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Linked folder: {root}")
    if not root.is_dir():
        raise FileNotFoundError(root)
    yield from visit(root)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def transfer(src, dst, size, staging):
    if size is None:
        dst.mkdir(exist_ok=True)
        return None
    before = src.stat()
    if dst.exists():
        expected = digest(src)
        if dst.stat().st_size != size or digest(dst) != expected:
            raise ValueError(f"Existing file differs, no overwrite: {dst}")
    else:
        h = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=staging, delete=False) as out:
            part = Path(out.name)
            try:
                with src.open("rb") as f:
                    while block := f.read(2**20):
                        h.update(block)
                        out.write(block)
            except BaseException:
                out.close()
                part.unlink()
                raise
        try:
            expected = h.hexdigest()
            if part.stat().st_size != size or digest(part) != expected:
                raise ValueError(f"Copy mismatch: {dst}")
            shutil.copystat(src, part)
            part.rename(dst)
        finally:
            part.unlink(missing_ok=True)
    after = src.stat()
    if before.st_size != size or after.st_size != size or before.st_mtime_ns != after.st_mtime_ns:
        raise ValueError(f"Source changed during transfer: {src}")
    return expected


def manifest(root, name):
    return root / ("SHA256-" + name + ".jsonl")


def copy_group(sources, dest, name):
    final = manifest(dest, name)
    total = count = 0
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        report = Path(tmp) / "index"
        with report.open("w", encoding="utf8", newline="\n") as out:
            for label, src in sources.items():
                target = dest / label
                target.mkdir(exist_ok=True)
                for file, size in tree(src):
                    rel = file.relative_to(src)
                    checksum = transfer(file, target / rel, size, tmp)
                    out.write(json.dumps([label + "/" + rel.as_posix(), size, checksum]) + "\n")
                    count += 1
                    total += size or 0
                    if count % 5000 == 0:
                        print(name, count, round(total / 2**30, 2), "GiB", flush=True)
            out.write(json.dumps([count, total]) + "\n")
        if final.exists():
            if digest(final) != digest(report):
                raise ValueError(f"Existing manifest differs: {final}")
        else:
            report.rename(final)
    print("Copied and checked", name, count, "entries", total, "bytes", flush=True)


def verify(root, name, labels):
    count = total = 0
    with manifest(root, name).open(encoding="utf8") as stream:
        for label in labels:
            folder = root / label
            for file, size in tree(folder):
                rel = label + "/" + file.relative_to(folder).as_posix()
                row = json.loads(stream.readline())
                if row[:2] != [rel, size] or row[2] != (None if size is None else digest(file)):
                    raise ValueError(f"Mismatch at {rel}, expected {row[0]}")
                total += size or 0
                count += 1
                if count % 5000 == 0:
                    print(name, count, flush=True)
        if json.loads(stream.readline()) != [count, total] or stream.read():
            raise ValueError("Missing entries or invalid manifest")
    print("Verified", name, count, "entries", total, "bytes", flush=True)


def migrate(action, root, part, backup=BACKUP, source=CODE.parent):
    groups = {"project": MAIN, "backup": (ARCHIVE,)}
    if part != "all":
        groups = {part: groups[part]}
    root = long_path(root.resolve())
    if action == "verify":
        for name, labels in groups.items():
            verify(root, name, labels)
        return
    sources = {
        label: long_path((backup if label == ARCHIVE else source / label).resolve())
        for labels in groups.values()
        for label in labels
    }
    marker = {MAIN[0]: "local_workspace/03_Revision_Run", MAIN[1]: "revised", ARCHIVE: "R1_203_Overflow"}
    for label, src in sources.items():
        if not (src / marker[label]).is_dir():
            raise FileNotFoundError(src / marker[label])
        if root.is_relative_to(src) or src.is_relative_to(root):
            raise ValueError(f"Destination overlaps source: {src}")
    if ARCHIVE in sources and not (sources[ARCHIVE] / "inventory.jsonl").is_file():
        raise FileNotFoundError(sources[ARCHIVE] / "inventory.jsonl")
    root.mkdir(parents=True, exist_ok=True)
    unit = allocation_unit(root)
    required = 0
    metadata = 0
    for label, src in sources.items():
        target = root / label
        existing = target.exists()
        if existing:
            for file, _ in tree(target):
                if not (src / file.relative_to(target)).exists():
                    raise ValueError(f"Extra destination entry: {file}")
        print("Scanning", src, flush=True)
        for file, size in tree(src):
            rel = file.relative_to(src)
            metadata += len(json.dumps(label + "/" + rel.as_posix())) + 96
            if not existing or not (target / rel).exists():
                required += unit if size is None else ((size + unit - 1) // unit) * unit
    free = shutil.disk_usage(root).free
    required += metadata
    print(
        f"Allocation unit {unit} B. Estimated {required/2**30:.2f} GiB, free {free/2**30:.2f} GiB",
        flush=True,
    )
    if required > free:
        raise OSError("Insufficient free space")
    if action == "plan":
        return
    for name, labels in groups.items():
        copy_group({label: sources[label] for label in labels}, root, name)


def main():
    if os.name != "nt":
        raise SystemExit("Use Windows Python 3.11 or newer.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["copy", "verify", "plan"], nargs="?")
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--part", choices=["project", "backup", "all"], default="all")
    parser.add_argument("--backup", type=Path, default=BACKUP)
    args = parser.parse_args()
    interactive = not args.action
    if interactive:
        menu = {
            "1": ("copy", "all"),
            "2": ("copy", "project"),
            "3": ("copy", "backup"),
            "4": ("verify", "all"),
            "5": ("verify", "project"),
            "6": ("verify", "backup"),
        }
        print("1 复制全部   2 仅复制代码和手稿   3 仅复制备份")
        print("4 核验全部   5 仅核验代码和手稿   6 仅核验备份")
        choice = input("请选择 1–6 > ").strip()
        if choice not in menu:
            parser.error("Invalid selection")
        args.action, args.part = menu[choice]
    if not args.root:
        text = input("目标根目录（核验时填已有副本的根目录）> ").strip().strip('"')
        if not text:
            parser.error("Destination required")
        args.root = Path(text)
    if interactive and args.action == "copy" and args.part != "project":
        default = args.backup if args.backup.exists() else Path("D:/") / ARCHIVE
        text = input(f"备份源目录，回车使用 {default} > ").strip().strip('"')
        args.backup = Path(text) if text else default
    if interactive and args.action == "copy":
        print("请先关闭项目中的文档和正在写入的程序。目标目录", args.root.resolve())
    migrate(args.action, args.root, args.part, args.backup)


if __name__ == "__main__":
    main()
