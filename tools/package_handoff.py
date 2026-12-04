"""Build a relocatable, ZIP64 Windows handoff from the current working tree."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
import zlib


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = "GlassBoxAI-Handoff"
ROOT_FILES = {"AGENTS.md", "CHANGELOG.md", "LICENSE", "NOTICE", "README.md", ".gitignore", "start.bat"}
SOURCE_DIRS = {"backend", "frontend", "reference", "docs", "desktop", "tools"}
EXCLUDED = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", "dist", ".vite",
            "obj", ".cache", "checkpoints", "release", ".mypy_cache"}


def files_under(folder):
    for base, dirs, names in os.walk(folder):
        parent = Path(base)
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED and not d.startswith(".pytest_cache"))
        for name in sorted(names):
            if name.startswith(".env") or name.endswith((".pyc", ".pyo", ".log", ".tsbuildinfo", ".pem", ".key")):
                continue
            item = parent / name
            if item.is_symlink() or not item.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f"交付目录中出现了外部文件链接：{item}")
            yield item


def sources():
    # Worktree contents include unfinished/uncommitted additions. The copy
    # remains buildable when passed on without Git or its object database.
    for name in sorted(ROOT_FILES):
        yield ROOT / name
    for name in sorted(SOURCE_DIRS):
        yield from files_under(ROOT / name)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def add_file(archive, path, name):
    archive.write(path, name.as_posix())


def zip_writer(path, mode="w"):
    return zipfile.ZipFile(path, mode, compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                           allowZip64=True, strict_timestamps=False)


def prime(package, partial):
    runtime = package / "GlassBoxAI" / "runtime"
    if not (runtime / "runtime-manifest.json").is_file() or not (runtime / "python312.dll").is_file():
        raise ValueError("请先完成可移动 Python 运行时的组装。")
    # Unlike sources, wheel contents can legitimately include directories
    # named 'dist' or 'tools'. Follow the assembled runtime as shipped.
    items = application_files(runtime)
    with tempfile.NamedTemporaryFile(dir=partial.parent, delete=False, suffix=".part") as tmp:
        temp = Path(tmp.name)
    try:
        with zip_writer(temp) as archive:
            for item in items:
                add_file(archive, item, Path(package.name) / item.relative_to(package))
        os.replace(temp, partial)
    finally:
        temp.unlink(missing_ok=True)
    print(f"运行时已压缩：{partial.stat().st_size:,} bytes", flush=True)


def application_files(folder):
    for base, dirs, names in os.walk(folder):
        parent = Path(base)
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(names):
            if name.endswith((".pyc", ".pyo")):
                continue
            item = parent / name
            if item.is_symlink() or not item.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f"应用目录包含外部链接：{item}")
            yield item


def snapshot(package):
    source = package / "Source"
    manifest = package / "SOURCE_SHA256.txt"
    previous = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            checksum, name = line.split("  ", 1)
            previous[name] = checksum
    current = {}
    for file in sources():
        local = file.relative_to(ROOT)
        dest = source / local
        name = local.as_posix()
        expected = digest(file)
        if dest.exists():
            old = digest(dest)
            if old not in {expected, previous.get(name)}:
                raise ValueError(f"交接副本已有独立修改，请保留它并使用新的输出目录：{dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest)
        current[name] = expected
    # Remove only obsolete copies with the exact bytes we last staged.
    for name in previous.keys() - current.keys():
        item = (source / name).resolve()
        if not item.is_relative_to(source.resolve()):
            raise ValueError("源码清单包含越界路径")
        if item.is_file() and digest(item) == previous[name]:
            item.unlink()
    manifest.write_text("".join(f"{value}  {name}\n" for name, value in sorted(current.items())), encoding="utf-8")
    shutil.copy2(ROOT / "docs" / "HANDOFF_START.txt", package / "从这里开始.txt")
    return [source / name for name in sorted(current)] + [manifest, package / "从这里开始.txt"]


def check_runtime(partial, package):
    prefix = f"{package.name}/GlassBoxAI/runtime/"
    runtime = package / "GlassBoxAI" / "runtime"
    with zipfile.ZipFile(partial) as archive:
        entries = {info.filename: info for info in archive.infolist()}
        for item in application_files(runtime):
            name = prefix + item.relative_to(runtime).as_posix()
            info = entries.pop(name, None)
            if info is None or info.file_size != item.stat().st_size:
                raise ValueError("运行时文件清单已变化，请重新运行 --prime-runtime。")
            crc = 0
            with item.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    crc = zlib.crc32(block, crc)
            if crc != info.CRC:
                raise ValueError(f"预压缩的运行时已过期，请重新运行 --prime-runtime：{name}")
        if entries:
            raise ValueError("运行时有文件被移除，请重新运行 --prime-runtime。")


def validate(zip_path, expected):
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        if len(names) != len(expected) or set(names) != expected:
            raise OSError(f"归档清单不一致：{zip_path.name}")
        bad = archive.testzip()
        if bad is not None:
            raise OSError(f"归档校验失败：{bad}")


def finish(root, package, partial, verify):
    app = package / "GlassBoxAI"
    for required in ("GlassBoxAI.exe", "frontend/dist/index.html", "backend/app/main.py", "reference/minimind/tokenizer.json"):
        if not (app / required).is_file():
            raise FileNotFoundError(f"需要先构建桌面应用：{required}")
    snapshot_files = snapshot(package)
    print(f"已收集工作树源码，共 {len(snapshot_files) - 2} 个文件。", flush=True)
    if not partial.exists():
        prime(package, partial)
    if verify:
        check_runtime(partial, package)
    app_files = list(application_files(app))
    full = root / (package.name + "-Windows-x64.zip")
    light = root / (package.name + "-Source.zip")
    for dest, all_files in ((light, snapshot_files), (full, app_files + snapshot_files)):
        print(f"组装 {dest.name}…", flush=True)
        work = dest.with_suffix(".zip.part")
        if dest == full:
            shutil.copyfile(partial, work)
        try:
            with zip_writer(work, "a" if dest == full else "w") as archive:
                for item in all_files:
                    if dest == full and item.is_relative_to(app / "runtime"):
                        continue
                    add_file(archive, item, Path(package.name) / item.relative_to(package))
            if verify:
                validate(work, {package.name + "/" + f.relative_to(package).as_posix() for f in all_files})
            os.replace(work, dest)
        finally:
            work.unlink(missing_ok=True)
    checksums = root / (package.name + "-SHA256.txt")
    checksums.write_text("".join(f"{digest(item)}  {item.name}\n" for item in (full, light)), encoding="ascii")
    partial.unlink()
    for item in (full, light, checksums):
        print(f"{item}  {item.stat().st_size:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "release", help="发行目录，内含 GlassBoxAI-Handoff/GlassBoxAI")
    parser.add_argument("--prime-runtime", action="store_true", help="在联测期间预压缩已经拷贝完毕的运行时")
    parser.add_argument("--verify", action="store_true", help="额外读取全部归档内容并与运行时校验")
    args = parser.parse_args()
    root = args.output.resolve()
    package = root / BUNDLE
    partial = root / ("." + BUNDLE + "-runtime.zip")
    if args.prime_runtime:
        prime(package, partial)
    else:
        finish(root, package, partial, args.verify)


if __name__ == "__main__":
    main()
