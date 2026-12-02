"""Assemble a relocatable Windows CPython runtime using the current project's venv."""

import json
import os
from importlib import metadata
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
import sys
import sysconfig

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def runtime_distributions():
    roots = ["torch", "fastapi", "uvicorn[standard]", "pydantic", "numpy", "scipy",
             "einops", "transformers", "tokenizers", "safetensors", "huggingface_hub", "websockets"]
    requested = [Requirement(name) for name in roots]
    inspected = set()
    packages = {}
    while requested:
        item = requested.pop()
        name = canonicalize_name(item.name)
        dist = metadata.distribution(name)
        packages[name] = dist
        for extra in {"", *item.extras}:
            if (name, extra) in inspected:
                continue
            inspected.add((name, extra))
            for dependency in dist.requires or ():
                dep = Requirement(dependency)
                if dep.marker is None or dep.marker.evaluate({"extra": extra}):
                    requested.append(dep)
    return packages


def copy_runtime(destination: Path):
    if os.name != "nt" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise RuntimeError("请使用项目的 Windows x64 Python 3.12 虚拟环境。")
    base = Path(sys.base_prefix)
    site = Path(sysconfig.get_path("purelib")).resolve()
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("请从项目 .venv 运行，避免打入系统包。")
    packages = runtime_distributions()
    destination.mkdir(parents=True, exist_ok=False)
    for pattern in ("python.exe", "python3.dll", "python312.dll", "vcruntime*.dll", "LICENSE*.txt"):
        for file in base.glob(pattern):
            copy2(file, destination / file.name)
    copytree(base / "DLLs", destination / "DLLs")
    copytree(base / "Lib", destination / "Lib",
             ignore=ignore_patterns("site-packages", "__pycache__", "*.pyc", "ensurepip", "idlelib", "tkinter", "turtledemo", "test"))
    site_out = destination / "Lib" / "site-packages"
    manifest = {}
    for name, dist in sorted(packages.items()):
        if dist.files is None:
            raise RuntimeError(f"{name} 缺少已安装文件清单。")
        manifest[name] = dist.version
        for record in dist.files:
            rel = Path(record)
            # Wheel console-script entry points contain the build machine's interpreter path.
            # The application starts uvicorn through its Python API.
            if (rel.is_absolute() or ".." in rel.parts or "__pycache__" in rel.parts
                    or rel.suffix in {".pyc", ".pth"} or rel.name == "direct_url.json"):
                continue
            actual = Path(dist.locate_file(record)).resolve()
            if not actual.is_relative_to(site):
                raise RuntimeError(f"{name} 引用了虚拟环境以外的文件：{record}")
            if not actual.is_file():
                raise FileNotFoundError(actual)
            out = site_out / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            copy2(actual, out)
    (destination / "python312._pth").write_text(".\nLib\nDLLs\nLib/site-packages\n", encoding="ascii")
    (destination / "runtime-manifest.json").write_text(json.dumps({
        "python": sys.version.split()[0], "platform": sysconfig.get_platform(),
        "packages": manifest, "licenses": "LICENSE.txt and Lib/site-packages/*dist-info/",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    copy_runtime(Path(sys.argv[1]).resolve())
