"""Copy runtime resources and notices into a fresh Windows distribution."""

import json
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
import sys
from tempfile import TemporaryDirectory


def frontend_notices(root: Path, destination: Path):
    lock = json.loads((root / "frontend/package-lock.json").read_text(encoding="utf-8"))
    with destination.open("w", encoding="utf-8") as out:
        out.write("GlassBox AI · 前端发行依赖与上游许可声明\n")
        for key, package in sorted(lock["packages"].items()):
            folder = root / "frontend" / key
            if not key or package.get("dev") or not folder.is_dir():
                continue
            info = json.loads((folder / "package.json").read_text(encoding="utf-8"))
            title = f"{info['name']} {info.get('version', '')} · {info.get('license', '')}"
            out.write("\n" + "=" * 74 + "\n" + title + "\n")
            if info.get("homepage"):
                out.write(info["homepage"] + "\n")
            for file in sorted(folder.iterdir()):
                if file.is_file() and file.name.lower().startswith(("license", "licence", "copying", "notice")):
                    out.write("\n" + file.name + "\n" + file.read_text(encoding="utf-8", errors="replace") + "\n")


def stage(root: Path, destination: Path):
    src = root / "desktop"
    for relative in ["backend/app", "frontend/dist", "reference/minimind"]:
        copytree(root / relative, destination / relative, ignore=ignore_patterns("__pycache__", "*.pyc"))
    for notice in ("LICENSE", "NOTICE"):
        copy2(root / notice, destination / notice)
    copytree(src / "vendor/WebView2", destination / "webview2")
    (destination / "desktop").mkdir()
    copy2(src / "server.py", destination / "desktop/server.py")
    copy2(src / "GlassBoxAI.exe.config", destination / "GlassBoxAI.exe.config")
    copy2(src / "使用说明.txt", destination / "使用说明.txt")
    frontend_notices(root, destination / "THIRD_PARTY_FRONTEND.txt")


def refresh_frontend(root: Path, app: Path):
    """Stage a complete web bundle, then replace only this application's dist."""
    web = app / "frontend/dist"
    if (not (app / "GlassBoxAI.exe").is_file() or not (app / "runtime/runtime-manifest.json").is_file()
            or not (web / "index.html").is_file() or web.resolve() != app / "frontend/dist"):
        raise RuntimeError("目标不是完整应用目录，或界面路径指向了目录以外。")
    with TemporaryDirectory(prefix=".glassbox-web-", dir=web.parent) as temp:
        scratch = Path(temp).resolve()
        if scratch.parent != web.parent:
            raise RuntimeError("暂存目录超出指定应用。")
        replacement, backup = scratch / "new", scratch / "previous"
        copytree(root / "frontend/dist", replacement)
        notices = scratch / "notices.txt"
        frontend_notices(root, notices)
        web.rename(backup)
        try:
            replacement.rename(web)
        except OSError:
            backup.rename(web)
            raise
        notices.replace(app / "THIRD_PARTY_FRONTEND.txt")


if __name__ == "__main__":
    project = Path(__file__).resolve().parent.parent
    target = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["--refresh-frontend"]:
        refresh_frontend(project, target)
    else:
        stage(project, target)
