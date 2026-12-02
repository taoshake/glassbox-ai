"""Run the packaged API and production UI on one private loopback socket."""

import asyncio
import os
from pathlib import Path
import socket
import sys
from threading import Thread


def main() -> None:
    directory = Path(__file__).resolve().parent.parent
    web = directory / "frontend" / "dist"
    if not (web / "index.html").is_file():
        raise FileNotFoundError("缺少前端构建文件 frontend/dist/index.html，请重新完整解压应用。")
    sys.path.insert(0, str(directory / "backend"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import uvicorn
    from app.main import app
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=web, html=True), name="desktop-ui")
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))

    def watch_launcher():
        # The pipe also closes when the desktop application crashes.
        sys.stdin.buffer.readline()
        server.should_exit = True

    async def serve(listener: socket.socket):
        Thread(target=watch_launcher, name="desktop-lifetime", daemon=True).start()
        task = asyncio.create_task(server.serve(sockets=[listener]))
        while not task.done() and not server.started:
            await asyncio.sleep(0.05)
        if server.started:
            print(f"GLASSBOX_READY {listener.getsockname()[1]}", flush=True)
        await task

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        asyncio.run(serve(listener))


if __name__ == "__main__":
    main()
