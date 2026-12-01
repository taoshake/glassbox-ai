@echo off
chcp 65001 >nul
setlocal EnableExtensions DisableDelayedExpansion
title GlassBox AI

pushd "%~dp0" || (
    echo 无法进入 GlassBox AI 项目目录。
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo 缺少 .venv\Scripts\python.exe，请先配置项目的 Python 虚拟环境。
    goto :failed
)
if not exist "frontend\node_modules\" (
    echo 缺少前端依赖，请先运行 npm --prefix frontend ci。
    goto :failed
)
where.exe npm.cmd >nul 2>nul || (
    echo 未找到 npm，请安装项目所需的 Node.js 并将 npm 加入 PATH。
    goto :failed
)

echo 正在启动 FastAPI 后端和 Vite 前端。服务日志将显示在各自的窗口中。
start "GlassBox AI - FastAPI" "%ComSpec%" /d /k .venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
if errorlevel 1 goto :failed
start "GlassBox AI - Vite" "%ComSpec%" /d /k npm.cmd --prefix frontend run dev -- --strictPort
if errorlevel 1 goto :failed

echo 正在等待服务就绪…
rem Checking health through Vite also verifies the API proxy before opening the browser.
powershell.exe -NoProfile -Command ^
    "$deadline = (Get-Date).AddSeconds(90);" ^
    "while ((Get-Date) -lt $deadline) {" ^
    "    try {" ^
    "        $health = Invoke-RestMethod -Uri 'http://127.0.0.1:5173/api/health' -TimeoutSec 2 -ErrorAction Stop;" ^
    "        if ($health.status -eq 'ok' -and $health.torch_version) { exit 0 }" ^
    "    } catch {}" ^
    "    Start-Sleep -Seconds 1" ^
    "}; exit 1"
if errorlevel 1 (
    echo 服务未能就绪，请查看两个服务窗口中的日志，并检查端口 8000 和 5173。
    goto :failed
)

start "" "http://127.0.0.1:5173"
if errorlevel 1 (
    echo 请在浏览器中打开 http://127.0.0.1:5173
    goto :failed
)
popd
exit /b 0

:failed
popd
pause
exit /b 1
