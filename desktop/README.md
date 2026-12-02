# GlassBox AI 桌面壳

真实计算由应用目录内的 CPython 与 PyTorch 提供。在同一 FastAPI 进程里挂载生产前端，HTTP、二进制张量和 WebSocket 共用一个环回地址。原生 WinForms 窗口以系统的 WebView2 Runtime 显示界面。

## 重建 Windows 应用

在 Windows x64 上先准备仓库的 Python 3.12 虚拟环境、PyTorch/后端依赖和前端 npm 依赖，然后从仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\desktop\build.ps1 -OutputDirectory .\release\GlassBoxAI-rebuild
```

请使用一个新的输出目录。脚本先运行前端生产构建，再读取当前虚拟环境中各 wheel 的依赖元数据和文件清单。私有解释器来自该环境的基础 CPython 安装，`python312._pth` 只列包内路径，运行时版本与许可位置写入 `runtime/runtime-manifest.json`。编译桌面壳使用系统 .NET Framework 的 x64 C# 编译器。已完成生产构建时可加 `-UseExistingFrontendBuild`。发行流水线也可以用 `copy_runtime.py` 先生成 `runtime`，再向同一只含运行时的目录传 `-PreparedRuntime`。

## 美术和窗口入口

已有完整应用时，可直接用以下命令将改好的界面发布到此副本。它会构建前端、替换该副本的 `frontend/dist`、同步前端依赖声明，并使用包内解释器。建议先关闭要更新的应用，再重新打开看最终效果。

```powershell
powershell -ExecutionPolicy Bypass -File .\desktop\build.ps1 -RefreshFrontend -OutputDirectory "D:\作品\GlassBoxAI"
```

- `GlassBoxAI.ico` 是 Windows 文件和窗口图标，对应前端 `public/glassbox.svg`。改图标后重新构建 EXE。
- `GlassBoxAI.cs` 管理原生启动页、内嵌 WebView、打开浏览器的降级入口、每个安装目录的单实例与退出。
- `server.py` 从自身相对路径定位产品代码，先绑定随机端口，再通过私有输出管道报告就绪。`ChildJob.cs` 在应用退出时回收它自己的子进程。
- WebView2 SDK 使用微软 NuGet 包 Microsoft.Web.WebView2 1.0.2535.41（包 SHA-256 为 `C9C5518E4D7EFA9079AD87BAFB64F3C8E8EDCA0E95D34DF878034B880A7AF56B`）。`vendor/WebView2` 附 WinForms/Core 的 net462 程序集、win-x64 原生加载器，以及原包的 LICENSE、NOTICE、nuspec。

本机应用配置在 `%LOCALAPPDATA%\GlassBoxAI\Desktop\<安装路径标识>\`。运行时 `instance.json` 提供实际端口、桌面和后端 PID，正常退出后删除；`desktop.log` 记录最近一次启动诊断。只需打开和关闭正常应用即可复核完整的服务生命周期。
