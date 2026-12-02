[CmdletBinding()]
param(
    [string]$OutputDirectory,
    [switch]$UseExistingFrontendBuild,
    [switch]$PreparedRuntime,
    [switch]$RefreshFrontend
)
$ErrorActionPreference = 'Stop'
$project = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
if (!$OutputDirectory) { $OutputDirectory = Join-Path $project 'release/GlassBoxAI' }
$target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
$python = Join-Path $project '.venv/Scripts/python.exe'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
$framework = Split-Path -Parent $compiler
if (!$RefreshFrontend -and !(Test-Path -LiteralPath $compiler)) { throw '请先安装 .NET Framework 4.8。' }
if ($RefreshFrontend) { $python = Join-Path $target 'runtime/python.exe' }
if (!(Test-Path -LiteralPath $python)) { throw '请先配置仓库 .venv 环境。' }
if ($RefreshFrontend) {
    if ($PreparedRuntime -or !(Test-Path -LiteralPath (Join-Path $target 'GlassBoxAI.exe'))) {
        throw '刷新前端时，请指定已有 GlassBoxAI.exe 的完整应用目录。'
    }
} elseif ($PreparedRuntime) {
    if (!(Test-Path -LiteralPath (Join-Path $target 'runtime/runtime-manifest.json'))) {
        throw '目标缺少完整的已收集运行时。'
    }
    $existing = @(Get-ChildItem -Force -LiteralPath $target | Where-Object Name -ne 'runtime')
    if ($existing.Count) { throw '预备目录中应只有 runtime 文件夹。请指定新的发行目录。' }
} elseif (Test-Path -LiteralPath $target) {
    throw "目标目录已经存在，请指定新的发行目录：$target"
}

if (!$UseExistingFrontendBuild) {
    & npm.cmd --prefix (Join-Path $project 'frontend') run build
    if ($LASTEXITCODE -ne 0) { throw '前端构建失败。' }
}
if (!(Test-Path -LiteralPath (Join-Path $project 'frontend/dist/index.html'))) { throw '缺少 frontend/dist/index.html。' }
if ($RefreshFrontend) {
    & $python -I -B -X utf8 (Join-Path $PSScriptRoot 'stage_app.py') $target --refresh-frontend
    if ($LASTEXITCODE -ne 0) { throw '替换前端资源失败。请关闭目标应用后重试。' }
    Write-Host "已更新 $target 中的界面。"
    return
}
if (!$PreparedRuntime) {
    & $python -B -X utf8 (Join-Path $PSScriptRoot 'copy_runtime.py') (Join-Path $target 'runtime')
    if ($LASTEXITCODE -ne 0) { throw '收集 Python 运行时失败。' }
}
& $python -B -X utf8 (Join-Path $PSScriptRoot 'stage_app.py') $target
if ($LASTEXITCODE -ne 0) { throw '打包资源失败。' }

$sdk = Join-Path $target 'webview2'
$arguments = @('/nologo', '/target:winexe', '/platform:x64', '/optimize+', '/codepage:65001',
    ('/out:' + (Join-Path $target 'GlassBoxAI.exe')),
    ('/win32icon:' + (Join-Path $PSScriptRoot 'GlassBoxAI.ico')),
    ('/win32manifest:' + (Join-Path $PSScriptRoot 'GlassBoxAI.manifest')),
    ('/reference:' + (Join-Path $framework 'System.Windows.Forms.dll')),
    ('/reference:' + (Join-Path $framework 'System.Drawing.dll')),
    ('/reference:' + (Join-Path $sdk 'Microsoft.Web.WebView2.Core.dll')),
    ('/reference:' + (Join-Path $sdk 'Microsoft.Web.WebView2.WinForms.dll')),
    (Join-Path $PSScriptRoot 'GlassBoxAI.cs'), (Join-Path $PSScriptRoot 'ChildJob.cs'))
& $compiler @arguments
if ($LASTEXITCODE -ne 0) { throw '桌面启动器编译失败。' }
Write-Host "已生成 $(Join-Path $target 'GlassBoxAI.exe')"
