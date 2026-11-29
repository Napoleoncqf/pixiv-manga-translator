$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$data = Join-Path $repo 'webapp-data'
New-Item -ItemType Directory -Force $data | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
# 原生程序的输出按控制台编码解码后才写进日志；不设成 UTF-8 的话中文会被当 GBK 再转一遍成乱码
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Set-Location -LiteralPath $repo
# --parent-pid：停止计划任务只结束最外层进程（任务经 conhost 启动时是 conhost，否则是本 pwsh），
# 下面的进程不管；服务盯着本 pwsh 和外层 conhost，任一没了就自己正常关闭
$watch = @('--parent-pid', $PID)
$launcher = (Get-Process -Id $PID).Parent
# 外层进程已经没了（比如任务刚启动就被停止）就不启动，免得服务只盯着本 pwsh、成了没人管的孤儿
if (-not $launcher) {
    Add-Content -LiteralPath "$data/service-console.log" -Value "$(Get-Date -Format s) 外层进程已退出，不启动服务" -Encoding utf8
    exit 1
}
if ($launcher.ProcessName -eq 'conhost') { $watch += @('--parent-pid', $launcher.Id) }
# --log-file：服务自己写日志；这里的重定向只接 Python 起来之前的报错（比如 venv 坏了）
& "$repo/venv-pipeline/Scripts/python.exe" -u -m webapp.app @watch --log-file "$data/service.log" *>> "$data/service-console.log"
exit $LASTEXITCODE
