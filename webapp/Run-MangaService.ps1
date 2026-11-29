$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$data = Join-Path $repo 'webapp-data'
New-Item -ItemType Directory -Force $data | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
# 原生程序的输出按控制台编码解码后才写进日志；不设成 UTF-8 的话中文会被当 GBK 再转一遍成乱码
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Set-Location -LiteralPath $repo
# --parent-pid：停止计划任务只会结束本 pwsh，服务看到它没了就自己正常关闭
# --log-file：服务自己写日志；这里的重定向只接 Python 起来之前的报错（比如 venv 坏了）
& "$repo/venv-pipeline/Scripts/python.exe" -u -m webapp.app --parent-pid $PID --log-file "$data/service.log" *>> "$data/service-console.log"
exit $LASTEXITCODE
