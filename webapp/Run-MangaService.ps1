$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$data = Join-Path $repo 'webapp-data'
New-Item -ItemType Directory -Force $data | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
# 原生程序的输出按控制台编码解码后才写进日志；不设成 UTF-8 的话中文会被当 GBK 再转一遍成乱码
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Set-Location -LiteralPath $repo
& "$repo/venv-pipeline/Scripts/python.exe" -u -m webapp.app *>> "$data/service.log"
exit $LASTEXITCODE
