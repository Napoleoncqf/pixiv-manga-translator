$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$data = Join-Path $repo 'webapp-data'
New-Item -ItemType Directory -Force $data | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $repo
& "$repo/venv-pipeline/Scripts/python.exe" -u -m webapp.app *>> "$data/service.log"
exit $LASTEXITCODE
