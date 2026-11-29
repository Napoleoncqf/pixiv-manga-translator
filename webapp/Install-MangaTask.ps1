# 注册 Windows 计划任务"Isotope Manga Translator"：当前用户登录时启动漫画翻译网页服务。
# 用当前交互用户运行，因为网关凭据（DPAPI）和 Gemini 的 gcloud ADC 都绑定这个用户。
# 设置照抄"Isotope Photo Studio"：不重复开实例、不限运行时长、失败自动重启、用电池也不停。
$ErrorActionPreference = 'Stop'
$name = 'Isotope Manga Translator'
$repo = Split-Path $PSScriptRoot -Parent
$pwsh = (Get-Command pwsh.exe).Source
# 经 conhost 启动 pwsh：系统默认终端是 Windows Terminal 时，直接启动的 pwsh 会被交给 Windows Terminal，
# -WindowStyle Hidden 不管用，弹出一个可见窗口，一关掉就是给服务发 CTRL_CLOSE（2026-11-29 因此启动几秒就死）。
# 做法同 isotope 的"Isotope Main Resident"任务，见 isotope 仓库 docs/development-workflow.md。
$conhost = Join-Path $env:SystemRoot 'System32\conhost.exe'
$action = New-ScheduledTaskAction -Execute $conhost `
    -Argument "`"$pwsh`" -NoProfile -NonInteractive -WindowStyle Hidden -File `"$PSScriptRoot\Run-MangaService.ps1`"" `
    -WorkingDirectory $repo
$user = "$env:USERDOMAIN\$env:USERNAME"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 10 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
Write-Output "已注册计划任务：$name（登录时启动；立即启动用 Start-ScheduledTask -TaskName '$name'）"
