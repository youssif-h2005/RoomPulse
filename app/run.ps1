# RoomPulse - start the app on this laptop.
#
#   Right-click this file -> "Run with PowerShell"
#   or in PowerShell:   powershell -ExecutionPolicy Bypass -File .\run.ps1
#
# It serves the docs/ folder (the static site) on http://127.0.0.1:8000 and opens the browser.
# Nothing is installed and nothing is downloaded: Python's own web server is enough.
#
#   .\run.ps1 -Lan     also serve on your local network, so a phone on the same WiFi
#                      can open it (the script prints the address to type)

param([switch]$Lan)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (Get-Command py -ErrorAction SilentlyContinue) {
    $exe = "py"; $pre = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $exe = "python"; $pre = @()
} else {
    Write-Host ""
    Write-Host "Python 3 was not found on PATH." -ForegroundColor Yellow
    Write-Host "Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run this again."
    exit 1
}

$port = 8000
$bind = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }

Write-Host ""
Write-Host "RoomPulse is starting." -ForegroundColor Green
Write-Host "  this laptop : http://127.0.0.1:$port"
if ($Lan) {
    $ip = (Get-NetIPAddress -AddressFamily IPv4 |
           Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
           Select-Object -First 1).IPAddress
    if ($ip) { Write-Host "  phone       : http://${ip}:$port" -ForegroundColor Green }
}
Write-Host "  stop it     : Ctrl+C in this window"
Write-Host ""

Start-Process "http://127.0.0.1:$port/"
& $exe @pre -m http.server $port --bind $bind --directory (Join-Path $PSScriptRoot "..\docs")
