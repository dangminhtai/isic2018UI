$ErrorActionPreference = 'Stop'
$appPython = Join-Path $env:LOCALAPPDATA 'ISIC_Deploy\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $appPython)) {
    throw 'Chưa có môi trường Python của ISIC_Deploy. Xem phần cài đặt trong README.md.'
}
Push-Location $PSScriptRoot
try {
    & $appPython app.py
} finally {
    Pop-Location
}
