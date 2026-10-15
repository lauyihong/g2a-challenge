# Runs tower_submit.py with a working Python 3.10+, passing every argument through.
# Example: powershell -NoProfile -ExecutionPolicy Bypass -File tools\tower_submit\tower.ps1 runs
# Set $env:TOWER_PYTHON to force a specific interpreter.
$ErrorActionPreference = 'Stop'

function Test-Python([string]$exe) {
    if (-not $exe -or -not (Test-Path $exe)) { return $false }
    # The WindowsApps python.exe is the Microsoft Store placeholder, not an interpreter.
    if ($exe -like '*\WindowsApps\*') { return $false }
    & $exe -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>$null
    return ($LASTEXITCODE -eq 0)
}

$candidates = @()
if ($env:TOWER_PYTHON) { $candidates += $env:TOWER_PYTHON }
$candidates += @(Get-Command python, python3 -All -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
$candidates += @(Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe",
    "$env:LOCALAPPDATA\Packages\Claude_*\LocalCache\Roaming\uv\python\cpython-3.1*-windows-x86_64-none\python.exe",
    "$env:APPDATA\uv\python\cpython-3.1*-windows-x86_64-none\python.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | ForEach-Object { $_.FullName })

$python = $candidates | Where-Object { Test-Python $_ } | Select-Object -First 1
if (-not $python) {
    Write-Host 'No Python 3.10+ found. Install Python, or set $env:TOWER_PYTHON to python.exe.'
    exit 1
}
if ($args.Count -gt 0 -and $args[0] -eq 'selftest') {
    & $python -B -m unittest discover -s $PSScriptRoot -p test_tower_submit.py
} else {
    & $python -B (Join-Path $PSScriptRoot 'tower_submit.py') @args
}
exit $LASTEXITCODE
