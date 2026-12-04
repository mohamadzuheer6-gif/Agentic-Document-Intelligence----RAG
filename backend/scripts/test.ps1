Param()

$ErrorActionPreference = "Stop"

$BackendRoot = Split-Path -Parent $PSScriptRoot

Write-Host "Running test suite..."
Set-Location $BackendRoot
python -m pytest -q
