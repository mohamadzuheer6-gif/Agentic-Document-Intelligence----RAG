Param()

$ErrorActionPreference = "Stop"

$BackendRoot = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent $BackendRoot

Write-Host "Starting local infrastructure..."
docker compose -f (Join-Path $RepoRoot "docker-compose.yml") up -d

Write-Host "Running API server..."
Set-Location $BackendRoot
python -m uvicorn app.main:app --reload
