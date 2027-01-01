# Launch ApexWall FastAPI V4 PINN ONNX Backend locally on http://127.0.0.1:8090
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "Creating Python venv & installing slim ONNX dependencies..." -ForegroundColor Cyan
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --prefer-binary -r requirements.txt
}

Write-Host "Starting ApexWall V4 PINN ONNX API at http://127.0.0.1:8090 (Swagger: /docs)..." -ForegroundColor Green
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8090
