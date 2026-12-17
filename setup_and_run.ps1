$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPy = Join-Path $venvDir "Scripts\python.exe"

$needSetup = $true
if (Test-Path $venvPy) {
    try {
        & $venvPy -c "import fastapi, uvicorn, pandas, numpy, scipy, sklearn, xgboost, plotly" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $needSetup = $false
        }
    } catch {
        $needSetup = $true
    }
}

if ($needSetup) {
    Write-Host "Setting up a fresh local virtual environment for this PC..." -ForegroundColor Cyan
    if (Test-Path $venvDir) {
        Remove-Item -Recurse -Force $venvDir
    }
    $staleCache = Join-Path $PSScriptRoot "artifacts\model_cache.joblib"
    if (Test-Path $staleCache) {
        Remove-Item -Force $staleCache
    }

    if (Get-Command python -ErrorAction SilentlyContinue) {
        python -m venv .venv
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        py -m venv .venv
    } else {
        throw "Python was not found in PATH. Install Python 3.11-3.14 and retry."
    }

    & $venvPy -m pip install --upgrade pip
    & $venvPy -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Exact pinned versions failed (e.g. Python 3.14); installing latest compatible wheels..." -ForegroundColor Yellow
        & $venvPy -m pip install fastapi uvicorn pandas numpy scipy scikit-learn xgboost plotly python-dotenv pydantic joblib httpx jinja2 python-multipart pytest
        if ($LASTEXITCODE -ne 0) {
            throw "Dependency installation failed."
        }
    }
}

Write-Host "Starting AI-Powered Retail Store Intelligence Platform..." -ForegroundColor Green
& $venvPy -m app.main
