$ErrorActionPreference = "Stop"

Write-Host "University Living Intent Engine MVP" -ForegroundColor Cyan

if (-not (Test-Path ".\requirements.txt")) {
    throw "Run this script from the extracted University_Living_Intent_Engine project folder."
}

Write-Host "Installing Python dependencies..." -ForegroundColor Yellow
py -m pip install -r requirements.txt

Write-Host "Checking Python syntax..." -ForegroundColor Yellow
py -m compileall -q app.py intent_engine pages

Write-Host "Starting Streamlit..." -ForegroundColor Green
py -m streamlit run app.py
