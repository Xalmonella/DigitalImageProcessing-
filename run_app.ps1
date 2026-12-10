# Launcher lokal aplikasi Streamlit Deteksi Alga/Gulma Waduk Indonesia
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$PythonExe = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Host "Virtual environment 'venv' belum ditemukan. Membuat venv baru..." -ForegroundColor Yellow
    python -m venv venv
    & $PythonExe -m pip install -r requirements.txt
}

Write-Host "Menjalankan aplikasi Streamlit di http://localhost:8501 ..." -ForegroundColor Green
& $PythonExe -m streamlit run app.py
