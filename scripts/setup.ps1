# One-time setup for Windows / VS Code. Run from the project root in PowerShell:  .\scripts\setup.ps1
$ErrorActionPreference = "Stop"
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r backend\requirements.txt
Write-Host "Installing PyTorch stack (large download)..."
.\.venv\Scripts\pip install -r backend\requirements-ml.txt
if (-not (Test-Path .env)) {
  $bytes = New-Object byte[] 48; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
  $secret = [Convert]::ToBase64String($bytes)
  (Get-Content .env.example) -replace 'SECRET_KEY=.*', "SECRET_KEY=$secret" | Set-Content .env
  Write-Host "Created .env with a fresh random SECRET_KEY. Now edit DATASET_ZIP and DATASET_METADATA in .env."
}
Push-Location frontend; npm install; Pop-Location
Write-Host "Setup complete."
