# One command to reproduce the reported results (Windows PowerShell):
#   1. creates a virtual environment in .venv and installs requirements.txt
#   2. downloads the PhysioNet 2019 data (files already present are skipped)
#   3. builds the splits' processed files and checks them
#   4. runs every trained model in checkpoints/ on A_val, A_test and B_test, scores the
#      predictions and compares them with the reported tables (src/reproduce.py)
#
# Usage, from the repo root:   .\reproduce.ps1              all 25 runs
#                              .\reproduce.ps1 --quick      seed 42 of each model (7 runs)
# If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\reproduce.ps1
# Requires Python 3.10 or newer as "python". Set $env:SKIP_DOWNLOAD = "1" if data\raw is
# already complete. For GPU speed, install the CUDA build of PyTorch into .venv first
# (see pytorch.org); otherwise the CPU build is installed and the run is slower.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($text) { Write-Host "`n==> $text" }
function Run($exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: $exe $($arguments -join ' ')" }
}

& python -c "import sys; sys.exit(sys.version_info < (3, 10))"
if ($LASTEXITCODE -ne 0) { throw "Python 3.10 or newer is required." }

Step "Setting up the environment in .venv"
if (-not (Test-Path ".venv")) { Run "python" @("-m", "venv", ".venv") }
$py = ".venv\Scripts\python.exe"
Run $py @("-m", "pip", "install", "--quiet", "--upgrade", "pip")
Run $py @("-m", "pip", "install", "--quiet", "-r", "requirements.txt")

if ($env:SKIP_DOWNLOAD -ne "1") {
    Step "Downloading the PhysioNet 2019 training data (about 20 minutes the first time)"
    Run $py @("scripts\download_data.py", "--workers", "32")
}

if (-not (Test-Path "data\processed\preprocess_stats.json") -or
    -not (Test-Path "data\processed\triplets_B_test.parquet")) {
    Step "Preprocessing"
    Run $py @("-m", "src.data.preprocess")
}
Step "Checking the processed data"
Run $py @("-m", "src.data.verify_preprocess")

Step "Reproducing the results from the trained checkpoints"
& $py -m src.reproduce @args
exit $LASTEXITCODE
