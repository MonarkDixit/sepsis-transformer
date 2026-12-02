# Runs the transformer tuning configs one after another (A_val only).
# Skips any config whose A_val metrics already exist, so it can be stopped and restarted.
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path "results\logs" | Out-Null
$runs = @(
    @{ name = "tune_cos";  args = "--lr-schedule cosine --max-epochs 10" },
    @{ name = "tune_both"; args = "--dropout 0.3 --weight-decay 0.05 --learning-rate 2.5e-4 --lr-schedule cosine --max-epochs 10" },
    @{ name = "tune_drop"; args = "--dropout 0.3 --lr-schedule cosine --max-epochs 10" },
    @{ name = "tune_wd";   args = "--weight-decay 0.05 --lr-schedule cosine --max-epochs 10" },
    @{ name = "tune_lr";   args = "--learning-rate 2.5e-4 --lr-schedule cosine --max-epochs 10" }
)
foreach ($run in $runs) {
    $name = $run.name
    if (Test-Path "results\metrics\${name}_A_val.json") {
        Write-Host "$name already done, skipping"
        continue
    }
    Write-Host "$(Get-Date -Format 'HH:mm') starting $name"
    cmd /c "$py -u -m src.models.train_transformer --model-name $name --eval-splits A_val $($run.args) > results\logs\$name.txt 2>&1"
    Write-Host "$(Get-Date -Format 'HH:mm') finished $name (exit code $LASTEXITCODE)"
}
Write-Host "Tuning queue finished."