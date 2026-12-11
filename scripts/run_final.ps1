# Final runs, one job at a time: everything in the final results and ablation tables.
# Transformer runs use the frozen config in configs/transformer.json.
# Skips any run whose B_test metrics already exist, so it can be stopped with Ctrl+C and restarted.
# Entries with own_name = $true set their own output name; the others get --model-name <name>.
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path "results\logs" | Out-Null
$runs = @(
    @{ name = "logreg";                    cmd = "src.baselines.train_baselines --models logreg logreg_iculos xgb_iculos"; own_name = $true },
    @{ name = "xgb_seed42";                cmd = "src.baselines.train_baselines --models xgb --seed 42 --name-suffix _seed42"; own_name = $true },
    @{ name = "xgb_seed43";                cmd = "src.baselines.train_baselines --models xgb --seed 43 --name-suffix _seed43"; own_name = $true },
    @{ name = "xgb_seed44";                cmd = "src.baselines.train_baselines --models xgb --seed 44 --name-suffix _seed44"; own_name = $true },
    @{ name = "xgb_seed45";                cmd = "src.baselines.train_baselines --models xgb --seed 45 --name-suffix _seed45"; own_name = $true },
    @{ name = "xgb_seed46";                cmd = "src.baselines.train_baselines --models xgb --seed 46 --name-suffix _seed46"; own_name = $true },
    @{ name = "transformer_seed42";        cmd = "src.models.train_transformer --seed 42" },
    @{ name = "transformer_seed43";        cmd = "src.models.train_transformer --seed 43" },
    @{ name = "transformer_seed44";        cmd = "src.models.train_transformer --seed 44" },
    @{ name = "transformer_seed45";        cmd = "src.models.train_transformer --seed 45" },
    @{ name = "transformer_seed46";        cmd = "src.models.train_transformer --seed 46" },
    @{ name = "lstm_seed42";               cmd = "src.baselines.train_lstm --seed 42" },
    @{ name = "lstm_seed43";               cmd = "src.baselines.train_lstm --seed 43" },
    @{ name = "lstm_seed44";               cmd = "src.baselines.train_lstm --seed 44" },
    @{ name = "lstm_seed45";               cmd = "src.baselines.train_lstm --seed 45" },
    @{ name = "lstm_seed46";               cmd = "src.baselines.train_lstm --seed 46" },
    @{ name = "transformer_L1_seed42";     cmd = "src.models.train_transformer --seed 42 --num-layers 1" },
    @{ name = "transformer_notime_seed42"; cmd = "src.models.train_transformer --seed 42 --no-time-embedding" },
    @{ name = "transformer_grid_seed42";   cmd = "src.models.train_transformer --seed 42 --input grid" },
    @{ name = "transformer_L1_seed43";     cmd = "src.models.train_transformer --seed 43 --num-layers 1" },
    @{ name = "transformer_notime_seed43"; cmd = "src.models.train_transformer --seed 43 --no-time-embedding" },
    @{ name = "transformer_grid_seed43";   cmd = "src.models.train_transformer --seed 43 --input grid" },
    @{ name = "transformer_L1_seed44";     cmd = "src.models.train_transformer --seed 44 --num-layers 1" },
    @{ name = "transformer_notime_seed44"; cmd = "src.models.train_transformer --seed 44 --no-time-embedding" },
    @{ name = "transformer_grid_seed44";   cmd = "src.models.train_transformer --seed 44 --input grid" }
)
foreach ($run in $runs) {
    $name = $run.name
    if (Test-Path "results\metrics\${name}_B_test.json") {
        Write-Host "$name already done, skipping"
        continue
    }
    $command = $run.cmd
    if (-not $run.own_name) {
        $command = "$command --model-name $name"
    }
    Write-Host "$(Get-Date -Format 'HH:mm') starting $name"
    cmd /c "$py -u -m $command > results\logs\$name.txt 2>&1"
    Write-Host "$(Get-Date -Format 'HH:mm') finished $name (exit code $LASTEXITCODE)"
}
Write-Host "Final queue finished."
