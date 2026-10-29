"""Load PhysioNet 2019 patient files with a validated Parquet cache."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
HOSPITALS = {"training_setA": "A", "training_setB": "B"}


def load_set(set_name):
    """Load one training set, rebuilding its cache when patient counts differ."""
    raw_dir = RAW / set_name
    files = sorted(raw_dir.glob("*.psv"))
    cache_path = PROCESSED / f"{set_name}.parquet"

    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if cached["patient_id"].nunique() == len(files):
            return cached

    patients = []
    hospital = HOSPITALS[set_name]
    for path in files:
        patient = pd.read_csv(path, sep="|")
        patient["patient_id"] = path.stem
        patient["hospital"] = hospital
        patient["hour"] = range(len(patient))
        patients.append(patient)

    data = pd.concat(patients, ignore_index=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    data.to_parquet(cache_path, index=False)
    return data
