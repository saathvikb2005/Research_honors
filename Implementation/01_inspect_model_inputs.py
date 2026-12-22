
from pathlib import Path
import pandas as pd
import json

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

FOLDS = (
    ROOT / "results" / "cohort_phase" / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

CONFIG = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

print("\n========== MANIFEST ==========")

df = pd.read_csv(MANIFEST)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head().to_string())

print("\nData types:")
print(df.dtypes.to_string())

print("\nMissing values:")
print(df.isnull().sum().to_string())

print("\n========== FOLD ASSIGNMENTS ==========")

folds = pd.read_csv(FOLDS)

print("Shape:", folds.shape)
print("Columns:", folds.columns.tolist())
print("\nFirst 10 records:")
print(folds.head(10).to_string())

print("\nFold counts:")
print(folds.groupby(["fold", "role"]).size().to_string())

print("\n========== PREPROCESSING CONFIGURATION ==========")

with open(CONFIG, "r", encoding="utf-8") as f:
    config = json.load(f)

print(json.dumps(config, indent=2))

print("\n========== INSPECTION COMPLETE ==========")
