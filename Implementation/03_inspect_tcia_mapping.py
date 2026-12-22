
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MAPPING = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

print("=" * 65)
print("TCIA SEG-TO-CT MAPPING INSPECTION")
print("=" * 65)

if not MAPPING.exists():
    raise FileNotFoundError(f"Mapping file not found: {MAPPING}")

df = pd.read_csv(MAPPING)

print("\nShape:", df.shape)

print("\nColumns:")
for col in df.columns:
    print("-", col)

print("\nFirst 5 records:")
print(df.head().to_string(index=False))

print("\nData types:")
print(df.dtypes.to_string())

print("\nMissing values:")
print(df.isnull().sum().to_string())

print("\nStatus counts, if available:")
for col in df.columns:
    if "status" in col.lower():
        print(df[col].value_counts(dropna=False).to_string())

print("\nUnique patients, if available:")
for col in df.columns:
    if "patient" in col.lower():
        print(df[col].nunique())

print("\nINSPECTION COMPLETE")
