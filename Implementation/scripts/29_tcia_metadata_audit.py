
from pathlib import Path
import pandas as pd

METADATA = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-1 website"
    r"\metadata\metadata.csv"
)

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("SCRIPT 29: TCIA METADATA AUDIT")
print("=" * 65)

df = pd.read_csv(METADATA, low_memory=False)

print("\nBASIC INFORMATION")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Duplicate rows:", df.duplicated().sum())

print("\nCOLUMN NAMES")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

# Missing values
missing = pd.DataFrame({
    "column": df.columns,
    "missing_count": df.isna().sum().values,
    "missing_percent": (
        df.isna().mean().values * 100
    ).round(2)
})

print("\nMISSING VALUE SUMMARY")
print(missing.to_string(index=False))

# Unique values and examples
summary = []

for col in df.columns:
    values = df[col].dropna()

    summary.append({
        "column": col,
        "unique_values": values.nunique(),
        "examples": " | ".join(
            values.astype(str).unique()[:5]
        )
    })

summary_df = pd.DataFrame(summary)

print("\nCOLUMN VALUE SUMMARY")
print(summary_df.to_string(index=False))

# Search clinically relevant fields
keywords = [
    "diagnosis", "disease", "cancer", "tumor",
    "tumour", "malignan", "pathology",
    "histology", "clinical", "patient",
    "study", "series", "normal", "control"
]

print("\nCLINICALLY RELEVANT COLUMNS")

for col in df.columns:
    if any(k in col.lower() for k in keywords):
        print(f"\n{col}")
        print(df[col].value_counts(dropna=False).head(15))

# Save reports
missing.to_csv(
    OUT / "tcia_metadata_missing_values.csv",
    index=False
)

summary_df.to_csv(
    OUT / "tcia_metadata_column_summary.csv",
    index=False
)

df.to_csv(
    OUT / "tcia_metadata_inspected_copy.csv",
    index=False
)

print("\nReports saved to:")
print(OUT)

print("\nSCRIPT 29 COMPLETED")
