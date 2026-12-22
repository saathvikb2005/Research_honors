
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

METADATA = BASE / "Metadata.xlsx"
VOLUMES = BASE / "Volumes"
PANCREAS = BASE / "Pancreas_Masks"
TUMOR = BASE / "Tumor_Masks"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\metadata_audit"
)
OUT.mkdir(parents=True, exist_ok=True)


def normalize(value):
    return str(value).strip().lower().replace("-", "_")


def get_ids(folder, suffix=""):
    result = {}

    for p in folder.glob("*.nii.gz"):
        name = p.name[:-7]

        if suffix and name.lower().endswith(suffix.lower()):
            name = name[:-len(suffix)]

        result[normalize(name)] = p.name

    return result


# 1. Load metadata
df = pd.read_excel(METADATA)

print("\nMETADATA COLUMNS:")
print(df.columns.tolist())

# Rename columns by their positions
if df.shape[1] != 9:
    raise ValueError(
        f"Expected 9 metadata columns, got {df.shape[1]}"
    )

df.columns = [
    "serial_number",
    "case_id",
    "source",
    "tumor_diameter_cm",
    "t_stage",
    "tumor_location",
    "mpd_dilation",
    "cbd_dilation",
    "pancreatic_atrophy"
]

df["case_id"] = df["case_id"].apply(normalize)
df["source"] = df["source"].astype(str).str.strip().str.upper()

# 2. File inventories
volume_ids = get_ids(VOLUMES)
pancreas_ids = get_ids(PANCREAS, "_pancreas")
tumor_ids = get_ids(TUMOR, "_tumor")

metadata_ids = set(df["case_id"])

# 3. Matching
print("\n========== CASE MATCHING ==========")

for name, inventory in [
    ("CT volumes", volume_ids),
    ("Pancreas masks", pancreas_ids),
    ("Tumor masks", tumor_ids)
]:
    available = set(inventory)

    missing = metadata_ids - available
    extra = available - metadata_ids

    print(f"\n{name}")
    print("Matched:", len(metadata_ids & available))
    print("Missing:", len(missing))
    print("Extra:", len(extra))

    if missing:
        print("Missing IDs:", sorted(missing))

    if extra:
        print("Extra IDs:", sorted(extra))

# 4. Duplicate IDs
duplicates = df[df["case_id"].duplicated(keep=False)]

print("\n========== DUPLICATES ==========")
print("Duplicate records:", len(duplicates))

if not duplicates.empty:
    print(duplicates.to_string(index=False))

# 5. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum().to_string())

# 6. Range validation
checks = {
    "positive_tumor_diameter":
        df["tumor_diameter_cm"] > 0,

    "valid_t_stage":
        df["t_stage"].isin([1, 2, 3, 4]),

    "valid_tumor_location":
        df["tumor_location"].isin([1, 2, 3, 4]),

    "valid_mpd":
        df["mpd_dilation"].isin([0, 1]),

    "valid_cbd":
        df["cbd_dilation"].isin([0, 1]),

    "valid_atrophy":
        df["pancreatic_atrophy"].isin([0, 1])
}

print("\n========== VALUE VALIDATION ==========")

for name, result in checks.items():
    print(
        name,
        ":",
        int(result.sum()),
        "/",
        len(df),
        "PASS"
    )

# 7. Source distribution
print("\n========== SOURCE DISTRIBUTION ==========")
print(df["source"].value_counts(dropna=False))

# 8. Tumor diameter statistics
print("\n========== TUMOR DIAMETER ==========")
print(
    df.groupby("source")["tumor_diameter_cm"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(3)
)

# 9. Categorical summaries
for column in [
    "t_stage",
    "tumor_location",
    "mpd_dilation",
    "cbd_dilation",
    "pancreatic_atrophy"
]:
    print(f"\n{column}")
    print(pd.crosstab(df["source"], df[column]))

# 10. Save reports
df.to_csv(
    OUT / "pdac91_metadata_cleaned.csv",
    index=False
)

summary = []

for name, result in checks.items():
    summary.append({
        "check": name,
        "passed": int(result.sum()),
        "total": len(df),
        "failed": int((~result).sum())
    })

pd.DataFrame(summary).to_csv(
    OUT / "pdac91_metadata_validation.csv",
    index=False
)

print("\nReports saved to:")
print(OUT)
print("\nMETADATA AUDIT COMPLETED")
