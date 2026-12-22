
from pathlib import Path
import ast
import numpy as np
import pandas as pd

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")
INPUT = ROOT / "results" / "dataset_audit" / "task07_mask_summary.csv"
OUTPUT = ROOT / "results" / "dataset_audit" / "task07_physical_volume_audit.csv"

df = pd.read_csv(INPUT)

required = [
    "case",
    "spacing_mm",
    "pancreas_voxels",
    "class2_voxels",
]

missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

def parse_spacing(value):
    """Parse a spacing tuple stored as text, such as '(0.64, 0.64, 2.5)'."""
    spacing = ast.literal_eval(str(value))
    spacing = np.asarray(spacing, dtype=float)

    if spacing.size != 3 or not np.all(np.isfinite(spacing)):
        raise ValueError(f"Invalid spacing: {value}")

    if np.any(spacing <= 0):
        raise ValueError(f"Non-positive spacing: {value}")

    return spacing

spacings = df["spacing_mm"].apply(parse_spacing)

# Voxel volume in mm³, converted to mL (1 mL = 1000 mm³).
df["voxel_volume_mm3"] = spacings.apply(np.prod)
df["voxel_volume_ml"] = df["voxel_volume_mm3"] / 1000.0

df["pancreas_volume_ml"] = (
    df["pancreas_voxels"] * df["voxel_volume_ml"]
)

df["class2_volume_ml"] = (
    df["class2_voxels"] * df["voxel_volume_ml"]
)

df["class2_to_pancreas_ratio"] = (
    df["class2_voxels"] / df["pancreas_voxels"]
)

df["class2_volume_to_pancreas_volume_ratio"] = (
    df["class2_volume_ml"] / df["pancreas_volume_ml"]
)

df = df.sort_values("class2_volume_ml", ascending=False)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nPHYSICAL VOLUME SUMMARY (mL)")
print(
    df[["pancreas_volume_ml", "class2_volume_ml"]]
    .describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90])
    .round(3)
    .to_string()
)

print("\n10 LARGEST CLASS-2 VOLUMES")
print(
    df[
        [
            "case",
            "pancreas_volume_ml",
            "class2_volume_ml",
            "class2_to_pancreas_ratio",
            "spacing_mm",
        ]
    ]
    .head(10)
    .round(3)
    .to_string(index=False)
)

print("\n10 SMALLEST CLASS-2 VOLUMES")
print(
    df.sort_values("class2_volume_ml")[
        [
            "case",
            "pancreas_volume_ml",
            "class2_volume_ml",
            "class2_to_pancreas_ratio",
            "spacing_mm",
        ]
    ]
    .head(10)
    .round(3)
    .to_string(index=False)
)

print(f"\nCases audited: {len(df)}")
print(f"Report saved to: {OUTPUT}")
