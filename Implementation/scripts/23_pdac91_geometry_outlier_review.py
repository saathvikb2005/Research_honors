
from pathlib import Path
import pandas as pd

CSV = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\acquisition_geometry\pdac91_acquisition_geometry.csv"
)

df = pd.read_csv(CSV)

columns = [
    "case_id",
    "source",
    "orientation",
    "shape_z",
    "spacing_z_mm",
    "extent_z_mm",
]

print("\n========== NON-RAS ORIENTATION CASES ==========")

print(
    df[df["orientation"] != "RAS"][columns]
    .sort_values(["source", "orientation"])
    .to_string(index=False)
)

print("\n========== SMALLEST SLICE COUNTS ==========")

print(
    df.nsmallest(10, "shape_z")[columns]
    .to_string(index=False)
)

print("\n========== LARGEST SLICE COUNTS ==========")

print(
    df.nlargest(10, "shape_z")[columns]
    .to_string(index=False)
)

print("\n========== THICKEST SLICE SPACING ==========")

print(
    df.nlargest(10, "spacing_z_mm")[columns]
    .to_string(index=False)
)

print("\n========== THINNEST SLICE SPACING ==========")

print(
    df.nsmallest(10, "spacing_z_mm")[columns]
    .to_string(index=False)
)

print("\n========== GEOMETRY REVIEW COMPLETE ==========")
