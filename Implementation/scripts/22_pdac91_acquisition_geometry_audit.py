
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

CT_DIR = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91\Volumes")

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\acquisition_geometry"
)
OUT.mkdir(parents=True, exist_ok=True)

records = []

files = sorted(CT_DIR.glob("*.nii.gz"))

for i, path in enumerate(files, 1):

    case_id = path.name[:-7]
    source = "MSD" if case_id.startswith("pancreas_") else "TCIA"

    print(f"[{i}/{len(files)}] {case_id}")

    img = nib.load(str(path))

    shape = img.shape[:3]
    spacing = img.header.get_zooms()[:3]
    orientation = nib.aff2axcodes(img.affine)

    # Physical dimensions along voxel axes, in mm.
    physical_extent = [
        shape[j] * spacing[j] for j in range(3)
    ]

    records.append({
        "case_id": case_id,
        "source": source,
        "shape_x": shape[0],
        "shape_y": shape[1],
        "shape_z": shape[2],
        "spacing_x_mm": spacing[0],
        "spacing_y_mm": spacing[1],
        "spacing_z_mm": spacing[2],
        "orientation": "".join(orientation),
        "extent_x_mm": physical_extent[0],
        "extent_y_mm": physical_extent[1],
        "extent_z_mm": physical_extent[2],
        "voxel_count": int(np.prod(shape)),
    })

df = pd.DataFrame(records)

output = OUT / "pdac91_acquisition_geometry.csv"
df.to_csv(output, index=False)

print("\n========== ORIENTATION COUNTS ==========")
print(pd.crosstab(df["source"], df["orientation"]))

print("\n========== SHAPE SUMMARY ==========")
for col in ["shape_x", "shape_y", "shape_z"]:
    print(f"\n{col}")
    print(df.groupby("source")[col].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(2))

print("\n========== SPACING SUMMARY (mm) ==========")
for col in ["spacing_x_mm", "spacing_y_mm", "spacing_z_mm"]:
    print(f"\n{col}")
    print(df.groupby("source")[col].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(3))

print("\n========== PHYSICAL EXTENT SUMMARY (mm) ==========")
for col in ["extent_x_mm", "extent_y_mm", "extent_z_mm"]:
    print(f"\n{col}")
    print(df.groupby("source")[col].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(2))

print("\nCases processed:", len(df))
print("Saved:", output)
