
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")
CT_DIR = BASE / "Volumes"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\ct_intensity_audit\spatial_review"
)
OUT.mkdir(parents=True, exist_ok=True)

records = []

files = sorted(CT_DIR.glob("*.nii.gz"))

for i, path in enumerate(files, 1):

    case_id = path.name[:-7]
    source = "MSD" if case_id.startswith("pancreas_") else "TCIA"

    print(f"[{i}/{len(files)}] {case_id}")

    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)

    finite = np.isfinite(data)

    # Threshold-based approximate body region.
    body = finite & (data > -500)

    # Very low intensity region.
    low = finite & (data < -1500)

    # Count low voxels overlapping the approximate body region.
    overlap = low & body

    # Determine whether low-value voxels touch volume boundaries.
    boundary = np.zeros(data.shape, dtype=bool)
    boundary[0, :, :] = True
    boundary[-1, :, :] = True
    boundary[:, 0, :] = True
    boundary[:, -1, :] = True
    boundary[:, :, 0] = True
    boundary[:, :, -1] = True

    low_boundary = low & boundary

    # 3D connected components of the low-value region.
    labels, component_count = ndimage.label(low)

    component_sizes = np.bincount(labels.ravel())[1:]
    largest_component = (
        int(component_sizes.max())
        if len(component_sizes) else 0
    )

    row = {
        "case_id": case_id,
        "source": source,
        "shape": str(data.shape),

        "total_voxels": int(data.size),
        "low_voxels_below_minus1500": int(low.sum()),
        "body_voxels_above_minus500": int(body.sum()),

        "low_pct_total": float(100 * low.mean()),

        "low_body_overlap_voxels": int(overlap.sum()),
        "low_body_overlap_pct": (
            float(100 * overlap.sum() / low.sum())
            if low.sum() else 0.0
        ),

        "low_boundary_voxels": int(low_boundary.sum()),
        "low_boundary_pct": (
            float(100 * low_boundary.sum() / low.sum())
            if low.sum() else 0.0
        ),

        "low_connected_components": int(component_count),
        "largest_low_component_voxels": largest_component,
    }

    records.append(row)

    del data, finite, body, low, overlap, boundary, labels

df = pd.DataFrame(records)

output = OUT / "pdac91_padding_quantification.csv"
df.to_csv(output, index=False)

print("\n========== SOURCE SUMMARY ==========")

for column in [
    "low_pct_total",
    "low_body_overlap_pct",
    "low_boundary_pct",
    "low_connected_components",
]:
    print(f"\n{column}")
    print(
        df.groupby("source")[column]
        .agg(["count", "mean", "median", "min", "max"])
        .round(4)
    )

print("\n========== CASES WITH BODY OVERLAP ==========")

print(
    df[df["low_body_overlap_voxels"] > 0][
        ["case_id", "source", "low_body_overlap_voxels",
         "low_body_overlap_pct"]
    ].to_string(index=False)
)

print("\nCases processed:", len(df))
print("Saved:", output)
