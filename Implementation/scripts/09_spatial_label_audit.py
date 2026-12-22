
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

ROOT = Path(r"D:\RESEARCH HONORS")
DATA = ROOT / "DATASETS" / "DATASET-2 drive" / "Task07_Pancreas" / "Task07_Pancreas"
OUT = ROOT / "Implementation" / "results" / "dataset_audit"
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    "pancreas_318.nii.gz",
    "pancreas_370.nii.gz",
    "pancreas_415.nii.gz",
]

def bbox(mask):
    coords = np.where(mask)
    if len(coords[0]) == 0:
        return None
    return [
        (int(c.min()), int(c.max()))
        for c in coords
    ]

rows = []

for case in CASES:
    image_path = DATA / "imagesTr" / case
    label_path = DATA / "labelsTr" / case

    img = nib.load(str(image_path))
    lab = nib.load(str(label_path))

    image = np.asarray(img.dataobj)
    labels = np.asarray(lab.dataobj)
    spacing = nib.affines.voxel_sizes(lab.affine)

    if image.shape != labels.shape:
        raise ValueError(f"{case}: shape mismatch")
    if not np.allclose(img.affine, lab.affine, atol=1e-4):
        raise ValueError(f"{case}: affine mismatch")

    pancreas = labels == 1
    mass = labels == 2

    if not pancreas.any() or not mass.any():
        print(f"Skipping {case}: missing pancreas or class-2 mask")
        continue

    pb = bbox(pancreas)
    mb = bbox(mass)

    # Distance in physical millimetres from each class-2 voxel
    # to the nearest pancreas-label voxel.
    distance_map = distance_transform_edt(
        ~pancreas, sampling=spacing
    )
    mass_distances = distance_map[mass]

    row = {
        "case": case,
        "shape": str(labels.shape),
        "spacing_mm": str(np.round(spacing, 4).tolist()),
        "pancreas_voxels": int(pancreas.sum()),
        "class2_voxels": int(mass.sum()),
        "pancreas_bbox_voxel": str(pb),
        "class2_bbox_voxel": str(mb),
        "pancreas_bbox_extent_mm": str([
            round((hi - lo + 1) * spacing[i], 2)
            for i, (lo, hi) in enumerate(pb)
        ]),
        "class2_bbox_extent_mm": str([
            round((hi - lo + 1) * spacing[i], 2)
            for i, (lo, hi) in enumerate(mb)
        ]),
        "class2_min_distance_to_pancreas_mm": round(
            float(mass_distances.min()), 2
        ),
        "class2_median_distance_to_pancreas_mm": round(
            float(np.median(mass_distances)), 2
        ),
        "class2_p95_distance_to_pancreas_mm": round(
            float(np.percentile(mass_distances, 95)), 2
        ),
        "class2_max_distance_to_pancreas_mm": round(
            float(mass_distances.max()), 2
        ),
    }
    rows.append(row)

    print(f"\n{case}")
    for key, value in row.items():
        if key != "case":
            print(f"  {key}: {value}")

report = OUT / "extreme_case_spatial_audit.csv"
pd.DataFrame(rows).to_csv(report, index=False)
print(f"\nSaved report: {report}")
