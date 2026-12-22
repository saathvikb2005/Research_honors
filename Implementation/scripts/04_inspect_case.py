
import json
from pathlib import Path

import nibabel as nib
import numpy as np

root = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

case = "pancreas_001.nii.gz"

image_path = root / "imagesTr" / case
label_path = root / "labelsTr" / case

with (root / "dataset.json").open(encoding="utf-8") as f:
    metadata = json.load(f)

print("DATASET METADATA")
print(json.dumps(metadata, indent=2))

image_nii = nib.load(str(image_path))
label_nii = nib.load(str(label_path))

image = np.asarray(image_nii.dataobj)
label = np.asarray(label_nii.dataobj)

print("\nCASE:", case)
print("Image shape:", image.shape)
print("Label shape:", label.shape)
print("Image voxel spacing:", image_nii.header.get_zooms()[:3])
print("Label voxel spacing:", label_nii.header.get_zooms()[:3])
print("Image orientation:", nib.aff2axcodes(image_nii.affine))
print("Label orientation:", nib.aff2axcodes(label_nii.affine))
print("Affine matrices equal:",
      np.allclose(image_nii.affine, label_nii.affine))

print("\nLABEL COUNTS — WHOLE VOLUME")
values, counts = np.unique(label, return_counts=True)

for value, count in zip(values, counts):
    print(f"Label {value}: {int(count):,} voxels")

print("\nLABEL BOUNDING BOXES")
for value in values:
    coords = np.where(label == value)

    if len(coords[0]) == 0:
        continue

    bounds = [
        (int(axis.min()), int(axis.max()))
        for axis in coords
    ]

    print(f"Label {value}: {bounds}")

print("\nPER-SLICE COUNTS AROUND SLICE 41")
for z in range(max(0, 41 - 2), min(label.shape[2], 41 + 3)):
    pancreas_count = int(np.sum(label[:, :, z] == 1))
    cancer_count = int(np.sum(label[:, :, z] == 2))

    print(
        f"Slice {z}: pancreas={pancreas_count:,}, "
        f"cancer={cancer_count:,}"
    )
