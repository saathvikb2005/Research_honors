
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

CASES = [
    "pancreas_001.nii.gz",
    "pancreas_318.nii.gz",
    "pancreas_415.nii.gz",
]

for case in CASES:
    label_path = ROOT / "labelsTr" / case
    label_nii = nib.load(str(label_path))
    label = np.asanyarray(label_nii.dataobj)

    spacing = label_nii.header.get_zooms()[:3]
    voxel_volume_ml = float(np.prod(spacing)) / 1000

    print("\n" + "=" * 55)
    print("CASE:", case)
    print("Dimensions:", label.shape)
    print("Spacing (mm):", spacing)
    print("Voxel volume (mL):", round(voxel_volume_ml, 6))

    for class_id, name in [(1, "Pancreas"), (2, "Class 2")]:
        mask = label == class_id
        slice_indices = np.flatnonzero(
            mask.any(axis=(0, 1))
        )

        voxel_count = int(mask.sum())
        volume_ml = voxel_count * voxel_volume_ml

        if len(slice_indices):
            slice_range = (
                int(slice_indices.min()),
                int(slice_indices.max()),
            )
        else:
            slice_range = None

        print(f"\n{name} (label {class_id})")
        print("  Voxels:", voxel_count)
        print("  Approx. volume (mL):", round(volume_ml, 3))
        print("  Slices containing label:", len(slice_indices))
        print("  First and last slice:", slice_range)

    pancreas_count = int(np.sum(label == 1))
    class2_count = int(np.sum(label == 2))

    if pancreas_count:
        print(
            "\nClass-2 / pancreas voxel ratio:",
            round(class2_count / pancreas_count, 4),
        )
