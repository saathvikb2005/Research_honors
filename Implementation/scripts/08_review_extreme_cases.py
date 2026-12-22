
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(r"D:\RESEARCH HONORS")
DATA_DIR = (
    ROOT / "DATASETS" / "DATASET-2 drive"
    / "Task07_Pancreas" / "Task07_Pancreas"
)

IMAGE_DIR = DATA_DIR / "imagesTr"
LABEL_DIR = DATA_DIR / "labelsTr"

OUT_DIR = (
    ROOT / "Implementation" / "results"
    / "dataset_audit" / "extreme_case_review"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CASES = [
    "pancreas_415.nii.gz",
    "pancreas_370.nii.gz",
    "pancreas_318.nii.gz",
]

# Validate folders before attempting to load scans.
for folder in [IMAGE_DIR, LABEL_DIR]:
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Expected folder not found: {folder}\n"
            "Check the extracted Task07_Pancreas directory."
        )

def load_volume(path):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    nii = nib.load(str(path))
    return (
        np.asarray(nii.dataobj),
        nib.affines.voxel_sizes(nii.affine),
        nii.affine,
    )

def choose_slices(mask, max_slices=8):
    counts = np.count_nonzero(mask == 2, axis=(0, 1))
    occupied = np.flatnonzero(counts > 0)

    if len(occupied) == 0:
        return [], counts

    positions = np.linspace(
        0, len(occupied) - 1,
        min(max_slices, len(occupied))
    ).round().astype(int)

    return np.unique(occupied[positions]).tolist(), counts

for case in CASES:
    image_path = IMAGE_DIR / case
    label_path = LABEL_DIR / case

    image, image_spacing, image_affine = load_volume(image_path)
    label, label_spacing, label_affine = load_volume(label_path)

    if image.shape != label.shape:
        raise ValueError(
            f"{case}: image shape {image.shape} "
            f"does not match label shape {label.shape}"
        )

    if not np.allclose(image_affine, label_affine, atol=1e-4):
        raise ValueError(f"{case}: image and label affine differ")

    slices, counts = choose_slices(label)

    pancreas_voxels = int(np.count_nonzero(label == 1))
    class2_voxels = int(np.count_nonzero(label == 2))

    print(f"\nCASE: {case}")
    print("Image shape:", image.shape)
    print("Image spacing (mm):", np.round(image_spacing, 4))
    print("Label spacing (mm):", np.round(label_spacing, 4))
    print("Pancreas voxels:", pancreas_voxels)
    print("Class-2 voxels:", class2_voxels)
    print("Selected slices:", slices)

    if not slices:
        print("WARNING: no class-2 voxels found.")
        continue

    fig, axes = plt.subplots(
        2, len(slices),
        figsize=(3 * len(slices), 7),
        squeeze=False
    )

    for col, z in enumerate(slices):
        ct = image[:, :, z]
        mask = label[:, :, z]

        axes[0, col].imshow(
            ct.T, cmap="gray", origin="lower",
            vmin=-150, vmax=250
        )
        axes[0, col].set_title(
            f"Slice {z}\nClass 2: {int(np.count_nonzero(mask == 2))}"
        )

        axes[1, col].imshow(
            ct.T, cmap="gray", origin="lower",
            vmin=-150, vmax=250
        )

        pancreas = (mask == 1).T
        mass = (mask == 2).T

        if pancreas.any():
            axes[1, col].contour(
                pancreas.astype(float), levels=[0.5],
                colors=["cyan"], linewidths=0.8
            )

        if mass.any():
            axes[1, col].contour(
                mass.astype(float), levels=[0.5],
                colors=["red"], linewidths=0.8
            )

        axes[1, col].set_title("Cyan: pancreas | Red: class 2")

        for row in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    fig.suptitle(f"{case} — class-2 mask review")
    fig.tight_layout()

    output_path = OUT_DIR / f"{case.replace('.nii.gz', '')}_review.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", output_path)

print("\nReview images saved to:", OUT_DIR)
