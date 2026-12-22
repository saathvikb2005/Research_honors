
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

OUTPUT = (
    Path(r"D:\RESEARCH HONORS\Implementation")
    / "results"
    / "dataset_audit"
    / "task07_segmentation_overlay.png"
)

case_name = "pancreas_318.nii.gz"

image_path = ROOT / "imagesTr" / case_name
label_path = ROOT / "labelsTr" / case_name

if not image_path.exists():
    raise FileNotFoundError(f"CT image not found: {image_path}")

if not label_path.exists():
    raise FileNotFoundError(f"Label file not found: {label_path}")

image_nii = nib.load(str(image_path))
label_nii = nib.load(str(label_path))

image = image_nii.get_fdata(dtype=np.float32)
label = np.asarray(label_nii.dataobj)

if image.shape != label.shape:
    raise ValueError(
        f"Shape mismatch: image={image.shape}, label={label.shape}"
    )

if not np.allclose(image_nii.affine, label_nii.affine):
    raise ValueError("Image and label affine matrices do not match.")

# Find the axial slice containing the most class-2 voxels.
cancer_counts = np.sum(label == 2, axis=(0, 1))
candidate_slices = np.flatnonzero(cancer_counts > 0)

if len(candidate_slices) == 0:
    raise ValueError("No class-2 voxels found in this case.")

slice_idx = int(
    candidate_slices[
        np.argmax(cancer_counts[candidate_slices])
    ]
)

ct_slice = image[:, :, slice_idx].T
label_slice = label[:, :, slice_idx].T

# Display window for visualization only.
ct_display = np.clip(ct_slice, -150, 250)

# Class 1: cyan; class 2: red.
pancreas_mask = label_slice == 1
mass_mask = label_slice == 2

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# Panel 1: CT with segmentation overlay.
axes[0].imshow(ct_display, cmap="gray", origin="lower")

axes[0].contour(
    pancreas_mask.astype(np.uint8),
    levels=[0.5],
    colors=["cyan"],
    linewidths=0.8,
    origin="lower",
)

axes[0].contour(
    mass_mask.astype(np.uint8),
    levels=[0.5],
    colors=["red"],
    linewidths=0.8,
    origin="lower",
)

axes[0].set_title("CT with mask boundaries")
axes[0].axis("off")

# Panel 2: Discrete segmentation labels.
mask_cmap = ListedColormap(["black", "cyan", "red"])
axes[1].imshow(
    label_slice,
    cmap=mask_cmap,
    vmin=0,
    vmax=2,
    origin="lower",
    interpolation="nearest",
)

axes[1].set_title("Segmentation mask")
axes[1].axis("off")

fig.suptitle(
    f"{case_name} | Slice {slice_idx}\n"
    "Cyan: pancreas label (1) | Red: mass/cancer label (2)"
)

fig.tight_layout()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=160, bbox_inches="tight")
plt.close(fig)

print("Image shape:", image.shape)
print("Label shape:", label.shape)
print("Voxel spacing (mm):", image_nii.header.get_zooms()[:3])
print("Image-label affine match: True")
print("Selected slice:", slice_idx)
print("Pancreas voxels:", int(pancreas_mask.sum()))
print("Class-2 voxels:", int(mass_mask.sum()))
print("Saved overlay:", OUTPUT)
