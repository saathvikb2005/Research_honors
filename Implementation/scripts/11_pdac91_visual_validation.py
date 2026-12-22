
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

CT_DIR = BASE / "Volumes"
PANCREAS_DIR = BASE / "Pancreas_Masks"
TUMOR_DIR = BASE / "Tumor_Masks"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit\visual_validation"
)
OUT.mkdir(parents=True, exist_ok=True)


def normalize_id(filename):
    name = filename[:-7] if filename.endswith(".nii.gz") else filename

    for suffix in ("_pancreas", "_tumor"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]

    return name.replace("-", "_")


def get_files(folder):
    return {
        normalize_id(p.name): p
        for p in folder.glob("*.nii.gz")
    }


ct_files = get_files(CT_DIR)
pancreas_files = get_files(PANCREAS_DIR)
tumor_files = get_files(TUMOR_DIR)

common = sorted(
    set(ct_files) & set(pancreas_files) & set(tumor_files)
)

# Separate cases by source-style identifier.
cptac = [x for x in common if x.startswith(("C3L_", "C3N_"))]
msd = [x for x in common if x.startswith("pancreas_")]

# Select two cases from each source group.
selected = []

for group in (cptac, msd):
    if len(group) >= 2:
        selected.extend([group[0], group[len(group) // 2]])
    else:
        selected.extend(group)

# Find cases with relatively small and large tumor masks.
tumor_sizes = []

for case_id in common:
    mask = np.asanyarray(
        nib.load(str(tumor_files[case_id])).dataobj
    )
    tumor_sizes.append((case_id, int(np.count_nonzero(mask))))

tumor_sizes.sort(key=lambda x: x[1])

for case_id, _ in (tumor_sizes[0], tumor_sizes[-1]):
    if case_id not in selected:
        selected.append(case_id)

selected = selected[:6]

print("Selected cases:", selected)

for case_id in selected:

    ct_img = nib.load(str(ct_files[case_id]))
    pancreas_img = nib.load(str(pancreas_files[case_id]))
    tumor_img = nib.load(str(tumor_files[case_id]))

    ct = np.asarray(ct_img.dataobj)
    pancreas = np.asarray(pancreas_img.dataobj) > 0
    tumor = np.asarray(tumor_img.dataobj) > 0

    # Determine the array axis corresponding to superior/inferior.
    orientation = nib.aff2axcodes(ct_img.affine)
    slice_axes = [
        i for i, code in enumerate(orientation)
        if code in ("S", "I")
    ]

    if not slice_axes:
        print("Cannot identify axial axis:", case_id)
        continue

    slice_axis = slice_axes[0]

    # Find the slice containing the most tumor voxels.
    tumor_per_slice = tumor.sum(
        axis=tuple(i for i in range(3) if i != slice_axis)
    )

    z = int(np.argmax(tumor_per_slice))

    ct_slice = np.take(ct, z, axis=slice_axis).T
    pancreas_slice = np.take(pancreas, z, axis=slice_axis).T
    tumor_slice = np.take(tumor, z, axis=slice_axis).T

    # Portal-venous CT soft-tissue window.
    ct_slice = np.clip(ct_slice, -160, 240)

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(
        ct_slice,
        cmap="gray",
        origin="lower",
        vmin=-160,
        vmax=240
    )

    if pancreas_slice.any():
        ax.contour(
            pancreas_slice,
            levels=[0.5],
            colors=["lime"],
            linewidths=0.8
        )

    if tumor_slice.any():
        ax.contour(
            tumor_slice,
            levels=[0.5],
            colors=["red"],
            linewidths=1.2
        )

    ax.set_title(
        f"{case_id} | Axial slice {z}\n"
        f"Green: pancreas | Red: tumor"
    )

    ax.axis("off")

    output_file = OUT / f"{case_id}_overlay.png"

    plt.savefig(
        output_file,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_file)

print("\nVisual validation images generated.")
print("Output directory:", OUT)
