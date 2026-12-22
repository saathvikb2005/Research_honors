
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")
CT_DIR = BASE / "Volumes"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\ct_intensity_audit\spatial_review"
)
OUT.mkdir(parents=True, exist_ok=True)

REPORT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\ct_intensity_audit\pdac91_intensity_distribution_audit.csv"
)

df = pd.read_csv(REPORT)

# Select affected TCIA cases and the affected MSD comparison case.
selected = df[
    (df["pct_below_minus_1500"] > 5)
].sort_values(
    "pct_below_minus_1500",
    ascending=False
)

# Review at most four representative cases initially.
selected = selected.head(4)

for _, row in selected.iterrows():

    case_id = row["case_id"]
    path = CT_DIR / f"{case_id}.nii.gz"

    print(f"Reviewing: {case_id}")

    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)

    # Display middle axial slice.
    z = data.shape[2] // 2
    slice_data = data[:, :, z]

    # Low-value map.
    low_mask = slice_data < -1500

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(
        slice_data.T,
        cmap="gray",
        origin="lower",
        vmin=-200,
        vmax=300
    )
    axes[0].set_title(f"{case_id}: CT slice {z}")

    axes[1].imshow(
        low_mask.T,
        cmap="gray",
        origin="lower"
    )
    axes[1].set_title("Voxels below -1500")

    axes[2].imshow(
        slice_data.T,
        cmap="gray",
        origin="lower",
        vmin=-200,
        vmax=300
    )
    axes[2].imshow(
        low_mask.T,
        cmap="autumn",
        alpha=0.65,
        origin="lower"
    )
    axes[2].set_title("Low-value overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output = OUT / f"{case_id}_padding_review.png"
    plt.savefig(output, dpi=150)
    plt.close(fig)

    print("Saved:", output)

print("\nSpatial review images generated.")

