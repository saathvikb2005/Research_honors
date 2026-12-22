from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

BASE = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    BASE / "results" / "cohort_phase" /
    "script53_corrected" / "preprocessing_manifest.csv"
)

OUT = (
    BASE / "results" / "preprocessing" /
    "script59_extreme_value_visual_review"
)
OUT.mkdir(parents=True, exist_ok=True)

SELECTED_CASES = [
    "C3L_04848",
    "C3N_01382",
    "C3L_00395",
    "pancreas_053",
    "pancreas_136"
]


def load_mask(path, expected_shape):
    if pd.isna(path) or not str(path).strip():
        return None

    p = Path(str(path))
    if not p.exists():
        return None

    mask_img = nib.load(str(p))
    mask = np.asanyarray(mask_img.dataobj) > 0

    if mask.shape != expected_shape:
        raise ValueError(
            f"Mask shape {mask.shape} does not match CT {expected_shape}"
        )

    return mask


def make_case_review(row):
    patient_id = str(row["patient_id"])

    print(f"\nReviewing {patient_id}")

    ct_img = nib.load(str(row["ct_path"]))
    ct = ct_img.get_fdata(dtype=np.float32)

    pancreas = load_mask(
        row["pancreas_mask_path"], ct.shape
    )
    tumour = load_mask(
        row["tumor_mask_path"], ct.shape
    )

    # Values strictly below -1024.
    extreme = ct < -1024

    # Also inspect the most frequent exact sentinel values.
    sentinel_3024 = ct == -3024
    sentinel_2048 = ct == -2048

    per_slice = extreme.sum(axis=(0, 1))

    max_slice = (
        int(np.argmax(per_slice))
        if np.any(per_slice)
        else ct.shape[2] // 2
    )

    middle_slice = ct.shape[2] // 2

    slices = [
        ("Maximum extreme-value slice", max_slice),
        ("Middle volume slice", middle_slice)
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 9),
        constrained_layout=True
    )

    for row_index, (slice_label, z) in enumerate(slices):
        image = ct[:, :, z]
        extreme_slice = extreme[:, :, z]
        sentinel_a = sentinel_3024[:, :, z]
        sentinel_b = sentinel_2048[:, :, z]

        # CT display with a soft-tissue-oriented display range.
        axes[row_index, 0].imshow(
            image.T,
            cmap="gray",
            origin="lower",
            vmin=-200,
            vmax=300
        )
        axes[row_index, 0].set_title(
            f"{slice_label}\nSlice {z}"
        )

        # Highlight all values below -1024.
        axes[row_index, 1].imshow(
            image.T,
            cmap="gray",
            origin="lower",
            vmin=-200,
            vmax=300
        )

        if np.any(extreme_slice):
            overlay = np.ma.masked_where(
                ~extreme_slice.T,
                extreme_slice.T
            )
            axes[row_index, 1].imshow(
                overlay,
                cmap="autumn",
                alpha=0.75,
                origin="lower",
                vmin=0,
                vmax=1
            )

        axes[row_index, 1].set_title(
            f"Values below -1024\n"
            f"Voxels: {int(extreme_slice.sum()):,}"
        )

        # Display exact sentinel values separately.
        axes[row_index, 2].imshow(
            image.T,
            cmap="gray",
            origin="lower",
            vmin=-200,
            vmax=300
        )

        if np.any(sentinel_a):
            axes[row_index, 2].contour(
                sentinel_a.T.astype(float),
                levels=[0.5],
                colors=["red"],
                linewidths=0.8,
                origin="lower"
            )

        if np.any(sentinel_b):
            axes[row_index, 2].contour(
                sentinel_b.T.astype(float),
                levels=[0.5],
                colors=["cyan"],
                linewidths=0.8,
                origin="lower"
            )

        axes[row_index, 2].set_title(
            "Exact values\n"
            "Red: -3024 | Cyan: -2048"
        )

        # Add anatomical mask contours to every panel.
        for ax in axes[row_index]:
            if pancreas is not None:
                p_slice = pancreas[:, :, z]
                if np.any(p_slice):
                    ax.contour(
                        p_slice.T.astype(float),
                        levels=[0.5],
                        colors=["lime"],
                        linewidths=0.7,
                        origin="lower"
                    )

            if tumour is not None:
                t_slice = tumour[:, :, z]
                if np.any(t_slice):
                    ax.contour(
                        t_slice.T.astype(float),
                        levels=[0.5],
                        colors=["magenta"],
                        linewidths=0.7,
                        origin="lower"
                    )

            ax.set_axis_off()

    fig.suptitle(
        f"{patient_id} | {row['cohort']}\n"
        "Red: -3024 | Cyan: -2048 | "
        "Green: pancreas | Magenta: tumour",
        fontsize=13
    )

    output_file = OUT / f"{patient_id}_extreme_review.png"
    fig.savefig(output_file, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Save detailed per-slice statistics.
    slice_df = pd.DataFrame({
        "slice_index": np.arange(ct.shape[2]),
        "extreme_voxels": per_slice,
        "fraction_extreme": per_slice / (ct.shape[0] * ct.shape[1]),
        "minus3024_voxels": sentinel_3024.sum(axis=(0, 1)),
        "minus2048_voxels": sentinel_2048.sum(axis=(0, 1))
    })

    slice_df.to_csv(
        OUT / f"{patient_id}_slice_statistics.csv",
        index=False
    )

    print("Maximum extreme-value slice:", max_slice)
    print("Middle slice:", middle_slice)
    print("Extreme voxels:", int(extreme.sum()))
    print("Exact -3024 voxels:", int(sentinel_3024.sum()))
    print("Exact -2048 voxels:", int(sentinel_2048.sum()))
    print("Saved:", output_file)

    del ct, extreme, sentinel_3024, sentinel_2048


def main():
    print("=" * 75)
    print("SCRIPT 59 - EXTREME VALUE VISUAL REVIEW")
    print("=" * 75)

    manifest = pd.read_csv(MANIFEST)
    manifest["patient_id"] = manifest["patient_id"].astype(str)

    selected = manifest[
        manifest["patient_id"].isin(SELECTED_CASES)
    ]

    found = set(selected["patient_id"])
    missing = set(SELECTED_CASES) - found

    if missing:
        raise ValueError(f"Cases missing from manifest: {sorted(missing)}")

    for _, row in selected.iterrows():
        make_case_review(row)

    print("\n" + "=" * 75)
    print("SCRIPT 59 COMPLETE")
    print("=" * 75)
    print("Cases reviewed:", len(selected))
    print("Output directory:", OUT)
    print("\nNo source images or masks were modified.")
    print("These plots use native array orientation; they are not")
    print("anatomically standardized or resampled.")


if __name__ == "__main__":
    main()
