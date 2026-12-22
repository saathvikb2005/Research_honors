
from pathlib import Path
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR
    / "results"
    / "cohort_phase"
    / "combined_cohort_manifest.csv"
)

SHORTLIST_PATH = (
    BASE_DIR
    / "results"
    / "cohort_phase"
    / "script51"
    / "script51_manual_review_shortlist.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "cohort_phase"
    / "script52"
)

OVERLAY_DIR = OUTPUT_DIR / "case_overlays"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CASES CONFIRMED FROM SCRIPT 51 SHORTLIST
# ============================================================

TARGET_IDS = [
    "C3L_01702",
    "C3L_02112",
    "C3L_02890",
    "C3L_03350",
    "C3N_00957",
    "C3N_01166",
    "C3N_01381",
    "C3N_01502",
    "C3N_02971",
    "pancreas_216",
    "pancreas_273",
    "pancreas_324",
    "pancreas_341",
]


# ============================================================
# SETTINGS
# ============================================================

AFFINE_ATOL = 1e-4
SAVE_DPI = 130
WINDOW_PERCENTILES = (1, 99)


# ============================================================
# HELPERS
# ============================================================

def load_nifti(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    image = nib.as_closest_canonical(nib.load(str(path)))
    data = image.get_fdata(dtype=np.float32)

    return image, data


def validate_geometry(ct_img, pancreas_img, tumor_img):
    images = [ct_img, pancreas_img, tumor_img]

    shapes = [img.shape for img in images]
    affines = [img.affine for img in images]

    if not (shapes[0] == shapes[1] == shapes[2]):
        raise ValueError(
            f"Shape mismatch: CT={shapes[0]}, "
            f"pancreas={shapes[1]}, tumour={shapes[2]}"
        )

    if not (
        np.allclose(affines[0], affines[1], atol=AFFINE_ATOL)
        and np.allclose(affines[0], affines[2], atol=AFFINE_ATOL)
    ):
        raise ValueError("CT/pancreas/tumour affine mismatch")

    return shapes[0]


def make_ct_display(ct_slice):
    finite = ct_slice[np.isfinite(ct_slice)]

    if finite.size == 0:
        raise ValueError("CT slice contains no finite values")

    low, high = np.percentile(finite, WINDOW_PERCENTILES)

    if high <= low:
        high = low + 1

    return np.clip((ct_slice - low) / (high - low), 0, 1)


def generate_overlay(
    ct_slice,
    pancreas_slice,
    tumor_slice,
    patient_id,
    cohort,
    slice_index,
    output_path,
    containment
):
    display = make_ct_display(ct_slice)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: CT with pancreas and tumour contours
    axes[0].imshow(display, cmap="gray")
    if np.any(pancreas_slice):
        axes[0].contour(
            pancreas_slice.astype(float),
            levels=[0.5],
            colors=["cyan"],
            linewidths=0.7
        )
    if np.any(tumor_slice):
        axes[0].contour(
            tumor_slice.astype(float),
            levels=[0.5],
            colors=["red"],
            linewidths=1.0
        )
    axes[0].set_title("CT + pancreas + tumour")

    # Panel 2: CT with tumour and pancreas overlay
    axes[1].imshow(display, cmap="gray")
    axes[1].imshow(
        np.ma.masked_where(~pancreas_slice, pancreas_slice),
        cmap="Blues",
        alpha=0.35
    )
    axes[1].imshow(
        np.ma.masked_where(~tumor_slice, tumor_slice),
        cmap="Reds",
        alpha=0.65
    )
    axes[1].set_title("Pancreas and tumour masks")

    # Panel 3: Mask-only view
    axes[2].imshow(
        pancreas_slice,
        cmap="Blues",
        alpha=0.75
    )
    axes[2].imshow(
        tumor_slice,
        cmap="Reds",
        alpha=0.75
    )
    axes[2].set_title("Mask-only view")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{patient_id} | {cohort} | Axial slice {slice_index} | "
        f"Tumour containment: {containment:.2%}",
        fontsize=11
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("SCRIPT 52 — PENDING MANUAL REVIEW OVERLAY GENERATION")
    print("=" * 70)

    manifest = pd.read_csv(MANIFEST_PATH)
    shortlist = pd.read_csv(SHORTLIST_PATH)

    required_manifest_columns = {
        "patient_id",
        "cohort",
        "ct_path",
        "pancreas_mask_path",
        "tumor_mask_path",
    }

    missing_columns = required_manifest_columns - set(manifest.columns)

    if missing_columns:
        raise ValueError(
            f"Missing manifest columns: {sorted(missing_columns)}"
        )

    if "visual_screening_status" not in shortlist.columns:
        raise ValueError(
            "Shortlist does not contain visual_screening_status"
        )

    pending = shortlist[
        shortlist["visual_screening_status"].astype(str)
        == "NOT_VISUALLY_SCREENED"
    ].copy()

    pending_ids = set(pending["patient_id"].astype(str))

    if pending_ids != set(TARGET_IDS):
        raise ValueError(
            "The pending shortlist IDs differ from the verified "
            f"13-case list.\nFound: {sorted(pending_ids)}"
        )

    selected = manifest[
        manifest["patient_id"].astype(str).isin(TARGET_IDS)
    ].copy()

    if selected["patient_id"].nunique() != len(TARGET_IDS):
        raise ValueError(
            "Expected exactly 13 unique matching manifest cases; "
            f"found {selected['patient_id'].nunique()}"
        )

    if len(selected) != len(TARGET_IDS):
        raise ValueError(
            "Manifest contains duplicate or missing target records."
        )

    selected = selected.set_index("patient_id").loc[TARGET_IDS].reset_index()

    case_results = []
    slice_results = []
    errors = []

    for case_number, row in enumerate(
        selected.to_dict("records"), start=1
    ):
        patient_id = str(row["patient_id"])
        cohort = str(row["cohort"])

        print(f"\n[{case_number}/13] {cohort} | {patient_id}")

        try:
            ct_img, ct = load_nifti(row["ct_path"])
            pancreas_img, pancreas = load_nifti(
                row["pancreas_mask_path"]
            )
            tumor_img, tumor = load_nifti(
                row["tumor_mask_path"]
            )

            shape = validate_geometry(
                ct_img, pancreas_img, tumor_img
            )

            pancreas_mask = pancreas > 0
            tumor_mask = tumor > 0

            pancreas_voxels = int(pancreas_mask.sum())
            tumor_voxels = int(tumor_mask.sum())

            if pancreas_voxels == 0 or tumor_voxels == 0:
                raise ValueError(
                    f"Empty mask: pancreas={pancreas_voxels}, "
                    f"tumour={tumor_voxels}"
                )

            inside_voxels = int(
                np.logical_and(tumor_mask, pancreas_mask).sum()
            )

            containment = inside_voxels / tumor_voxels

            positive_slices = np.where(
                tumor_mask.any(axis=(0, 1))
            )[0]

            case_output = OVERLAY_DIR / patient_id
            case_output.mkdir(parents=True, exist_ok=True)

            print(f"  Geometry: PASS")
            print(f"  CT shape: {shape}")
            print(f"  Tumour-positive slices: {len(positive_slices)}")
            print(f"  Overall containment: {containment:.4%}")

            saved_count = 0

            for slice_index in positive_slices:
                ct_slice = ct[:, :, slice_index]
                pancreas_slice = pancreas_mask[:, :, slice_index]
                tumor_slice = tumor_mask[:, :, slice_index]

                slice_tumor_voxels = int(tumor_slice.sum())
                slice_pancreas_voxels = int(pancreas_slice.sum())

                slice_inside = int(
                    np.logical_and(
                        tumor_slice, pancreas_slice
                    ).sum()
                )

                slice_containment = (
                    slice_inside / slice_tumor_voxels
                    if slice_tumor_voxels > 0 else np.nan
                )

                output_path = (
                    case_output
                    / f"{patient_id}_slice_{slice_index:03d}.png"
                )

                generate_overlay(
                    ct_slice,
                    pancreas_slice,
                    tumor_slice,
                    patient_id,
                    cohort,
                    int(slice_index),
                    output_path,
                    slice_containment
                )

                ras_coordinate = ct_img.affine @ np.array(
                    [0, 0, slice_index, 1], dtype=float
                )

                slice_results.append({
                    "patient_id": patient_id,
                    "cohort": cohort,
                    "slice_index": int(slice_index),
                    "tumor_voxels": slice_tumor_voxels,
                    "pancreas_voxels": slice_pancreas_voxels,
                    "tumor_voxels_inside_pancreas": slice_inside,
                    "tumor_containment_fraction": slice_containment,
                    "slice_centre_ras_x_mm": float(ras_coordinate[0]),
                    "slice_centre_ras_y_mm": float(ras_coordinate[1]),
                    "slice_centre_ras_z_mm": float(ras_coordinate[2]),
                    "overlay_path": str(output_path),
                })

                saved_count += 1

            case_results.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "geometry_status": "PASS",
                "ct_shape": str(shape),
                "pancreas_voxels": pancreas_voxels,
                "tumor_voxels": tumor_voxels,
                "tumor_voxels_inside_pancreas": inside_voxels,
                "tumor_containment_fraction": containment,
                "tumor_positive_slice_count": len(positive_slices),
                "overlays_saved": saved_count,
                "case_status": "GENERATED",
            })

            print(f"  Saved overlays: {saved_count}/{len(positive_slices)}")

        except Exception as exc:
            error_message = str(exc)

            print(f"  ERROR: {error_message}")

            errors.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "error": error_message,
                "traceback": traceback.format_exc(),
            })

            case_results.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "geometry_status": "ERROR_OR_NOT_VALIDATED",
                "ct_shape": "",
                "pancreas_voxels": "",
                "tumor_voxels": "",
                "tumor_voxels_inside_pancreas": "",
                "tumor_containment_fraction": "",
                "tumor_positive_slice_count": "",
                "overlays_saved": 0,
                "case_status": "ERROR",
            })

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    case_df = pd.DataFrame(case_results)
    slice_df = pd.DataFrame(slice_results)
    error_df = pd.DataFrame(errors)

    case_df.to_csv(
        OUTPUT_DIR / "script52_case_summary.csv",
        index=False
    )

    slice_df.to_csv(
        OUTPUT_DIR / "script52_slice_review_index.csv",
        index=False
    )

    error_df.to_csv(
        OUTPUT_DIR / "script52_errors.csv",
        index=False
    )

    successful = int(
        (case_df["case_status"] == "GENERATED").sum()
    )

    total_overlays = len(slice_df)

    summary_lines = [
        "SCRIPT 52 — PENDING MANUAL REVIEW",
        "=" * 50,
        f"Target cases: {len(TARGET_IDS)}",
        f"Successfully generated: {successful}",
        f"Cases with errors: {len(errors)}",
        f"Tumour-positive slice overlays: {total_overlays}",
        f"CPTAC-PDA targets: 9",
        f"MSD targets: 4",
        "",
        "No source cases were modified or excluded.",
        "All flagged cases remain pending manual adjudication.",
    ]

    summary_text = "\n".join(summary_lines)

    (OUTPUT_DIR / "script52_summary.txt").write_text(
        summary_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print(summary_text)
    print("=" * 70)
    print(f"\nOutput directory:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
