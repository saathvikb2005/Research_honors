
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

from scipy import ndimage

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# SCRIPT 48
# FULL-COHORT TUMOUR-PANCREAS ANATOMICAL REVIEW
#
# Cohorts:
#   CPTAC-PDA: 42
#   MSD:       49
#
# Input:
#   Script 45 NIfTI geometry report
#
# Outputs:
#   1. Full-cohort 3D metrics
#   2. Slice-level containment report
#   3. Cohort-level summary
#   4. Targeted CT overlay montages
#
# No source files are modified or excluded.
# ============================================================

print("=" * 78)
print("SCRIPT 48: FULL-COHORT TUMOUR-PANCREAS ANATOMICAL REVIEW")
print("=" * 78)

PROJECT = Path(r"D:\RESEARCH HONORS\Implementation")

INPUT_REPORT = (
    PROJECT / "results" / "cohort_phase" / "script45"
    / "nifti_ct_mask_geometry_case_report.csv"
)

OUTPUT_DIR = (
    PROJECT / "results" / "cohort_phase" / "script48"
)

OVERLAY_DIR = OUTPUT_DIR / "targeted_overlays"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

CONTAINMENT_REVIEW_THRESHOLD = 0.80

PRIORITY_CASES = {
    "pancreas_053",
    "pancreas_185",
    "pancreas_306"
}

CONNECTIVITY = np.ones((3, 3, 3), dtype=np.uint8)

# ------------------------------------------------------------
# 1. LOAD INPUT REPORT
# ------------------------------------------------------------

if not INPUT_REPORT.exists():
    raise FileNotFoundError(
        f"Input report not found: {INPUT_REPORT}"
    )

df = pd.read_csv(INPUT_REPORT)

required_columns = [
    "patient_id",
    "cohort",
    "ct_path",
    "pancreas_mask_path",
    "tumor_mask_path"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns in Script 45 report: {missing}"
    )

print(f"Manifest cases: {len(df)}")

print("\nCohort counts:")
print(df.groupby(["cohort"]).size().to_string())

# ------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------------------

def load_canonical(path):

    image = nib.load(str(path))
    image = nib.as_closest_canonical(image)

    data = np.asarray(
        image.dataobj,
        dtype=np.float32
    )

    if data.ndim != 3:
        raise ValueError(
            f"Expected 3D NIfTI, got shape {data.shape}"
        )

    spacing = tuple(
        float(v) for v in image.header.get_zooms()[:3]
    )

    return image, data, spacing


def component_statistics(mask):

    labels, count = ndimage.label(
        mask,
        structure=CONNECTIVITY
    )

    if count == 0:
        return 0, 0, 0.0, ""

    sizes = np.bincount(
        labels.ravel()
    )[1:]

    sizes = np.sort(sizes)[::-1]

    total = int(sizes.sum())
    largest = int(sizes[0])

    return (
        int(count),
        largest,
        largest / total if total else 0.0,
        ";".join(str(int(x)) for x in sizes)
    )


def overlap_statistics(pancreas, tumor):

    p = int(np.count_nonzero(pancreas))
    t = int(np.count_nonzero(tumor))

    intersection = int(
        np.count_nonzero(pancreas & tumor)
    )

    union = p + t - intersection

    containment = (
        intersection / t if t else np.nan
    )

    dice = (
        2 * intersection / (p + t)
        if p + t else np.nan
    )

    iou = (
        intersection / union
        if union else np.nan
    )

    return {
        "pancreas_voxels": p,
        "tumor_voxels": t,
        "intersection_voxels": intersection,
        "tumor_voxels_inside_pancreas": intersection,
        "tumor_containment": containment,
        "dice": dice,
        "iou": iou
    }


def outside_distance_statistics(
    pancreas,
    tumor,
    spacing
):
    """
    Calculate distances from tumour voxels outside the
    pancreas mask to the nearest pancreas-mask voxel.

    Uses a cropped region around the union of the masks
    to reduce memory use. Distances are in millimetres.
    """

    outside = tumor & (~pancreas)

    outside_count = int(
        np.count_nonzero(outside)
    )

    if outside_count == 0:

        return {
            "outside_tumor_voxels": 0,
            "outside_tumor_min_distance_mm": 0.0,
            "outside_tumor_mean_distance_mm": 0.0,
            "outside_tumor_median_distance_mm": 0.0,
            "outside_tumor_p95_distance_mm": 0.0
        }

    if not np.any(pancreas):

        return {
            "outside_tumor_voxels": outside_count,
            "outside_tumor_min_distance_mm": np.nan,
            "outside_tumor_mean_distance_mm": np.nan,
            "outside_tumor_median_distance_mm": np.nan,
            "outside_tumor_p95_distance_mm": np.nan
        }

    union_mask = pancreas | tumor
    coords = np.where(union_mask)

    # Crop with a small margin.
    margin = 5

    starts = [
        max(0, int(np.min(axis_values)) - margin)
        for axis_values in coords
    ]

    stops = [
        min(
            union_mask.shape[i],
            int(np.max(coords[i])) + margin + 1
        )
        for i in range(3)
    ]

    slices = tuple(
        slice(starts[i], stops[i])
        for i in range(3)
    )

    p_crop = pancreas[slices]
    outside_crop = outside[slices]

    distance_map = ndimage.distance_transform_edt(
        ~p_crop,
        sampling=spacing
    )

    distances = distance_map[outside_crop]

    return {
        "outside_tumor_voxels": outside_count,
        "outside_tumor_min_distance_mm":
            float(np.min(distances)),
        "outside_tumor_mean_distance_mm":
            float(np.mean(distances)),
        "outside_tumor_median_distance_mm":
            float(np.median(distances)),
        "outside_tumor_p95_distance_mm":
            float(np.percentile(distances, 95))
    }


def slice_statistics(pancreas, tumor):

    # Canonical axis 2 is used for slice-wise analysis.
    p_area = np.count_nonzero(
        pancreas,
        axis=(0, 1)
    )

    t_area = np.count_nonzero(
        tumor,
        axis=(0, 1)
    )

    positive_slices = np.where(t_area > 0)[0]

    no_pancreas_slices = np.where(
        (t_area > 0) & (p_area == 0)
    )[0]

    containment_values = []

    for z in positive_slices:

        intersection = np.count_nonzero(
            pancreas[:, :, z] & tumor[:, :, z]
        )

        containment_values.append(
            intersection / t_area[z]
        )

    if containment_values:

        mean_containment = float(
            np.mean(containment_values)
        )

        min_containment = float(
            np.min(containment_values)
        )

        median_containment = float(
            np.median(containment_values)
        )

    else:

        mean_containment = np.nan
        min_containment = np.nan
        median_containment = np.nan

    return {
        "tumor_positive_slices": int(len(positive_slices)),
        "pancreas_positive_slices": int(
            np.count_nonzero(p_area)
        ),
        "tumor_slices_without_pancreas": int(
            len(no_pancreas_slices)
        ),
        "no_pancreas_slice_indices": ";".join(
            map(str, no_pancreas_slices.tolist())
        ),
        "mean_slice_containment": mean_containment,
        "median_slice_containment": median_containment,
        "min_slice_containment": min_containment
    }, p_area, t_area


# ------------------------------------------------------------
# 3. SELECT VISUAL REVIEW CASES
# ------------------------------------------------------------

review_rows = []

for row in df.itertuples(index=False):

    patient_id = str(row.patient_id)

    # Priority cases are always selected.
    if patient_id in PRIORITY_CASES:
        review_rows.append(row)
        continue

    # All cases will be measured. Visual selection is
    # completed after calculating containment.

# ------------------------------------------------------------
# 4. PROCESS ALL 91 CASES
# ------------------------------------------------------------

case_results = []
slice_results = []
error_results = []

visualization_data = {}

for number, row in enumerate(
    df.itertuples(index=False),
    start=1
):

    patient_id = str(row.patient_id)
    cohort = str(row.cohort)

    print(
        f"\n[{number}/{len(df)}] "
        f"{cohort} | {patient_id}"
    )

    try:

        ct_path = Path(row.ct_path)
        pancreas_path = Path(row.pancreas_mask_path)
        tumor_path = Path(row.tumor_mask_path)

        for path in [
            ct_path,
            pancreas_path,
            tumor_path
        ]:

            if not path.is_file():
                raise FileNotFoundError(path)

        ct_img, ct, spacing = load_canonical(
            ct_path
        )

        pancreas_img, pancreas_data, p_spacing = (
            load_canonical(pancreas_path)
        )

        tumor_img, tumor_data, t_spacing = (
            load_canonical(tumor_path)
        )

        # Geometry checks.
        if not (
            ct.shape
            == pancreas_data.shape
            == tumor_data.shape
        ):
            raise ValueError(
                "CT and mask shapes differ after canonical orientation."
            )

        if not (
            np.allclose(
                ct_img.affine,
                pancreas_img.affine,
                atol=1e-4
            )
            and np.allclose(
                ct_img.affine,
                tumor_img.affine,
                atol=1e-4
            )
        ):
            raise ValueError(
                "CT and mask affine mismatch."
            )

        if not (
            np.allclose(spacing, p_spacing, atol=1e-4)
            and np.allclose(spacing, t_spacing, atol=1e-4)
        ):
            raise ValueError(
                "CT and mask spacing mismatch."
            )

        pancreas = pancreas_data > 0
        tumor = tumor_data > 0

        if not np.any(pancreas):
            raise ValueError("Empty pancreas mask.")

        if not np.any(tumor):
            raise ValueError("Empty tumour mask.")

        overlap = overlap_statistics(
            pancreas,
            tumor
        )

        distances = outside_distance_statistics(
            pancreas,
            tumor,
            spacing
        )

        slices, p_area, t_area = slice_statistics(
            pancreas,
            tumor
        )

        p_components, p_largest, p_fraction, p_sizes = (
            component_statistics(pancreas)
        )

        t_components, t_largest, t_fraction, t_sizes = (
            component_statistics(tumor)
        )

        containment = overlap["tumor_containment"]

        if containment < CONTAINMENT_REVIEW_THRESHOLD:
            review_status = "REVIEW"
        else:
            review_status = "BELOW_REVIEW_TRIGGER"

        if patient_id in PRIORITY_CASES:
            review_status = "PRIORITY_REVIEW"

        result = {
            "patient_id": patient_id,
            "cohort": cohort,
            "status": "PASS",
            "review_status": review_status,
            "volume_shape": "x".join(map(str, ct.shape)),
            "spacing_mm": ";".join(
                f"{v:.5f}" for v in spacing
            ),
            **overlap,
            **distances,
            **slices,
            "pancreas_components": p_components,
            "pancreas_largest_component_voxels": p_largest,
            "pancreas_largest_component_fraction": p_fraction,
            "pancreas_component_sizes": p_sizes,
            "tumor_components": t_components,
            "tumor_largest_component_voxels": t_largest,
            "tumor_largest_component_fraction": t_fraction,
            "tumor_component_sizes": t_sizes
        }

        case_results.append(result)

        # Record slice-level results.
        for z in np.where(t_area > 0)[0]:

            intersection = np.count_nonzero(
                pancreas[:, :, z] & tumor[:, :, z]
            )

            slice_results.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "slice_index_canonical": int(z),
                "pancreas_voxels": int(p_area[z]),
                "tumor_voxels": int(t_area[z]),
                "intersection_voxels": int(intersection),
                "tumor_containment": (
                    intersection / t_area[z]
                ),
                "pancreas_empty": bool(p_area[z] == 0)
            })

        print(
            f"  Tumour containment: {containment:.2%}"
        )

        print(
            f"  Outside tumour mean distance: "
            f"{distances['outside_tumor_mean_distance_mm']:.2f} mm"
        )

        print(
            f"  Tumour-positive slices without pancreas: "
            f"{slices['tumor_slices_without_pancreas']}"
        )

        # Keep image data only for cases selected for visualization.
        if (
            containment < CONTAINMENT_REVIEW_THRESHOLD
            or patient_id in PRIORITY_CASES
        ):

            visualization_data[patient_id] = {
                "cohort": cohort,
                "ct": ct,
                "pancreas": pancreas,
                "tumor": tumor,
                "containment": containment
            }

    except Exception as exc:

        print(f"  ERROR: {exc}")

        error_results.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc)
        })


# ------------------------------------------------------------
# 5. TARGETED CT OVERLAY MONTAGES
# ------------------------------------------------------------

def create_overlay_montage(
    patient_id,
    cohort,
    ct,
    pancreas,
    tumor,
    containment
):

    tumor_area = np.count_nonzero(
        tumor,
        axis=(0, 1)
    )

    positive_slices = np.where(
        tumor_area > 0
    )[0]

    if len(positive_slices) == 0:
        return ""

    # Calculate slice containment.
    slice_containment = {}

    for z in positive_slices:

        t_count = int(tumor_area[z])

        intersection = np.count_nonzero(
            pancreas[:, :, z] & tumor[:, :, z]
        )

        slice_containment[int(z)] = (
            intersection / t_count
            if t_count else np.nan
        )

    # Select representative slices:
    # first, 25%, median, 75%, last, lowest containment.
    candidates = [
        int(positive_slices[0]),
        int(positive_slices[len(positive_slices) // 4]),
        int(positive_slices[len(positive_slices) // 2]),
        int(positive_slices[(3 * len(positive_slices)) // 4]),
        int(positive_slices[-1]),
        int(min(
            slice_containment,
            key=slice_containment.get
        ))
    ]

    selected_slices = sorted(set(candidates))

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 10)
    )

    axes = axes.ravel()

    for index, ax in enumerate(axes):

        if index >= len(selected_slices):
            ax.axis("off")
            continue

        z = selected_slices[index]

        image = ct[:, :, z]
        p_mask = pancreas[:, :, z]
        t_mask = tumor[:, :, z]

        finite = image[np.isfinite(image)]

        if finite.size:

            vmin, vmax = np.percentile(
                finite,
                [1, 99]
            )

        else:

            vmin, vmax = -150, 250

        if vmax <= vmin:
            vmax = vmin + 1e-5

        ax.imshow(
            image.T,
            cmap="gray",
            origin="lower",
            vmin=vmin,
            vmax=vmax
        )

        if np.any(p_mask):
            ax.contour(
                p_mask.T.astype(float),
                levels=[0.5],
                colors=["cyan"],
                linewidths=1.1
            )

        if np.any(t_mask):
            ax.contour(
                t_mask.T.astype(float),
                levels=[0.5],
                colors=["red"],
                linewidths=1.2
            )

        ax.set_title(
            f"Slice {z}\n"
            f"Tumour={int(t_mask.sum())} | "
            f"Pancreas={int(p_mask.sum())}\n"
            f"Containment={slice_containment[z]:.1%}"
        )

        ax.axis("off")

    fig.suptitle(
        f"{patient_id} | {cohort}\n"
        f"3D tumour containment: {containment:.2%}\n"
        "Cyan = pancreas | Red = tumour",
        fontsize=14
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.91]
    )

    output_path = (
        OVERLAY_DIR / f"{patient_id}_overlay_review.png"
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(output_path)


print("\n" + "=" * 78)
print("GENERATING TARGETED OVERLAYS")
print("=" * 78)

overlay_results = []

for patient_id, data in visualization_data.items():

    try:

        path = create_overlay_montage(
            patient_id,
            data["cohort"],
            data["ct"],
            data["pancreas"],
            data["tumor"],
            data["containment"]
        )

        overlay_results.append({
            "patient_id": patient_id,
            "cohort": data["cohort"],
            "containment": data["containment"],
            "overlay_path": path
        })

        print(
            f"  Created: {patient_id}_overlay_review.png"
        )

    except Exception as exc:

        print(
            f"  Visualization error for {patient_id}: {exc}"
        )


# ------------------------------------------------------------
# 6. SAVE CASE AND SLICE REPORTS
# ------------------------------------------------------------

case_df = pd.DataFrame(case_results)
slice_df = pd.DataFrame(slice_results)

case_df.to_csv(
    OUTPUT_DIR / "script48_full_cohort_case_report.csv",
    index=False
)

slice_df.to_csv(
    OUTPUT_DIR / "script48_full_cohort_slice_report.csv",
    index=False
)

if overlay_results:

    pd.DataFrame(overlay_results).to_csv(
        OUTPUT_DIR / "script48_overlay_index.csv",
        index=False
    )

if error_results:

    pd.DataFrame(error_results).to_csv(
        OUTPUT_DIR / "script48_errors.csv",
        index=False
    )


# ------------------------------------------------------------
# 7. COHORT-LEVEL SUMMARY
# ------------------------------------------------------------

if len(case_df):

    summary_rows = []

    for cohort, group in case_df.groupby("cohort"):

        summary_rows.append({

            "cohort": cohort,
            "cases": len(group),

            "mean_tumor_containment":
                group["tumor_containment"].mean(),

            "median_tumor_containment":
                group["tumor_containment"].median(),

            "min_tumor_containment":
                group["tumor_containment"].min(),

            "max_tumor_containment":
                group["tumor_containment"].max(),

            "cases_below_80_percent":
                int(
                    (
                        group["tumor_containment"]
                        < CONTAINMENT_REVIEW_THRESHOLD
                    ).sum()
                ),

            "mean_dice":
                group["dice"].mean(),

            "mean_iou":
                group["iou"].mean(),

            "mean_outside_distance_mm":
                group["outside_tumor_mean_distance_mm"].mean(),

            "cases_with_tumor_slices_without_pancreas":
                int(
                    (
                        group["tumor_slices_without_pancreas"]
                        > 0
                    ).sum()
                ),

            "cases_with_multiple_pancreas_components":
                int(
                    (
                        group["pancreas_components"]
                        > 1
                    ).sum()
                )
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        OUTPUT_DIR / "script48_cohort_summary.csv",
        index=False
    )

else:

    summary_df = pd.DataFrame()


# ------------------------------------------------------------
# 8. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 78)
print("SCRIPT 48 SUMMARY")
print("=" * 78)

print(f"Total cases in input: {len(df)}")
print(f"Successfully processed: {len(case_df)}")
print(f"Errors: {len(error_results)}")
print(f"Tumour-positive slices analyzed: {len(slice_df)}")

if len(case_df):

    print("\nREVIEW COUNTS:")

    print(
        case_df.groupby(
            ["cohort", "review_status"]
        ).size().to_string()
    )

    print("\nCOHORT SUMMARY:")

    print(
        summary_df.to_string(index=False)
    )

    print("\nLOWEST CONTAINMENT CASES:")

    print(
        case_df.sort_values(
            "tumor_containment"
        )[
            [
                "patient_id",
                "cohort",
                "tumor_containment",
                "dice",
                "outside_tumor_mean_distance_mm",
                "tumor_slices_without_pancreas"
            ]
        ].head(15).to_string(index=False)
    )

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nREPORTS:")
print("script48_full_cohort_case_report.csv")
print("script48_full_cohort_slice_report.csv")
print("script48_cohort_summary.csv")
print("script48_overlay_index.csv")

if error_results:
    print("script48_errors.csv")

print("\nOVERLAYS:")
print(OVERLAY_DIR)

print("\nSCRIPT 48 COMPLETED")
print(
    "No original CT images or masks were modified or excluded."
)
