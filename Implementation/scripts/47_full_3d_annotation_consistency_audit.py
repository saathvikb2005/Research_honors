from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

from scipy import ndimage

# ============================================================
# SCRIPT 47: FULL 3D ANNOTATION CONSISTENCY AUDIT
#
# Cohorts: CPTAC-PDA + MSD
# Input: Script 45 geometry report
#
# Analyses:
# 1. 3D connected components
# 2. Tumour/pancreas overlap metrics
# 3. 3D physical distances in millimetres
# 4. Slice-level annotation consistency
# 5. Orthogonal views and 3D-style projections
#
# Original files are never modified.
# ============================================================

print("=" * 78)
print("SCRIPT 47: FULL 3D ANNOTATION CONSISTENCY AUDIT")
print("=" * 78)

PROJECT = Path(r"D:\RESEARCH HONORS\Implementation")

INPUT_REPORT = (
    PROJECT / "results" / "cohort_phase" / "script45"
    / "nifti_ct_mask_geometry_case_report.csv"
)

OUTPUT_DIR = (
    PROJECT / "results" / "cohort_phase" / "script47"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OVERLAP_THRESHOLD = 0.80

PRIORITY_CASES = [
    "pancreas_053",
    "pancreas_185",
    "pancreas_306"
]

# 26-connectivity in 3D.
CONNECTIVITY_3D = np.ones((3, 3, 3), dtype=np.uint8)

# ------------------------------------------------------------
# 1. LOAD CASES FLAGGED BY SCRIPT 45/46
# ------------------------------------------------------------

if not INPUT_REPORT.exists():
    raise FileNotFoundError(INPUT_REPORT)

df = pd.read_csv(INPUT_REPORT)

required = [
    "patient_id",
    "cohort",
    "ct_path",
    "pancreas_mask_path",
    "tumor_mask_path",
    "tumor_voxels_inside_pancreas_fraction"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["tumor_voxels_inside_pancreas_fraction"] = pd.to_numeric(
    df["tumor_voxels_inside_pancreas_fraction"],
    errors="coerce"
)

selected = df[
    (df["tumor_voxels_inside_pancreas_fraction"] < OVERLAP_THRESHOLD)
    | (df["patient_id"].isin(PRIORITY_CASES))
].copy()

selected = selected.sort_values(
    "tumor_voxels_inside_pancreas_fraction"
)

print(f"Total NIfTI cases: {len(df)}")
print(f"Cases selected: {len(selected)}")

# ------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------------------

def load_canonical_volume(path):

    original = nib.load(str(path))

    # Reorient in memory to canonical RAS orientation.
    # Source file is not changed.
    canonical = nib.as_closest_canonical(original)

    data = np.asarray(
        canonical.dataobj,
        dtype=np.float32
    )

    if data.ndim != 3:
        raise ValueError(
            f"Expected 3D volume, found shape {data.shape}"
        )

    spacing = tuple(
        float(x) for x in canonical.header.get_zooms()[:3]
    )

    return canonical, data, spacing


def connected_component_stats(mask):

    labels, count = ndimage.label(
        mask,
        structure=CONNECTIVITY_3D
    )

    if count == 0:
        return {
            "count": 0,
            "largest_voxels": 0,
            "largest_fraction": 0.0,
            "component_sizes": ""
        }

    sizes = np.bincount(
        labels.ravel()
    )[1:]

    sizes = np.sort(sizes)[::-1]

    total = int(np.sum(sizes))
    largest = int(sizes[0])

    return {
        "count": int(count),
        "largest_voxels": largest,
        "largest_fraction": (
            largest / total if total else 0.0
        ),
        "component_sizes": ";".join(
            map(str, sizes.tolist())
        )
    }


def get_overlap_metrics(pancreas, tumor):

    p_count = int(np.count_nonzero(pancreas))
    t_count = int(np.count_nonzero(tumor))

    intersection = int(
        np.count_nonzero(pancreas & tumor)
    )

    union = p_count + t_count - intersection

    containment = (
        intersection / t_count
        if t_count > 0 else np.nan
    )

    dice = (
        2 * intersection / (p_count + t_count)
        if (p_count + t_count) > 0 else np.nan
    )

    iou = (
        intersection / union
        if union > 0 else np.nan
    )

    return {
        "pancreas_voxels": p_count,
        "tumor_voxels": t_count,
        "intersection_voxels": intersection,
        "tumor_containment": containment,
        "dice": dice,
        "iou": iou
    }


def calculate_distance_metrics(pancreas, tumor, spacing):

    outside_tumor = tumor & (~pancreas)

    outside_count = int(
        np.count_nonzero(outside_tumor)
    )

    if not np.any(pancreas) or outside_count == 0:
        return {
            "outside_tumor_voxels": outside_count,
            "outside_tumor_min_distance_mm": 0.0 if outside_count == 0 else np.nan,
            "outside_tumor_mean_distance_mm": 0.0 if outside_count == 0 else np.nan,
            "outside_tumor_median_distance_mm": 0.0 if outside_count == 0 else np.nan,
            "outside_tumor_p95_distance_mm": 0.0 if outside_count == 0 else np.nan
        }

    # Distance from every voxel to the nearest pancreas voxel.
    distance_map = ndimage.distance_transform_edt(
        ~pancreas,
        sampling=spacing
    )

    distances = distance_map[outside_tumor]

    return {
        "outside_tumor_voxels": outside_count,
        "outside_tumor_min_distance_mm": float(np.min(distances)),
        "outside_tumor_mean_distance_mm": float(np.mean(distances)),
        "outside_tumor_median_distance_mm": float(np.median(distances)),
        "outside_tumor_p95_distance_mm": float(
            np.percentile(distances, 95)
        )
    }


def slice_consistency(pancreas, tumor):

    # Canonical volume axis 2 is the superior-inferior axis
    # for the RAS-oriented data.
    pancreas_area = np.count_nonzero(
        pancreas,
        axis=(0, 1)
    )

    tumor_area = np.count_nonzero(
        tumor,
        axis=(0, 1)
    )

    tumor_positive = tumor_area > 0
    pancreas_positive = pancreas_area > 0

    tumour_slices = np.where(tumor_positive)[0]

    no_pancreas_slices = np.where(
        tumor_positive & (~pancreas_positive)
    )[0]

    containment_per_slice = []

    for z in tumour_slices:

        intersection = np.count_nonzero(
            pancreas[:, :, z] & tumor[:, :, z]
        )

        tumour_count = int(tumor_area[z])

        containment_per_slice.append(
            intersection / tumour_count
            if tumour_count > 0 else np.nan
        )

    return {
        "tumor_positive_slices": int(len(tumour_slices)),
        "pancreas_positive_slices": int(
            np.count_nonzero(pancreas_positive)
        ),
        "tumor_slices_without_pancreas": int(
            len(no_pancreas_slices)
        ),
        "no_pancreas_slice_indices": ";".join(
            map(str, no_pancreas_slices.tolist())
        ),
        "mean_slice_containment": (
            float(np.nanmean(containment_per_slice))
            if containment_per_slice else np.nan
        ),
        "min_slice_containment": (
            float(np.nanmin(containment_per_slice))
            if containment_per_slice else np.nan
        )
    }


# ------------------------------------------------------------
# 3. VISUALIZATION
# ------------------------------------------------------------

def create_orthogonal_visualization(
    patient_id,
    cohort,
    ct,
    pancreas,
    tumor,
    spacing
):

    # Find the axial slice containing maximum tumour area.
    tumor_area = np.count_nonzero(
        tumor,
        axis=(0, 1)
    )

    if np.max(tumor_area) == 0:
        raise ValueError("Tumour mask is empty.")

    z = int(np.argmax(tumor_area))

    # Find tumour centroid.
    coords = np.argwhere(tumor)

    centroid = np.round(
        np.mean(coords, axis=0)
    ).astype(int)

    x, y, _ = centroid

    x = int(np.clip(x, 0, ct.shape[0] - 1))
    y = int(np.clip(y, 0, ct.shape[1] - 1))

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 11)
    )

    # Axial
    axial_ct = ct[:, :, z]
    axial_p = pancreas[:, :, z]
    axial_t = tumor[:, :, z]

    # Coronal
    coronal_ct = ct[:, y, :]
    coronal_p = pancreas[:, y, :]
    coronal_t = tumor[:, y, :]

    # Sagittal
    sagittal_ct = ct[x, :, :]
    sagittal_p = pancreas[x, :, :]
    sagittal_t = tumor[x, :, :]

    views = [
        (
            "Axial",
            axial_ct,
            axial_p,
            axial_t,
            f"Z={z}"
        ),
        (
            "Coronal",
            coronal_ct,
            coronal_p,
            coronal_t,
            f"Y={y}"
        ),
        (
            "Sagittal",
            sagittal_ct,
            sagittal_p,
            sagittal_t,
            f"X={x}"
        )
    ]

    for col, (name, image, p_mask, t_mask, position) in enumerate(views):

        ax = axes[0, col]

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
                linewidths=1
            )

        if np.any(t_mask):
            ax.contour(
                t_mask.T.astype(float),
                levels=[0.5],
                colors=["red"],
                linewidths=1.2
            )

        ax.set_title(
            f"{name} view ({position})"
        )

        ax.axis("off")

    # --------------------------------------------------------
    # 3D-STYLE MAXIMUM PROJECTION VIEWS
    # --------------------------------------------------------

    projection_axes = [
        (0, "Projection along X"),
        (1, "Projection along Y"),
        (2, "Projection along Z")
    ]

    for col, (axis, title) in enumerate(projection_axes):

        ax = axes[1, col]

        p_projection = np.max(
            pancreas.astype(np.uint8),
            axis=axis
        )

        t_projection = np.max(
            tumor.astype(np.uint8),
            axis=axis
        )

        # Display two independent mask projections.
        ax.imshow(
            p_projection.T,
            cmap="Blues",
            alpha=0.65,
            origin="lower"
        )

        ax.imshow(
            np.ma.masked_where(
                t_projection.T == 0,
                t_projection.T
            ),
            cmap="autumn",
            alpha=0.75,
            origin="lower"
        )

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"{patient_id} | {cohort}\n"
        "Cyan/blue = pancreas | Red/yellow = tumour",
        fontsize=15
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.93]
    )

    output_path = (
        OUTPUT_DIR / f"{patient_id}_3d_consistency.png"
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(output_path)


# ------------------------------------------------------------
# 4. PROCESS CASES
# ------------------------------------------------------------

case_results = []
slice_results = []
error_results = []

for case_number, row in enumerate(
    selected.itertuples(index=False),
    start=1
):

    patient_id = row.patient_id
    cohort = row.cohort

    print(
        f"\n[{case_number}/{len(selected)}] "
        f"{cohort} | {patient_id}"
    )

    try:

        ct_path = Path(row.ct_path)
        pancreas_path = Path(row.pancreas_mask_path)
        tumor_path = Path(row.tumor_mask_path)

        for path in [ct_path, pancreas_path, tumor_path]:
            if not path.is_file():
                raise FileNotFoundError(path)

        # Load canonical volumes.
        ct_img, ct, spacing = load_canonical_volume(
            ct_path
        )

        pancreas_img, pancreas_data, pancreas_spacing = (
            load_canonical_volume(pancreas_path)
        )

        tumor_img, tumor_data, tumor_spacing = (
            load_canonical_volume(tumor_path)
        )

        # Geometry check after canonical orientation.
        if not (
            ct.shape
            == pancreas_data.shape
            == tumor_data.shape
        ):
            raise ValueError(
                "Canonical CT/mask dimensions differ."
            )

        if not (
            np.allclose(ct_img.affine, pancreas_img.affine, atol=1e-4)
            and np.allclose(ct_img.affine, tumor_img.affine, atol=1e-4)
        ):
            raise ValueError(
                "Canonical CT/mask affine mismatch."
            )

        if not (
            np.allclose(spacing, pancreas_spacing, atol=1e-4)
            and np.allclose(spacing, tumor_spacing, atol=1e-4)
        ):
            raise ValueError(
                "Canonical CT/mask spacing mismatch."
            )

        pancreas = pancreas_data > 0
        tumor = tumor_data > 0

        if not np.any(pancreas):
            raise ValueError("Pancreas mask is empty.")

        if not np.any(tumor):
            raise ValueError("Tumour mask is empty.")

        # Component statistics.
        pancreas_cc = connected_component_stats(
            pancreas
        )

        tumor_cc = connected_component_stats(
            tumor
        )

        # Overlap statistics.
        overlap = get_overlap_metrics(
            pancreas,
            tumor
        )

        # Distance statistics.
        distances = calculate_distance_metrics(
            pancreas,
            tumor,
            spacing
        )

        # Slice-level statistics.
        slice_stats = slice_consistency(
            pancreas,
            tumor
        )

        # Record slice-level data.
        pancreas_area = np.count_nonzero(
            pancreas,
            axis=(0, 1)
        )

        tumor_area = np.count_nonzero(
            tumor,
            axis=(0, 1)
        )

        for z in range(len(tumor_area)):

            if tumor_area[z] == 0:
                continue

            intersection = np.count_nonzero(
                pancreas[:, :, z] & tumor[:, :, z]
            )

            slice_results.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "slice_index_canonical": z,
                "pancreas_voxels": int(pancreas_area[z]),
                "tumor_voxels": int(tumor_area[z]),
                "intersection_voxels": int(intersection),
                "tumor_containment": (
                    intersection / tumor_area[z]
                )
            })

        # Generate orthogonal and projection views
        # for the three priority cases.
        visualization_path = ""

        if patient_id in PRIORITY_CASES:

            visualization_path = (
                create_orthogonal_visualization(
                    patient_id,
                    cohort,
                    ct,
                    pancreas,
                    tumor,
                    spacing
                )
            )

        result = {
            "patient_id": patient_id,
            "cohort": cohort,
            "status": "PASS",
            "spacing_mm": ";".join(
                f"{x:.5g}" for x in spacing
            ),
            "volume_shape": "x".join(
                map(str, ct.shape)
            ),
            "pancreas_components": pancreas_cc["count"],
            "pancreas_largest_component_voxels":
                pancreas_cc["largest_voxels"],
            "pancreas_largest_component_fraction":
                pancreas_cc["largest_fraction"],
            "pancreas_component_sizes":
                pancreas_cc["component_sizes"],
            "tumor_components": tumor_cc["count"],
            "tumor_largest_component_voxels":
                tumor_cc["largest_voxels"],
            "tumor_largest_component_fraction":
                tumor_cc["largest_fraction"],
            "tumor_component_sizes":
                tumor_cc["component_sizes"],
            **overlap,
            **distances,
            **slice_stats,
            "visualization_path": visualization_path
        }

        case_results.append(result)

        print(
            f"  Tumour containment: "
            f"{overlap['tumor_containment']:.2%}"
        )

        print(
            f"  Dice: {overlap['dice']:.4f}"
        )

        print(
            f"  Tumour components: "
            f"{tumor_cc['count']}"
        )

        print(
            f"  Pancreas components: "
            f"{pancreas_cc['count']}"
        )

        print(
            f"  Tumour slices without pancreas: "
            f"{slice_stats['tumor_slices_without_pancreas']}"
        )

        if visualization_path:
            print(
                f"  Visualization: "
                f"{Path(visualization_path).name}"
            )

    except Exception as exc:

        print(f"  ERROR: {exc}")

        error_results.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc)
        })


# ------------------------------------------------------------
# 5. SAVE REPORTS
# ------------------------------------------------------------

case_df = pd.DataFrame(case_results)
slice_df = pd.DataFrame(slice_results)

case_df.to_csv(
    OUTPUT_DIR / "script47_3d_case_report.csv",
    index=False
)

slice_df.to_csv(
    OUTPUT_DIR / "script47_slice_consistency_report.csv",
    index=False
)

if error_results:

    pd.DataFrame(error_results).to_csv(
        OUTPUT_DIR / "script47_errors.csv",
        index=False
    )


# ------------------------------------------------------------
# 6. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 78)
print("SCRIPT 47 SUMMARY")
print("=" * 78)

print(f"Cases selected: {len(selected)}")
print(f"Cases processed: {len(case_results)}")
print(f"Errors: {len(error_results)}")
print(f"Tumour-positive slices analyzed: {len(slice_df)}")

if len(case_df):

    print("\n3D CASE SUMMARY:")

    display_columns = [
        "patient_id",
        "cohort",
        "tumor_containment",
        "dice",
        "tumor_components",
        "pancreas_components",
        "tumor_slices_without_pancreas",
        "outside_tumor_mean_distance_mm"
    ]

    print(
        case_df[display_columns].to_string(
            index=False
        )
    )

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nREPORTS:")
print("script47_3d_case_report.csv")
print("script47_slice_consistency_report.csv")

print("\nVISUALIZATIONS:")
print("*_3d_consistency.png")

if error_results:
    print("script47_errors.csv")

print("\nSCRIPT 47 COMPLETED")
print(
    "No original CT images or masks were modified or excluded."
)