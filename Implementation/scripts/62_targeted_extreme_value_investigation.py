
"""
SCRIPT 62 - TARGETED EXTREME-VALUE INVESTIGATION

Purpose
-------
Investigate all NIfTI cases containing CT values below -1024.

Analyses:
1. Identify all cases containing extreme values.
2. Quantify exact extreme intensity values.
3. Identify 3D connected components using 26-connectivity.
4. Measure component overlap with the estimated body envelope.
5. Measure 2D distance from the estimated body boundary.
6. Check pancreas and tumour mask overlap.
7. Generate per-slice statistics.
8. Export detailed summaries and top connected components.

Priority cases:
    pancreas_053
    C3N_01382
    C3L_03123

Important:
- No source images or masks are modified.
- No cases are excluded.
- No intensity clipping or normalization is performed.
- Body envelope remains a heuristic, not a validated segmentation.
- Distance measurements are 2D in-plane pixel distances, not mm.
- Results require scientific interpretation and visual QC.

Run:
python .\\scripts\\62_targeted_extreme_value_investigation.py
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import nibabel as nib

from scipy import ndimage


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR
    / "results"
    / "cohort_phase"
    / "script53_corrected"
    / "preprocessing_manifest.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "preprocessing"
    / "script62_targeted_extreme_value_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTREME_THRESHOLD = -1024.0
BODY_THRESHOLD = -700.0
BODY_CLOSING_RADIUS = 5

PRIORITY_CASES = [
    "pancreas_053",
    "C3N_01382",
    "C3L_03123",
]

# Keep component-level output manageable.
TOP_COMPONENTS_TO_EXPORT = 100

# 26-connectivity in 3D.
CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)

# 8-connectivity in 2D.
CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)

AFFINE_ATOL = 1e-4


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df, aliases, required=True):

    lookup = {
        normalize_name(col): col
        for col in df.columns
    }

    for alias in aliases:
        key = normalize_name(alias)

        if key in lookup:
            return lookup[key]

    if required:
        raise ValueError(
            f"Required column not found.\n"
            f"Aliases: {aliases}\n"
            f"Available: {list(df.columns)}"
        )

    return None


def safe_path(value):

    if value is None or pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() in {
        "nan", "none", "null"
    }:
        return None

    return Path(value)


def is_nifti(path):

    if path is None:
        return False

    name = path.name.lower()

    return (
        name.endswith(".nii")
        or name.endswith(".nii.gz")
    )


def load_nifti(path):

    image = nib.load(str(path))

    # Apply NIfTI scaling through the image proxy.
    data = np.asarray(
        image.dataobj,
        dtype=np.float32
    )

    return image, data


def affine_matches(image_a, image_b):

    return np.allclose(
        image_a.affine,
        image_b.affine,
        atol=AFFINE_ATOL,
        rtol=0
    )


def safe_divide(a, b):

    if b == 0:
        return np.nan

    return float(a) / float(b)


# ============================================================
# 3. BODY ENVELOPE
# ============================================================

def create_body_envelope(ct):

    """
    Same operational body-envelope heuristic as Script 60A/61.

    CT > -700
    Largest 2D connected component
    Morphological closing
    Hole filling

    This is not validated clinical segmentation.
    """

    envelope = np.zeros(
        ct.shape,
        dtype=bool
    )

    slice_records = []

    y, x = np.ogrid[
        -BODY_CLOSING_RADIUS:BODY_CLOSING_RADIUS + 1,
        -BODY_CLOSING_RADIUS:BODY_CLOSING_RADIUS + 1
    ]

    disk = (
        x * x + y * y
        <= BODY_CLOSING_RADIUS ** 2
    )

    for z in range(ct.shape[2]):

        image_slice = ct[:, :, z]

        candidate = (
            np.isfinite(image_slice)
            & (image_slice > BODY_THRESHOLD)
        )

        labels, component_count = ndimage.label(
            candidate,
            structure=CONNECTIVITY_8
        )

        if component_count == 0:

            slice_records.append({
                "slice_index": z,
                "candidate_pixels": int(candidate.sum()),
                "component_count": 0,
                "body_envelope_pixels": 0,
                "status": "NO_COMPONENT",
            })

            continue

        sizes = np.bincount(labels.ravel())
        sizes[0] = 0

        largest_label = int(np.argmax(sizes))

        largest = labels == largest_label

        closed = ndimage.binary_closing(
            largest,
            structure=disk
        )

        filled = ndimage.binary_fill_holes(closed)

        envelope[:, :, z] = filled

        slice_records.append({
            "slice_index": z,
            "candidate_pixels": int(candidate.sum()),
            "component_count": int(component_count),
            "body_envelope_pixels": int(filled.sum()),
            "status": "OK" if filled.any() else "EMPTY",
        })

    return envelope, pd.DataFrame(slice_records)


# ============================================================
# 4. LOAD AND VALIDATE ANATOMICAL MASKS
# ============================================================

def load_mask(path, ct_image, ct_shape, mask_name):

    result = {
        "mask": None,
        "status": "NOT_AVAILABLE",
    }

    if path is None:
        return result

    if not path.exists():

        result["status"] = "FILE_NOT_FOUND"
        return result

    try:

        mask_image, mask_data = load_nifti(path)

        if mask_data.shape != ct_shape:

            result["status"] = (
                f"SHAPE_MISMATCH: {mask_data.shape}"
            )

            return result

        if not affine_matches(ct_image, mask_image):

            result["status"] = "AFFINE_MISMATCH"
            return result

        mask = (
            np.isfinite(mask_data)
            & (mask_data > 0)
        )

        result["mask"] = mask
        result["status"] = "PASS"

        return result

    except Exception as exc:

        result["status"] = (
            f"LOAD_ERROR: {type(exc).__name__}: {exc}"
        )

        return result


# ============================================================
# 5. EXACT EXTREME-VALUE DISTRIBUTION
# ============================================================

def build_value_distribution(
    case_id,
    cohort,
    ct,
    extreme_mask
):

    values = ct[extreme_mask]

    if values.size == 0:
        return []

    unique_values, counts = np.unique(
        values,
        return_counts=True
    )

    records = []

    for value, count in zip(unique_values, counts):

        records.append({
            "case_id": case_id,
            "cohort": cohort,
            "intensity_value": float(value),
            "voxel_count": int(count),
            "fraction_of_extreme_voxels": safe_divide(
                count,
                values.size
            ),
        })

    return records


# ============================================================
# 6. 3D CONNECTED COMPONENT ANALYSIS
# ============================================================

def analyse_components(
    case_id,
    cohort,
    extreme_mask,
    body_envelope,
    pancreas_mask,
    tumour_mask
):

    """
    Label all extreme-value voxels using 26-connectivity.

    All component counts are calculated.
    Detailed geometry is exported for the largest components only.
    """

    labels, component_count = ndimage.label(
        extreme_mask,
        structure=CONNECTIVITY_26
    )

    if component_count == 0:
        return {
            "component_summary": {},
            "component_records": [],
        }

    sizes = np.bincount(
        labels.ravel(),
        minlength=component_count + 1
    )

    sizes[0] = 0

    extreme_total = int(sizes[1:].sum())

    # Aggregate overlap counts by component label.
    body_counts = np.bincount(
        labels.ravel(),
        weights=body_envelope.ravel().astype(np.uint8),
        minlength=component_count + 1
    )

    pancreas_counts = None
    tumour_counts = None

    if pancreas_mask is not None:

        pancreas_counts = np.bincount(
            labels.ravel(),
            weights=pancreas_mask.ravel().astype(np.uint8),
            minlength=component_count + 1
        )

    if tumour_mask is not None:

        tumour_counts = np.bincount(
            labels.ravel(),
            weights=tumour_mask.ravel().astype(np.uint8),
            minlength=component_count + 1
        )

    component_ids = np.arange(
        1,
        component_count + 1
    )

    # Largest components first.
    sorted_ids = component_ids[
        np.argsort(sizes[1:])[::-1]
    ]

    top_ids = sorted_ids[
        :TOP_COMPONENTS_TO_EXPORT
    ]

    component_records = []

    for rank, component_id in enumerate(top_ids, start=1):

        component_id = int(component_id)

        component_size = int(sizes[component_id])

        # Obtain bounding box without repeatedly scanning full volume.
        slices = ndimage.find_objects(
            labels,
            max_label=component_id
        )[component_id - 1]

        if slices is None:
            continue

        region_labels = labels[slices]

        local_component = (
            region_labels == component_id
        )

        local_ct_values = None

        # Bounding box coordinates.
        bbox = [
            (s.start, s.stop)
            for s in slices
        ]

        component_records.append({
            "case_id": case_id,
            "cohort": cohort,
            "component_rank": rank,
            "component_id": component_id,
            "voxel_count": component_size,
            "fraction_of_extreme_voxels": safe_divide(
                component_size,
                extreme_total
            ),
            "body_overlap_voxels": int(
                body_counts[component_id]
            ),
            "pancreas_overlap_voxels": (
                int(pancreas_counts[component_id])
                if pancreas_counts is not None
                else None
            ),
            "tumour_overlap_voxels": (
                int(tumour_counts[component_id])
                if tumour_counts is not None
                else None
            ),
            "x_start": bbox[0][0],
            "x_stop": bbox[0][1],
            "y_start": bbox[1][0],
            "y_stop": bbox[1][1],
            "z_start": bbox[2][0],
            "z_stop": bbox[2][1],
            "bbox_voxels": int(local_component.sum()),
        })

    body_intersecting_components = int(
        np.count_nonzero(
            (body_counts[1:] > 0)
        )
    )

    pancreas_intersecting_components = (
        int(np.count_nonzero(pancreas_counts[1:] > 0))
        if pancreas_counts is not None
        else None
    )

    tumour_intersecting_components = (
        int(np.count_nonzero(tumour_counts[1:] > 0))
        if tumour_counts is not None
        else None
    )

    component_summary = {
        "component_count_26": int(component_count),
        "largest_component_voxels": int(sizes[1:].max()),
        "median_component_voxels": float(
            np.median(sizes[1:])
        ),
        "mean_component_voxels": float(
            np.mean(sizes[1:])
        ),
        "components_over_100_voxels": int(
            np.count_nonzero(sizes[1:] > 100)
        ),
        "components_over_1000_voxels": int(
            np.count_nonzero(sizes[1:] > 1000)
        ),
        "components_intersecting_body_envelope": (
            body_intersecting_components
        ),
        "components_intersecting_pancreas": (
            pancreas_intersecting_components
        ),
        "components_intersecting_tumour": (
            tumour_intersecting_components
        ),
    }

    return {
        "component_summary": component_summary,
        "component_records": component_records,
    }


# ============================================================
# 7. PER-SLICE DISTANCE AND OVERLAP ANALYSIS
# ============================================================

def analyse_slices(
    case_id,
    cohort,
    ct,
    extreme_mask,
    body_envelope,
    pancreas_mask,
    tumour_mask
):

    records = []

    for z in range(ct.shape[2]):

        extreme_slice = extreme_mask[:, :, z]
        body_slice = body_envelope[:, :, z]

        extreme_count = int(extreme_slice.sum())
        body_overlap = int(
            (extreme_slice & body_slice).sum()
        )

        outside_count = (
            extreme_count - body_overlap
        )

        # In-plane distance to the boundary of the estimated envelope.
        if body_slice.any():

            inside_distance = ndimage.distance_transform_edt(
                body_slice
            )

            outside_distance = ndimage.distance_transform_edt(
                ~body_slice
            )

            inside_extreme_distances = inside_distance[
                extreme_slice & body_slice
            ]

            outside_extreme_distances = outside_distance[
                extreme_slice & (~body_slice)
            ]

        else:

            inside_extreme_distances = np.array([])
            outside_extreme_distances = np.array([])

        pancreas_overlap = (
            int(
                (
                    extreme_slice
                    & pancreas_mask[:, :, z]
                ).sum()
            )
            if pancreas_mask is not None
            else None
        )

        tumour_overlap = (
            int(
                (
                    extreme_slice
                    & tumour_mask[:, :, z]
                ).sum()
            )
            if tumour_mask is not None
            else None
        )

        slice_values = ct[:, :, z][extreme_slice]

        records.append({
            "case_id": case_id,
            "cohort": cohort,
            "slice_index": z,
            "extreme_voxels": extreme_count,
            "body_envelope_overlap": body_overlap,
            "outside_envelope_extreme_voxels": outside_count,
            "pancreas_overlap_voxels": pancreas_overlap,
            "tumour_overlap_voxels": tumour_overlap,
            "minimum_extreme_value": (
                float(slice_values.min())
                if slice_values.size else np.nan
            ),
            "maximum_extreme_value": (
                float(slice_values.max())
                if slice_values.size else np.nan
            ),
            "inside_body_distance_mean_px": (
                float(inside_extreme_distances.mean())
                if inside_extreme_distances.size else np.nan
            ),
            "inside_body_distance_max_px": (
                float(inside_extreme_distances.max())
                if inside_extreme_distances.size else np.nan
            ),
            "outside_body_distance_mean_px": (
                float(outside_extreme_distances.mean())
                if outside_extreme_distances.size else np.nan
            ),
            "outside_body_distance_max_px": (
                float(outside_extreme_distances.max())
                if outside_extreme_distances.size else np.nan
            ),
        })

    return records


# ============================================================
# 8. PROCESS ONE CASE
# ============================================================

def process_case(row, columns):

    case_id = str(row[columns["case_id"]]).strip()
    cohort = str(row[columns["cohort"]]).strip()

    ct_path = safe_path(row[columns["ct_path"]])

    pancreas_path = (
        safe_path(row[columns["pancreas_path"]])
        if columns["pancreas_path"]
        else None
    )

    tumour_path = (
        safe_path(row[columns["tumour_path"]])
        if columns["tumour_path"]
        else None
    )

    print(f"\nProcessing {case_id} | {cohort}")

    if ct_path is None or not ct_path.exists():
        print("  SKIPPED: CT path missing.")
        return None

    if not is_nifti(ct_path):
        print("  SKIPPED: CT is not NIfTI.")
        return None

    try:

        ct_image, ct = load_nifti(ct_path)

        if ct.ndim != 3:
            raise ValueError(
                f"Expected 3D CT, found {ct.shape}"
            )

        finite = np.isfinite(ct)

        extreme_mask = (
            finite
            & (ct < EXTREME_THRESHOLD)
        )

        total_finite = int(finite.sum())
        extreme_count = int(extreme_mask.sum())

        if extreme_count == 0:
            print("  No extreme values. Not a flagged case.")
            return None

        # ----------------------------------------------------
        # Body envelope
        # ----------------------------------------------------

        body_envelope, body_slice_quality = (
            create_body_envelope(ct)
        )

        body_overlap = int(
            (extreme_mask & body_envelope).sum()
        )

        outside_body = (
            extreme_mask & (~body_envelope)
        )

        outside_count = int(outside_body.sum())

        # ----------------------------------------------------
        # Anatomical masks
        # ----------------------------------------------------

        pancreas_result = load_mask(
            pancreas_path,
            ct_image,
            ct.shape,
            "pancreas"
        )

        tumour_result = load_mask(
            tumour_path,
            ct_image,
            ct.shape,
            "tumour"
        )

        pancreas_mask = pancreas_result["mask"]
        tumour_mask = tumour_result["mask"]

        pancreas_overlap = (
            int((extreme_mask & pancreas_mask).sum())
            if pancreas_mask is not None
            else None
        )

        tumour_overlap = (
            int((extreme_mask & tumour_mask).sum())
            if tumour_mask is not None
            else None
        )

        # ----------------------------------------------------
        # Exact intensity distribution
        # ----------------------------------------------------

        value_records = build_value_distribution(
            case_id,
            cohort,
            ct,
            extreme_mask
        )

        # ----------------------------------------------------
        # 3D connected components
        # ----------------------------------------------------

        component_result = analyse_components(
            case_id,
            cohort,
            extreme_mask,
            body_envelope,
            pancreas_mask,
            tumour_mask
        )

        # ----------------------------------------------------
        # Slice-level analysis
        # ----------------------------------------------------

        slice_records = analyse_slices(
            case_id,
            cohort,
            ct,
            extreme_mask,
            body_envelope,
            pancreas_mask,
            tumour_mask
        )

        # ----------------------------------------------------
        # Body overlap intensity distribution
        # ----------------------------------------------------

        body_extreme_values = ct[
            extreme_mask & body_envelope
        ]

        outside_extreme_values = ct[
            extreme_mask & (~body_envelope)
        ]

        body_unique = (
            np.unique(body_extreme_values, return_counts=True)
            if body_extreme_values.size
            else (np.array([]), np.array([]))
        )

        # ----------------------------------------------------
        # Per-case summary
        # ----------------------------------------------------

        summary = {
            "case_id": case_id,
            "cohort": cohort,
            "ct_shape": str(ct.shape),
            "total_finite_voxels": total_finite,
            "extreme_voxels": extreme_count,
            "extreme_fraction": safe_divide(
                extreme_count,
                total_finite
            ),
            "minimum_ct_value": float(
                np.nanmin(ct)
            ),
            "maximum_ct_value": float(
                np.nanmax(ct)
            ),
            "body_envelope_overlap_voxels": body_overlap,
            "outside_body_envelope_voxels": outside_count,
            "body_overlap_fraction_of_extremes": safe_divide(
                body_overlap,
                extreme_count
            ),
            "outside_overlap_fraction_of_extremes": safe_divide(
                outside_count,
                extreme_count
            ),
            "body_overlap_minimum_value": (
                float(body_extreme_values.min())
                if body_extreme_values.size else np.nan
            ),
            "body_overlap_maximum_value": (
                float(body_extreme_values.max())
                if body_extreme_values.size else np.nan
            ),
            "outside_overlap_minimum_value": (
                float(outside_extreme_values.min())
                if outside_extreme_values.size else np.nan
            ),
            "outside_overlap_maximum_value": (
                float(outside_extreme_values.max())
                if outside_extreme_values.size else np.nan
            ),
            "pancreas_overlap_voxels": pancreas_overlap,
            "tumour_overlap_voxels": tumour_overlap,
            "pancreas_mask_status": pancreas_result["status"],
            "tumour_mask_status": tumour_result["status"],
            "body_envelope_empty_slices": int(
                (body_slice_quality["status"] != "OK").sum()
            ),
            "priority_case": case_id in PRIORITY_CASES,
        }

        summary.update(
            component_result["component_summary"]
        )

        # ----------------------------------------------------
        # Additional outputs for this case
        # ----------------------------------------------------

        case_dir = OUTPUT_DIR / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        pd.DataFrame(value_records).to_csv(
            case_dir / "exact_extreme_value_distribution.csv",
            index=False
        )

        pd.DataFrame(
            component_result["component_records"]
        ).to_csv(
            case_dir / "largest_100_components.csv",
            index=False
        )

        pd.DataFrame(slice_records).to_csv(
            case_dir / "slice_level_analysis.csv",
            index=False
        )

        body_slice_quality.to_csv(
            case_dir / "body_envelope_slice_quality.csv",
            index=False
        )

        print(f"  Extreme voxels: {extreme_count:,}")
        print(
            f"  Extreme fraction: "
            f"{summary['extreme_fraction']:.6%}"
        )
        print(f"  Body overlap: {body_overlap:,}")
        print(f"  Outside envelope: {outside_count:,}")
        print(
            f"  3D components: "
            f"{summary.get('component_count_26', 0):,}"
        )
        print(f"  Pancreas overlap: {pancreas_overlap}")
        print(f"  Tumour overlap: {tumour_overlap}")

        return {
            "summary": summary,
            "value_records": value_records,
            "component_records": (
                component_result["component_records"]
            ),
            "slice_records": slice_records,
        }

    except Exception as exc:

        print(
            f"  ERROR: {type(exc).__name__}: {exc}"
        )

        return {
            "error": {
                "case_id": case_id,
                "cohort": cohort,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        }


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 72)
    print("SCRIPT 62 - TARGETED EXTREME-VALUE INVESTIGATION")
    print("=" * 72)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    columns = {
        "case_id": find_column(
            manifest,
            [
                "patient_id",
                "case_id",
                "subject_id",
                "PatientID",
            ]
        ),
        "cohort": find_column(
            manifest,
            ["cohort", "dataset", "source"]
        ),
        "ct_path": find_column(
            manifest,
            [
                "ct_path",
                "image_path",
                "ct_nifti_path",
                "volume_path",
            ]
        ),
        "pancreas_path": find_column(
            manifest,
            [
                "pancreas_mask_path",
                "pancreas_path",
                "pancreas_nifti_path",
            ],
            required=False
        ),
        "tumour_path": find_column(
            manifest,
            [
                "tumour_mask_path",
                "tumor_mask_path",
                "tumour_path",
                "tumor_path",
                "tumour_nifti_path",
                "tumor_nifti_path",
            ],
            required=False
        ),
    }

    print(f"\nManifest rows: {len(manifest)}")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nResolved columns:")
    for name, column in columns.items():
        print(f"  {name}: {column}")

    # --------------------------------------------------------
    # Select all NIfTI records.
    # The script identifies the flagged cases itself.
    # --------------------------------------------------------

    selected_rows = []

    for _, row in manifest.iterrows():

        ct_path = safe_path(row[columns["ct_path"]])

        if is_nifti(ct_path) and ct_path.exists():
            selected_rows.append(row)

    print(
        f"\nExisting NIfTI CT cases selected: "
        f"{len(selected_rows)}"
    )

    summaries = []
    all_values = []
    all_components = []
    all_slices = []
    errors = []

    for row in selected_rows:

        result = process_case(
            row,
            columns
        )

        if result is None:
            continue

        if "error" in result:
            errors.append(result["error"])
            continue

        summaries.append(result["summary"])

        all_values.extend(
            result["value_records"]
        )

        all_components.extend(
            result["component_records"]
        )

        all_slices.extend(
            result["slice_records"]
        )

    # --------------------------------------------------------
    # Create combined dataframes
    # --------------------------------------------------------

    summary_df = pd.DataFrame(summaries)
    values_df = pd.DataFrame(all_values)
    components_df = pd.DataFrame(all_components)
    slices_df = pd.DataFrame(all_slices)

    # Sort flagged cases by priority and body overlap.
    if not summary_df.empty:

        summary_df["priority_sort"] = (
            ~summary_df["priority_case"].astype(bool)
        )

        summary_df = summary_df.sort_values(
            [
                "priority_sort",
                "body_envelope_overlap_voxels",
                "extreme_voxels",
            ],
            ascending=[True, False, False]
        ).drop(columns=["priority_sort"])

    # --------------------------------------------------------
    # Save combined results
    # --------------------------------------------------------

    summary_df.to_csv(
        OUTPUT_DIR / "script62_case_level_summary.csv",
        index=False
    )

    values_df.to_csv(
        OUTPUT_DIR / "script62_exact_value_distribution.csv",
        index=False
    )

    components_df.to_csv(
        OUTPUT_DIR / "script62_top_components.csv",
        index=False
    )

    slices_df.to_csv(
        OUTPUT_DIR / "script62_all_slice_analysis.csv",
        index=False
    )

    pd.DataFrame(errors).to_csv(
        OUTPUT_DIR / "script62_processing_errors.csv",
        index=False
    )

    # --------------------------------------------------------
    # Priority case summary
    # --------------------------------------------------------

    if not summary_df.empty:

        priority_df = summary_df[
            summary_df["case_id"].isin(PRIORITY_CASES)
        ]

        priority_df.to_csv(
            OUTPUT_DIR / "script62_priority_case_summary.csv",
            index=False
        )

    # --------------------------------------------------------
    # Cohort summary
    # --------------------------------------------------------

    if not summary_df.empty:

        cohort_summary = (
            summary_df
            .groupby("cohort", dropna=False)
            .agg(
                flagged_cases=("case_id", "count"),
                total_extreme_voxels=("extreme_voxels", "sum"),
                total_body_overlap=(
                    "body_envelope_overlap_voxels",
                    "sum"
                ),
                total_outside_envelope=(
                    "outside_body_envelope_voxels",
                    "sum"
                ),
                total_pancreas_overlap=(
                    "pancreas_overlap_voxels",
                    lambda x: x.sum(min_count=1)
                ),
                total_tumour_overlap=(
                    "tumour_overlap_voxels",
                    lambda x: x.sum(min_count=1)
                ),
                mean_extreme_fraction=(
                    "extreme_fraction",
                    "mean"
                ),
            )
            .reset_index()
        )

        cohort_summary.to_csv(
            OUTPUT_DIR / "script62_cohort_summary.csv",
            index=False
        )

    # --------------------------------------------------------
    # Audit report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR / "script62_audit_report.txt"
    )

    flagged_count = len(summary_df)
    error_count = len(errors)

    priority_found = (
        summary_df["case_id"].tolist()
        if not summary_df.empty
        else []
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SCRIPT 62 - TARGETED EXTREME-VALUE INVESTIGATION\n"
        )

        file.write("=" * 72 + "\n\n")

        file.write(f"Manifest: {MANIFEST_PATH}\n")
        file.write(f"Output: {OUTPUT_DIR}\n\n")

        file.write(
            f"Existing NIfTI cases selected: "
            f"{len(selected_rows)}\n"
        )

        file.write(
            f"Cases containing values below "
            f"{EXTREME_THRESHOLD}: {flagged_count}\n"
        )

        file.write(
            f"Processing errors: {error_count}\n\n"
        )

        file.write("PRIORITY CASES\n")
        file.write("-" * 72 + "\n")

        for case_id in PRIORITY_CASES:

            status = (
                "FOUND"
                if case_id in priority_found
                else "NOT FOUND / NO EXTREME VALUES / ERROR"
            )

            file.write(
                f"{case_id}: {status}\n"
            )

        file.write("\nMETHOD\n")
        file.write("-" * 72 + "\n")

        file.write(
            "1. Extreme values are finite CT values below -1024.\n"
        )

        file.write(
            "2. Body envelope follows the Script 60A/61 "
            "slice-based heuristic.\n"
        )

        file.write(
            "3. Extreme connected components use 26-connectivity.\n"
        )

        file.write(
            "4. Distance calculations are 2D in-plane pixel "
            "distances to the estimated envelope boundary.\n"
        )

        file.write(
            "5. Pancreas and tumour overlaps are calculated "
            "only when mask shape and affine checks pass.\n"
        )

        file.write(
            "6. Detailed geometry is exported for the 100 largest "
            "components per case. Component counts and aggregate "
            "overlaps include all components.\n"
        )

        file.write(
            "7. The body envelope is a heuristic and may include "
            "internal gas, support structures, or other regions.\n"
        )

        file.write(
            "8. Distances and overlap results are not clinical "
            "validation of anatomy.\n"
        )

        file.write(
            "9. No source images or masks were modified.\n"
        )

        file.write(
            "10. No clipping, normalization, replacement, or "
            "patient exclusion was performed.\n"
        )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("SCRIPT 62 COMPLETED")
    print("=" * 72)

    print(f"Flagged cases: {flagged_count}")
    print(f"Processing errors: {error_count}")

    if not summary_df.empty:

        print("\nPriority cases:")

        print(
            summary_df[
                summary_df["case_id"].isin(PRIORITY_CASES)
            ][
                [
                    "case_id",
                    "extreme_voxels",
                    "body_envelope_overlap_voxels",
                    "component_count_26",
                ]
            ].to_string(index=False)
        )

    print("\nMain output files:")
    print("  script62_case_level_summary.csv")
    print("  script62_priority_case_summary.csv")
    print("  script62_cohort_summary.csv")
    print("  script62_exact_value_distribution.csv")
    print("  script62_top_components.csv")
    print("  script62_all_slice_analysis.csv")
    print("  script62_processing_errors.csv")
    print("  script62_audit_report.txt")

    print("\nPer-case folders contain:")
    print("  exact_extreme_value_distribution.csv")
    print("  largest_100_components.csv")
    print("  slice_level_analysis.csv")
    print("  body_envelope_slice_quality.csv")

    print("\nIMPORTANT:")
    print(
        "Do not interpret body-envelope overlap as proof "
        "of internal tissue contamination."
    )

    print(
        "Do not clip, replace, normalize, or exclude cases "
        "based on this audit alone."
    )


if __name__ == "__main__":
    main()
