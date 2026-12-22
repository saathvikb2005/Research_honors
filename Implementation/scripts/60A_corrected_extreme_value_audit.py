
"""
SCRIPT 60A - CORRECTED EXTREME VALUE AND BODY-ENVELOPE AUDIT

Cohorts:
    CPTAC-PDA: 42 NIfTI cases
    MSD:       49 NIfTI cases
    TCIA:      80 DICOM cases (explicitly skipped)

Purpose:
    1. Quantify CT values below -1024.
    2. Independently estimate a 2D body envelope.
    3. Measure extreme-value overlap with that envelope.
    4. Measure pancreas/tumour mask overlap.
    5. Distinguish actual array-boundary voxels from
       complete boundary-connected components.
    6. Generate case-level and cohort-level audit reports.

IMPORTANT:
    Read-only audit.
    No source CT volumes or masks are modified.

Body-envelope method:
    CT > -700
    Largest 2D connected component
    Morphological closing
    Hole filling

This is an operational heuristic, not a validated
clinical body segmentation.
"""

from pathlib import Path
import json
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

warnings.filterwarnings("ignore", category=RuntimeWarning)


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
    / "script60A_corrected_extreme_value_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTREME_THRESHOLD = -1024.0
BODY_THRESHOLD = -700.0

CLOSING_RADIUS = 5

CONNECTIVITY_2D = np.ones((3, 3), dtype=np.uint8)
CONNECTIVITY_3D = np.ones((3, 3, 3), dtype=np.uint8)


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def normalize_name(name):
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_column(df, candidates, description, required=True):
    normalized = {
        normalize_name(col): col
        for col in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in normalized:
            return normalized[key]

    if required:
        raise ValueError(
            f"Cannot identify {description} column.\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def resolve_path(value):
    if value is None or pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() in {"nan", "none"}:
        return None

    path = Path(value)

    if not path.is_absolute():
        path = BASE_DIR / path

    return path


def load_nifti(path):
    if path is None:
        raise FileNotFoundError("NIfTI path is missing.")

    if not path.exists():
        raise FileNotFoundError(str(path))

    image = nib.load(str(path))
    data = np.asarray(image.dataobj)

    if data.ndim != 3:
        raise ValueError(
            f"Expected 3D volume, got shape {data.shape}"
        )

    return data, image


def safe_fraction(numerator, denominator):
    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def make_disk(radius):
    y, x = np.ogrid[
        -radius:radius + 1,
        -radius:radius + 1
    ]

    return (x * x + y * y) <= radius * radius


def make_array_boundary(shape):
    boundary = np.zeros(shape, dtype=bool)

    boundary[0, :, :] = True
    boundary[-1, :, :] = True

    boundary[:, 0, :] = True
    boundary[:, -1, :] = True

    boundary[:, :, 0] = True
    boundary[:, :, -1] = True

    return boundary


# ============================================================
# 3. BODY-ENVELOPE ESTIMATION
# ============================================================

def largest_component_2d(binary):
    labels, count = ndimage.label(
        binary,
        structure=CONNECTIVITY_2D
    )

    if count == 0:
        return np.zeros(binary.shape, dtype=bool)

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0

    largest_label = int(np.argmax(sizes))

    return labels == largest_label


def estimate_body_envelope(ct):
    """
    Independently estimate a body envelope on each axial slice.

    The extreme-value mask is NOT used to construct this envelope.

    Returns:
        body_envelope: Boolean 3D array.
        slice_quality: Per-slice quality measurements.
    """

    envelope = np.zeros(ct.shape, dtype=bool)

    structure = make_disk(CLOSING_RADIUS)

    slice_quality = []

    for z in range(ct.shape[2]):

        slice_ct = ct[:, :, z]
        finite = np.isfinite(slice_ct)

        # Independent threshold.
        candidate = finite & (slice_ct > BODY_THRESHOLD)

        largest = largest_component_2d(candidate)

        if largest.any():

            closed = ndimage.binary_closing(
                largest,
                structure=structure
            )

            filled = ndimage.binary_fill_holes(closed)

            envelope[:, :, z] = filled

        envelope_count = int(envelope[:, :, z].sum())

        slice_quality.append({
            "slice_index": z,
            "threshold_candidate_voxels": int(candidate.sum()),
            "largest_component_voxels": int(largest.sum()),
            "body_envelope_voxels": envelope_count,
            "body_envelope_available": envelope_count > 0
        })

    return envelope, slice_quality


# ============================================================
# 4. CASE ANALYSIS
# ============================================================

def analyse_case(row, columns):

    case_id = str(row[columns["case_id"]])
    cohort = str(row[columns["cohort"]])

    ct_path = resolve_path(row[columns["ct"]])

    print(f"\nAnalysing {case_id} | {cohort}")

    ct, _ = load_nifti(ct_path)

    finite = np.isfinite(ct)

    if not finite.any():
        raise ValueError("No finite CT voxels.")

    finite_count = int(finite.sum())

    # --------------------------------------------------------
    # Extreme-value mask
    # --------------------------------------------------------

    extreme = finite & (ct < EXTREME_THRESHOLD)

    extreme_count = int(extreme.sum())

    values, counts = (
        np.unique(ct[extreme], return_counts=True)
        if extreme_count
        else (np.array([]), np.array([], dtype=int))
    )

    exact_value_counts = {
        str(float(value)): int(count)
        for value, count in zip(values, counts)
    }

    minus_3024 = int(np.count_nonzero(ct == -3024))
    minus_2048 = int(np.count_nonzero(ct == -2048))

    # --------------------------------------------------------
    # Independent body envelope
    # --------------------------------------------------------

    body_envelope, body_slice_quality = (
        estimate_body_envelope(ct)
    )

    body_envelope_count = int(body_envelope.sum())

    extreme_inside_envelope = int(
        np.count_nonzero(extreme & body_envelope)
    )

    extreme_outside_envelope = int(
        np.count_nonzero(extreme & ~body_envelope)
    )

    # --------------------------------------------------------
    # Annotation overlap
    # --------------------------------------------------------

    pancreas_overlap = None
    tumour_overlap = None

    pancreas_voxels = None
    tumour_voxels = None

    pancreas_path = (
        resolve_path(row[columns["pancreas"]])
        if columns["pancreas"] else None
    )

    tumour_path = (
        resolve_path(row[columns["tumour"]])
        if columns["tumour"] else None
    )

    if pancreas_path is not None:

        pancreas, _ = load_nifti(pancreas_path)

        if pancreas.shape != ct.shape:
            raise ValueError("Pancreas mask shape mismatch.")

        pancreas = pancreas > 0
        pancreas_voxels = int(pancreas.sum())

        pancreas_overlap = int(
            np.count_nonzero(extreme & pancreas)
        )

    if tumour_path is not None:

        tumour, _ = load_nifti(tumour_path)

        if tumour.shape != ct.shape:
            raise ValueError("Tumour mask shape mismatch.")

        tumour = tumour > 0
        tumour_voxels = int(tumour.sum())

        tumour_overlap = int(
            np.count_nonzero(extreme & tumour)
        )

    # --------------------------------------------------------
    # Actual array-boundary voxels
    # --------------------------------------------------------

    boundary = make_array_boundary(ct.shape)

    actual_boundary_extreme = int(
        np.count_nonzero(extreme & boundary)
    )

    # --------------------------------------------------------
    # 3D connected components
    # --------------------------------------------------------

    labels, component_count = ndimage.label(
        extreme,
        structure=CONNECTIVITY_3D
    )

    if component_count > 0:

        component_sizes = np.bincount(
            labels.ravel()
        )[1:]

        largest_component = int(component_sizes.max())

        median_component = float(
            np.median(component_sizes)
        )

        boundary_labels = np.unique(
            labels[boundary & extreme]
        )

        boundary_labels = boundary_labels[
            boundary_labels > 0
        ]

        boundary_component_count = int(
            len(boundary_labels)
        )

        voxels_in_boundary_components = int(
            component_sizes[boundary_labels - 1].sum()
        )

    else:

        largest_component = 0
        median_component = 0.0
        boundary_component_count = 0
        voxels_in_boundary_components = 0

    # --------------------------------------------------------
    # Intensity percentiles
    # --------------------------------------------------------

    finite_values = ct[finite]

    p01, p05, p50, p95, p99 = np.percentile(
        finite_values,
        [1, 5, 50, 95, 99]
    )

    # --------------------------------------------------------
    # Per-slice summary
    # --------------------------------------------------------

    slice_records = []

    for z in range(ct.shape[2]):

        slice_extreme = extreme[:, :, z]
        slice_body = body_envelope[:, :, z]
        slice_boundary = boundary[:, :, z]

        extreme_slice_count = int(slice_extreme.sum())

        slice_records.append({
            "case_id": case_id,
            "cohort": cohort,
            "slice_index": z,

            "extreme_voxels": extreme_slice_count,

            "extreme_fraction_of_slice": safe_fraction(
                extreme_slice_count,
                int(finite[:, :, z].sum())
            ),

            "extreme_inside_body_envelope": int(
                np.count_nonzero(
                    slice_extreme & slice_body
                )
            ),

            "extreme_outside_body_envelope": int(
                np.count_nonzero(
                    slice_extreme & ~slice_body
                )
            ),

            "extreme_at_actual_array_boundary": int(
                np.count_nonzero(
                    slice_extreme & slice_boundary
                )
            ),

            "body_envelope_voxels": int(
                slice_body.sum()
            )
        })

    # --------------------------------------------------------
    # Review flags
    # --------------------------------------------------------

    reasons = []

    if extreme_count > 0:
        reasons.append("extreme_values_present")

    if extreme_inside_envelope > 0:
        reasons.append(
            "extreme_values_inside_body_envelope"
        )

    if pancreas_overlap not in (None, 0):
        reasons.append(
            "extreme_values_overlap_pancreas_mask"
        )

    if tumour_overlap not in (None, 0):
        reasons.append(
            "extreme_values_overlap_tumour_mask"
        )

    empty_body_slices = sum(
        not item["body_envelope_available"]
        for item in body_slice_quality
    )

    if empty_body_slices > 0:
        reasons.append(
            "body_envelope_missing_on_some_slices"
        )

    # Conservative classification:
    # A case with any extreme values is REVIEW.
    if extreme_count > 0 or empty_body_slices > 0:
        status = "REVIEW"
    else:
        status = "PASS"

    # --------------------------------------------------------
    # Case-level output
    # --------------------------------------------------------

    record = {
        "case_id": case_id,
        "cohort": cohort,
        "ct_path": str(ct_path),
        "shape": str(ct.shape),

        "finite_voxels": finite_count,

        "extreme_voxels_below_minus1024": extreme_count,

        "extreme_fraction": safe_fraction(
            extreme_count,
            finite_count
        ),

        "exact_minus3024_voxels": minus_3024,
        "exact_minus2048_voxels": minus_2048,

        "extreme_unique_value_count": int(len(values)),

        "extreme_value_counts_json": json.dumps(
            exact_value_counts
        ),

        "body_envelope_voxels": body_envelope_count,

        "body_envelope_fraction": safe_fraction(
            body_envelope_count,
            finite_count
        ),

        "extreme_inside_body_envelope": (
            extreme_inside_envelope
        ),

        "extreme_outside_body_envelope": (
            extreme_outside_envelope
        ),

        "extreme_inside_envelope_fraction": safe_fraction(
            extreme_inside_envelope,
            extreme_count
        ),

        "body_envelope_missing_slices": empty_body_slices,

        "actual_array_boundary_extreme_voxels": (
            actual_boundary_extreme
        ),

        "actual_boundary_fraction_of_extreme": safe_fraction(
            actual_boundary_extreme,
            extreme_count
        ),

        "extreme_component_count_26connectivity": int(
            component_count
        ),

        "largest_extreme_component_voxels": (
            largest_component
        ),

        "largest_component_fraction": safe_fraction(
            largest_component,
            extreme_count
        ),

        "median_component_voxels": median_component,

        "boundary_touching_component_count": (
            boundary_component_count
        ),

        "voxels_in_boundary_touching_components": (
            voxels_in_boundary_components
        ),

        "boundary_component_voxel_fraction": safe_fraction(
            voxels_in_boundary_components,
            extreme_count
        ),

        "pancreas_mask_voxels": pancreas_voxels,
        "tumour_mask_voxels": tumour_voxels,

        "extreme_pancreas_overlap_voxels": pancreas_overlap,
        "extreme_tumour_overlap_voxels": tumour_overlap,

        "p01": float(p01),
        "p05": float(p05),
        "median": float(p50),
        "p95": float(p95),
        "p99": float(p99),

        "minimum": float(finite_values.min()),
        "maximum": float(finite_values.max()),

        "audit_status": status,
        "review_reason": ";".join(reasons)
    }

    print(
        f"  Shape: {ct.shape}\n"
        f"  Extreme voxels: {extreme_count:,} "
        f"({record['extreme_fraction']:.4%})\n"
        f"  Body-envelope overlap: "
        f"{extreme_inside_envelope:,}\n"
        f"  Actual array-boundary voxels: "
        f"{actual_boundary_extreme:,}\n"
        f"  Components: {component_count:,}\n"
        f"  Status: {status}"
    )

    return record, slice_records, body_slice_quality


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)
    print("SCRIPT 60A - CORRECTED EXTREME VALUE AUDIT")
    print("=" * 75)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    print(f"\nManifest rows: {len(manifest)}")

    columns = {
        "case_id": find_column(
            manifest,
            ["patient_id", "case_id", "subject_id"],
            "case ID"
        ),

        "cohort": find_column(
            manifest,
            ["cohort", "dataset", "source"],
            "cohort"
        ),

        "ct": find_column(
            manifest,
            ["ct_path", "image_path", "volume_path"],
            "CT path"
        ),

        "pancreas": find_column(
            manifest,
            ["pancreas_mask_path", "pancreas_path"],
            "pancreas mask",
            required=False
        ),

        "tumour": find_column(
            manifest,
            [
                "tumor_mask_path",
                "tumour_mask_path",
                "tumor_path",
                "tumour_path"
            ],
            "tumour mask",
            required=False
        )
    }

    # --------------------------------------------------------
    # Select NIfTI cases only
    # --------------------------------------------------------

    nifti_rows = []
    skipped_rows = []

    for _, row in manifest.iterrows():

        path = resolve_path(row[columns["ct"]])

        case_id = str(row[columns["case_id"]])
        cohort = str(row[columns["cohort"]])

        if path is None:

            skipped_rows.append({
                "case_id": case_id,
                "cohort": cohort,
                "reason": "missing_ct_path"
            })

            continue

        suffixes = "".join(path.suffixes).lower()

        if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):

            nifti_rows.append(row)

        else:

            skipped_rows.append({
                "case_id": case_id,
                "cohort": cohort,
                "reason": "non_nifti_format"
            })

    print(f"NIfTI cases selected: {len(nifti_rows)}")
    print(f"Non-NIfTI/missing cases skipped: {len(skipped_rows)}")

    # --------------------------------------------------------
    # Process cases
    # --------------------------------------------------------

    records = []
    slice_records_all = []
    body_quality_all = []
    errors = []

    for row in nifti_rows:

        case_id = str(row[columns["case_id"]])

        try:

            record, slice_records, body_quality = (
                analyse_case(row, columns)
            )

            records.append(record)
            slice_records_all.extend(slice_records)

            for item in body_quality:

                item["case_id"] = case_id
                item["cohort"] = str(row[columns["cohort"]])

                body_quality_all.append(item)

        except Exception as exc:

            print(f"\nERROR: {case_id}: {exc}")

            errors.append({
                "case_id": case_id,
                "cohort": str(row[columns["cohort"]]),
                "error": str(exc)
            })

    case_df = pd.DataFrame(records)
    slice_df = pd.DataFrame(slice_records_all)
    body_quality_df = pd.DataFrame(body_quality_all)
    error_df = pd.DataFrame(errors)
    skipped_df = pd.DataFrame(skipped_rows)

    # --------------------------------------------------------
    # Exact-value distribution
    # --------------------------------------------------------

    distribution_records = []

    for _, row in case_df.iterrows():

        counts = json.loads(
            row["extreme_value_counts_json"]
        )

        for value, count in counts.items():

            distribution_records.append({
                "case_id": row["case_id"],
                "cohort": row["cohort"],
                "exact_value": value,
                "voxel_count": count,
                "case_extreme_voxels": (
                    row["extreme_voxels_below_minus1024"]
                )
            })

    distribution_df = pd.DataFrame(
        distribution_records
    )

    # --------------------------------------------------------
    # Cohort-level summary
    # --------------------------------------------------------

    cohort_records = []

    if not case_df.empty:

        for cohort, group in case_df.groupby("cohort"):

            total_finite = int(
                group["finite_voxels"].sum()
            )

            total_extreme = int(
                group["extreme_voxels_below_minus1024"].sum()
            )

            cohort_records.append({

                "cohort": cohort,

                "case_count": len(group),

                "total_finite_voxels": total_finite,

                "total_extreme_voxels": total_extreme,

                "pooled_extreme_fraction": safe_fraction(
                    total_extreme,
                    total_finite
                ),

                "median_case_extreme_fraction": float(
                    group["extreme_fraction"].median()
                ),

                "cases_with_extreme_values": int(
                    (
                        group["extreme_voxels_below_minus1024"] > 0
                    ).sum()
                ),

                "cases_with_body_envelope_overlap": int(
                    (
                        group["extreme_inside_body_envelope"] > 0
                    ).sum()
                ),

                "cases_with_pancreas_overlap": int(
                    (
                        group["extreme_pancreas_overlap_voxels"]
                        .fillna(0) > 0
                    ).sum()
                ),

                "cases_with_tumour_overlap": int(
                    (
                        group["extreme_tumour_overlap_voxels"]
                        .fillna(0) > 0
                    ).sum()
                ),

                "review_cases": int(
                    (group["audit_status"] == "REVIEW").sum()
                )
            })

    cohort_df = pd.DataFrame(cohort_records)

    # --------------------------------------------------------
    # Save CSV outputs
    # --------------------------------------------------------

    outputs = {
        "case_level_corrected_summary.csv": case_df,

        "extreme_value_distribution.csv": distribution_df,

        "per_slice_extreme_value_summary.csv": slice_df,

        "body_envelope_slice_quality.csv": body_quality_df,

        "cohort_level_summary.csv": cohort_df,

        "processing_errors.csv": error_df,

        "skipped_non_nifti_cases.csv": skipped_df
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

    # --------------------------------------------------------
    # Audit report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR / "script60A_audit_report.txt"
    )

    pass_count = (
        int((case_df["audit_status"] == "PASS").sum())
        if not case_df.empty else 0
    )

    review_count = (
        int((case_df["audit_status"] == "REVIEW").sum())
        if not case_df.empty else 0
    )

    with open(report_path, "w", encoding="utf-8") as f:

        f.write(
            "SCRIPT 60A - CORRECTED EXTREME VALUE AUDIT\n"
        )

        f.write("=" * 70 + "\n\n")

        f.write(f"Manifest rows: {len(manifest)}\n")
        f.write(f"NIfTI cases selected: {len(nifti_rows)}\n")
        f.write(f"Cases processed: {len(case_df)}\n")
        f.write(f"Processing errors: {len(error_df)}\n")
        f.write(f"Non-NIfTI cases skipped: {len(skipped_df)}\n")
        f.write(f"PASS cases: {pass_count}\n")
        f.write(f"REVIEW cases: {review_count}\n")

        f.write("\nCOHORT SUMMARY\n")
        f.write("-" * 70 + "\n")

        if not cohort_df.empty:
            f.write(cohort_df.to_string(index=False))

        f.write("\n\nMETHOD AND LIMITATIONS\n")
        f.write("-" * 70 + "\n")

        f.write(
            "1. Only NIfTI cases were analysed.\n"
            "2. Non-NIfTI cases were skipped, not counted as errors.\n"
            "3. Body envelope uses CT > -700, largest 2D component,\n"
            "   morphological closing and hole filling.\n"
            "4. The body envelope is an operational estimate, not a\n"
            "   validated clinical body segmentation.\n"
            "5. Body-envelope overlap requires visual review.\n"
            "6. Actual array-boundary voxels are distinguished from\n"
            "   all voxels in boundary-touching components.\n"
            "7. Cases containing any values below -1024 are marked REVIEW.\n"
            "8. REVIEW does not mean exclusion or data corruption.\n"
            "9. No source images or masks were modified.\n"
        )

    # --------------------------------------------------------
    # Final terminal summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SCRIPT 60A COMPLETE")
    print("=" * 75)

    print(f"NIfTI cases selected: {len(nifti_rows)}")
    print(f"Cases processed: {len(case_df)}")
    print(f"Processing errors: {len(error_df)}")
    print(f"Non-NIfTI cases skipped: {len(skipped_df)}")
    print(f"PASS: {pass_count}")
    print(f"REVIEW: {review_count}")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nGenerated files:")

    for filename in outputs:
        print(f"  {filename}")

    print("  script60A_audit_report.txt")

    print("\nNo source images or masks were modified.")


if __name__ == "__main__":
    main()
