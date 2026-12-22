
"""
SCRIPT 60 - EXTREME VALUE AND VALID-FIELD QUANTIFICATION AUDIT

Purpose:
    Quantify extreme CT values (< -1024) across all 91 NIfTI cases.
    Assess their spatial distribution, boundary connectivity, and
    overlap with body, pancreas, and tumour masks.

Inputs:
    Script 53 preprocessing manifest.
    Original NIfTI CT volumes and segmentation masks.

Outputs:
    results/preprocessing/script60_extreme_value_quantification/

IMPORTANT:
    Read-only audit. No source images or masks are modified.
    The body threshold is an operational audit heuristic, not
    a clinically validated body segmentation.
"""

from pathlib import Path
import json
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

warnings.filterwarnings("ignore", category=RuntimeWarning)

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
    / "script60_extreme_value_quantification"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTREME_THRESHOLD = -1024.0
BODY_THRESHOLD = -500.0

# 26-connectivity in 3D for extreme-value components.
CONNECTIVITY_3D = np.ones((3, 3, 3), dtype=np.uint8)

# Six faces of the 3D array define array-boundary contact.
def boundary_mask(shape):
    mask = np.zeros(shape, dtype=bool)
    mask[0, :, :] = True
    mask[-1, :, :] = True
    mask[:, 0, :] = True
    mask[:, -1, :] = True
    mask[:, :, 0] = True
    mask[:, :, -1] = True
    return mask


def normalize_column_name(name):
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_column(df, candidates, description, required=True):
    normalized = {
        normalize_column_name(col): col
        for col in df.columns
    }

    for candidate in candidates:
        key = normalize_column_name(candidate)
        if key in normalized:
            return normalized[key]

    # Flexible fallback: match distinctive tokens.
    for col in df.columns:
        key = normalize_column_name(col)
        if any(token in key for token in candidates):
            return col

    if required:
        raise ValueError(
            f"Could not identify {description} column.\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def load_nifti(path):
    path = Path(str(path))

    if not path.is_absolute():
        path = BASE_DIR / path

    if not path.exists():
        raise FileNotFoundError(path)

    image = nib.load(str(path))
    data = np.asarray(image.dataobj)

    if data.ndim != 3:
        raise ValueError(
            f"Expected 3D NIfTI, got shape {data.shape}: {path}"
        )

    return data, image


def safe_fraction(numerator, denominator):
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def get_mask_path(row, column):
    if column is None:
        return None

    value = row[column]

    if pd.isna(value) or str(value).strip() == "":
        return None

    return str(value)


def analyse_case(row, columns):
    case_id = str(row[columns["case_id"]])
    cohort = str(row[columns["cohort"]])
    ct_path = str(row[columns["ct"]])

    print(f"\nAnalysing {case_id} | {cohort}")

    ct, ct_img = load_nifti(ct_path)
    finite = np.isfinite(ct)

    if not finite.any():
        raise ValueError("CT volume contains no finite voxels.")

    # Masks
    pancreas_path = get_mask_path(
        row, columns["pancreas"]
    )
    tumour_path = get_mask_path(
        row, columns["tumour"]
    )

    pancreas = None
    tumour = None

    if pancreas_path:
        pancreas, _ = load_nifti(pancreas_path)
        if pancreas.shape != ct.shape:
            raise ValueError("Pancreas mask shape mismatch.")

        pancreas = pancreas > 0

    if tumour_path:
        tumour, _ = load_nifti(tumour_path)
        if tumour.shape != ct.shape:
            raise ValueError("Tumour mask shape mismatch.")

        tumour = tumour > 0

    extreme = finite & (ct < EXTREME_THRESHOLD)
    extreme_count = int(extreme.sum())
    finite_count = int(finite.sum())

    # Exact-value counts.
    unique_values, unique_counts = np.unique(
        ct[extreme], return_counts=True
    ) if extreme_count else (np.array([]), np.array([]))

    exact_counts = {
        str(float(value)): int(count)
        for value, count in zip(unique_values, unique_counts)
    }

    count_minus_3024 = int(np.count_nonzero(ct == -3024))
    count_minus_2048 = int(np.count_nonzero(ct == -2048))

    # Operational body heuristic:
    # voxels greater than -500 are treated as body-like.
    # This is not a validated body segmentation.
    body = finite & (ct > BODY_THRESHOLD)
    body_count = int(body.sum())

    extreme_inside_body = int(np.count_nonzero(extreme & body))
    extreme_outside_body = int(np.count_nonzero(extreme & ~body))

    # Anatomical annotation overlap.
    pancreas_count = int(pancreas.sum()) if pancreas is not None else 0
    tumour_count = int(tumour.sum()) if tumour is not None else 0

    extreme_pancreas_overlap = (
        int(np.count_nonzero(extreme & pancreas))
        if pancreas is not None else None
    )

    extreme_tumour_overlap = (
        int(np.count_nonzero(extreme & tumour))
        if tumour is not None else None
    )

    # Array-boundary analysis.
    boundary = boundary_mask(ct.shape)
    extreme_boundary_voxels = int(
        np.count_nonzero(extreme & boundary)
    )

    # 3D connected components of extreme voxels.
    labels, component_count = ndimage.label(
        extreme,
        structure=CONNECTIVITY_3D
    )

    if component_count > 0:
        component_sizes = np.bincount(labels.ravel())[1:]
        largest_component = int(component_sizes.max())
        median_component = float(np.median(component_sizes))

        boundary_labels = np.unique(labels[boundary & extreme])
        boundary_labels = boundary_labels[boundary_labels > 0]

        boundary_component_sizes = (
            component_sizes[boundary_labels - 1]
            if len(boundary_labels) else np.array([], dtype=np.int64)
        )

        boundary_component_count = int(len(boundary_labels))
        boundary_component_voxels = int(
            boundary_component_sizes.sum()
        )
    else:
        largest_component = 0
        median_component = 0.0
        boundary_component_count = 0
        boundary_component_voxels = 0

    # Per-slice distribution.
    slice_records = []

    for z in range(ct.shape[2]):
        slice_extreme = extreme[:, :, z]
        slice_body = body[:, :, z]

        slice_extreme_count = int(slice_extreme.sum())
        slice_boundary = boundary[:, :, z]

        slice_records.append({
            "case_id": case_id,
            "cohort": cohort,
            "slice_index": z,
            "extreme_voxels": slice_extreme_count,
            "extreme_fraction_of_slice": safe_fraction(
                slice_extreme_count,
                int(finite[:, :, z].sum())
            ),
            "extreme_inside_body": int(
                np.count_nonzero(slice_extreme & slice_body)
            ),
            "extreme_at_array_boundary": int(
                np.count_nonzero(slice_extreme & slice_boundary)
            ),
        })

    # Intensity distribution.
    finite_values = ct[finite]
    p01, p05, p50, p95, p99 = np.percentile(
        finite_values, [1, 5, 50, 95, 99]
    )

    record = {
        "case_id": case_id,
        "cohort": cohort,
        "ct_path": ct_path,
        "shape": str(ct.shape),
        "finite_voxels": finite_count,
        "extreme_voxels_below_minus1024": extreme_count,
        "extreme_fraction": safe_fraction(
            extreme_count, finite_count
        ),
        "exact_minus3024_voxels": count_minus_3024,
        "exact_minus2048_voxels": count_minus_2048,
        "extreme_unique_value_count": int(len(unique_values)),
        "extreme_values_counts_json": json.dumps(exact_counts),
        "body_heuristic_voxels_gt_minus500": body_count,
        "extreme_inside_body_heuristic": extreme_inside_body,
        "extreme_outside_body_heuristic": extreme_outside_body,
        "extreme_inside_body_fraction": safe_fraction(
            extreme_inside_body, extreme_count
        ),
        "extreme_at_array_boundary": extreme_boundary_voxels,
        "extreme_array_boundary_fraction": safe_fraction(
            extreme_boundary_voxels, extreme_count
        ),
        "extreme_component_count_26connectivity": int(
            component_count
        ),
        "largest_extreme_component_voxels": largest_component,
        "largest_component_fraction_of_extreme": safe_fraction(
            largest_component, extreme_count
        ),
        "median_component_voxels": median_component,
        "boundary_touching_component_count": (
            boundary_component_count
        ),
        "voxels_in_boundary_touching_components": (
            boundary_component_voxels
        ),
        "boundary_component_voxel_fraction": safe_fraction(
            boundary_component_voxels, extreme_count
        ),
        "pancreas_mask_voxels": pancreas_count,
        "tumour_mask_voxels": tumour_count,
        "extreme_pancreas_overlap_voxels": (
            extreme_pancreas_overlap
        ),
        "extreme_tumour_overlap_voxels": (
            extreme_tumour_overlap
        ),
        "p01": float(p01),
        "p05": float(p05),
        "median": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "minimum": float(finite_values.min()),
        "maximum": float(finite_values.max()),
        "audit_status": "PASS",
        "review_reason": "",
    }

    # REVIEW flags are audit prompts, not exclusions.
    reasons = []

    if extreme_count > 0 and extreme_inside_body > 0:
        reasons.append("extreme_values_inside_body_heuristic")

    if extreme_count > 0 and extreme_pancreas_overlap not in (0, None):
        reasons.append("extreme_values_overlap_pancreas_mask")

    if extreme_count > 0 and extreme_tumour_overlap not in (0, None):
        reasons.append("extreme_values_overlap_tumour_mask")

    if extreme_count > 0 and boundary_component_count == 0:
        reasons.append("extreme_components_do_not_touch_array_boundary")

    if reasons:
        record["audit_status"] = "REVIEW"
        record["review_reason"] = ";".join(reasons)

    print(
        f"  Shape: {ct.shape} | Extreme: {extreme_count:,} "
        f"({record['extreme_fraction']:.4%})"
    )
    print(
        f"  Inside body heuristic: {extreme_inside_body:,} | "
        f"Boundary voxels: {extreme_boundary_voxels:,}"
    )
    print(
        f"  Components: {component_count:,} | "
        f"Boundary-touching components: {boundary_component_count:,}"
    )
    print(f"  Status: {record['audit_status']}")

    return record, slice_records


def main():
    print("=" * 75)
    print("SCRIPT 60 - EXTREME VALUE QUANTIFICATION AUDIT")
    print("=" * 75)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    print(f"\nManifest rows: {len(manifest)}")
    print(f"Manifest columns: {list(manifest.columns)}")

    # Resolve manifest fields.
    columns = {
        "case_id": find_column(
            manifest,
            ["case_id", "patient_id", "subject_id", "case"],
            "case ID"
        ),
        "cohort": find_column(
            manifest,
            ["cohort", "dataset", "source", "dataset_name"],
            "cohort"
        ),
        "ct": find_column(
            manifest,
            ["ct_path", "image_path", "volume_path", "nifti_path",
             "ct_file", "image_file"],
            "CT volume"
        ),
        "pancreas": find_column(
            manifest,
            ["pancreas_mask_path", "pancreas_path",
             "pancreas_mask", "pancreas_file"],
            "pancreas mask",
            required=False
        ),
        "tumour": find_column(
            manifest,
            ["tumour_mask_path", "tumor_mask_path",
             "tumour_path", "tumor_path",
             "tumour_mask", "tumor_mask"],
            "tumour mask",
            required=False
        ),
    }

    print("\nResolved columns:")
    for key, value in columns.items():
        print(f"  {key}: {value}")

    records = []
    all_slice_records = []
    errors = []

    for _, row in manifest.iterrows():
        case_id = str(row[columns["case_id"]])

        try:
            record, slice_records = analyse_case(row, columns)
            records.append(record)
            all_slice_records.extend(slice_records)

        except Exception as exc:
            print(f"\nERROR: {case_id}: {exc}")
            errors.append({
                "case_id": case_id,
                "error": str(exc)
            })

    case_df = pd.DataFrame(records)
    slice_df = pd.DataFrame(all_slice_records)
    error_df = pd.DataFrame(errors)

    # Distribution table by case and exact extreme value.
    distribution_records = []

    for _, row in case_df.iterrows():
        counts = json.loads(row["extreme_values_counts_json"])

        for value, count in counts.items():
            distribution_records.append({
                "case_id": row["case_id"],
                "cohort": row["cohort"],
                "exact_value": value,
                "voxel_count": count,
                "extreme_voxels_total": (
                    row["extreme_voxels_below_minus1024"]
                ),
            })

    distribution_df = pd.DataFrame(distribution_records)

    # Cohort-level summary.
    cohort_records = []

    if not case_df.empty:
        for cohort, group in case_df.groupby("cohort"):
            total_finite = int(group["finite_voxels"].sum())
            total_extreme = int(
                group["extreme_voxels_below_minus1024"].sum()
            )

            cohort_records.append({
                "cohort": cohort,
                "case_count": len(group),
                "total_finite_voxels": total_finite,
                "total_extreme_voxels": total_extreme,
                "pooled_extreme_fraction": safe_fraction(
                    total_extreme, total_finite
                ),
                "median_case_extreme_fraction": float(
                    group["extreme_fraction"].median()
                ),
                "cases_with_extreme_values": int(
                    (group["extreme_voxels_below_minus1024"] > 0).sum()
                ),
                "cases_with_body_extreme_values": int(
                    (group["extreme_inside_body_heuristic"] > 0).sum()
                ),
                "cases_with_pancreas_overlap": int(
                    (
                        group["extreme_pancreas_overlap_voxels"].fillna(0)
                        > 0
                    ).sum()
                ),
                "cases_with_tumour_overlap": int(
                    (
                        group["extreme_tumour_overlap_voxels"].fillna(0)
                        > 0
                    ).sum()
                ),
                "review_cases": int(
                    (group["audit_status"] == "REVIEW").sum()
                ),
            })

    cohort_df = pd.DataFrame(cohort_records)

    # Save outputs.
    case_path = OUTPUT_DIR / "case_level_valid_field_summary.csv"
    distribution_path = OUTPUT_DIR / "extreme_value_distribution.csv"
    boundary_path = OUTPUT_DIR / "boundary_connectivity_summary.csv"
    cohort_path = OUTPUT_DIR / "cohort_level_extreme_value_summary.csv"
    slice_path = OUTPUT_DIR / "per_slice_extreme_value_summary.csv"
    error_path = OUTPUT_DIR / "processing_errors.csv"

    case_df.to_csv(case_path, index=False)
    distribution_df.to_csv(distribution_path, index=False)

    boundary_columns = [
        "case_id",
        "cohort",
        "extreme_voxels_below_minus1024",
        "extreme_at_array_boundary",
        "extreme_array_boundary_fraction",
        "extreme_component_count_26connectivity",
        "largest_extreme_component_voxels",
        "largest_component_fraction_of_extreme",
        "boundary_touching_component_count",
        "voxels_in_boundary_touching_components",
        "boundary_component_voxel_fraction",
        "audit_status",
        "review_reason",
    ]

    case_df[boundary_columns].to_csv(
        boundary_path, index=False
    )
    cohort_df.to_csv(cohort_path, index=False)
    slice_df.to_csv(slice_path, index=False)
    error_df.to_csv(error_path, index=False)

    # Text report.
    report_path = OUTPUT_DIR / "script60_audit_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("SCRIPT 60 - EXTREME VALUE QUANTIFICATION AUDIT\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Manifest: {MANIFEST_PATH}\n")
        f.write(f"Cases in manifest: {len(manifest)}\n")
        f.write(f"Cases processed: {len(case_df)}\n")
        f.write(f"Processing errors: {len(error_df)}\n")
        f.write(
            f"PASS cases: {int((case_df['audit_status'] == 'PASS').sum()) if not case_df.empty else 0}\n"
        )
        f.write(
            f"REVIEW cases: {int((case_df['audit_status'] == 'REVIEW').sum()) if not case_df.empty else 0}\n\n"
        )

        f.write("COHORT SUMMARY\n")
        f.write("-" * 65 + "\n")
        if not cohort_df.empty:
            f.write(cohort_df.to_string(index=False))
        else:
            f.write("No cohort summary available.")

        f.write("\n\nINTERPRETATION LIMITATIONS\n")
        f.write("-" * 65 + "\n")
        f.write(
            "1. Values below -1024 are flagged for audit; they are not "
            "automatically classified as padding.\n"
        )
        f.write(
            "2. The body heuristic (CT > -500) is not a validated "
            "body segmentation.\n"
        )
        f.write(
            "3. Array-boundary contact does not prove padding.\n"
        )
        f.write(
            "4. Connected components describe voxel connectivity, "
            "not acquisition provenance.\n"
        )
        f.write(
            "5. No source CT volume or segmentation mask was modified.\n"
        )

    print("\n" + "=" * 75)
    print("SCRIPT 60 COMPLETE")
    print("=" * 75)
    print(f"Cases processed: {len(case_df)}")
    print(f"Processing errors: {len(error_df)}")

    if not case_df.empty:
        print(
            "PASS:",
            int((case_df["audit_status"] == "PASS").sum())
        )
        print(
            "REVIEW:",
            int((case_df["audit_status"] == "REVIEW").sum())
        )

    print(f"\nOutput directory:\n{OUTPUT_DIR}")
    print("\nGenerated files:")
    for path in [
        case_path,
        distribution_path,
        boundary_path,
        cohort_path,
        slice_path,
        error_path,
        report_path,
    ]:
        print(f"  {path.name}")

    print("\nNo source images or masks were modified.")


if __name__ == "__main__":
    main()
