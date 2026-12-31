
from pathlib import Path
import json
import traceback
import warnings

import numpy as np
import pandas as pd
import nibabel as nib


# ============================================================
# STEP 22Q
# FULL-COHORT HARMONIZED OUTPUT INTEGRITY AUDIT
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

OUT = (
    ROOT
    / "results"
    / "model_development"
    / "step22p_full_cohort_physical_space_harmonization"
)

RESULTS_CSV = OUT / "step22p_patient_harmonization_results.csv"

AUDIT_OUT = (
    ROOT
    / "results"
    / "model_development"
    / "step22q_full_cohort_harmonized_output_integrity_audit"
)

AUDIT_OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_SPACING = 1.8
SPACING_TOLERANCE = 0.02
AFFINE_TOLERANCE = 1e-3
INTENSITY_TOLERANCE = 1e-5

EXPECTED_PATIENTS = 122

print("=" * 75)
print("STEP 22Q - FULL COHORT HARMONIZED OUTPUT INTEGRITY AUDIT")
print("=" * 75)


# ============================================================
# HELPERS
# ============================================================

def resolve_path(value):
    if pd.isna(value) or str(value).strip() == "":
        return None

    path = Path(str(value))

    if not path.is_absolute():
        path = ROOT / path

    return path


def axis_codes(affine):
    return tuple(nib.aff2axcodes(affine))


def physical_extent(shape, affine):
    """
    Approximate physical extent using voxel dimensions.
    """
    spacing = nib.affines.voxel_sizes(affine)
    return np.asarray(shape[:3], dtype=float) * spacing


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return np.nan


# ============================================================
# LOAD PATIENT RESULTS
# ============================================================

if not RESULTS_CSV.exists():
    raise FileNotFoundError(
        f"STEP 22P results CSV not found:\n{RESULTS_CSV}"
    )

patients = pd.read_csv(RESULTS_CSV)

required_columns = [
    "patient_id",
    "cohort",
    "label",
    "ct_output",
    "mask_output",
    "metadata_output",
]

missing_columns = [
    c for c in required_columns if c not in patients.columns
]

if missing_columns:
    raise KeyError(f"Missing required CSV columns: {missing_columns}")

print(f"\nPatient records loaded: {len(patients)}")
print("\nCohort counts:")
print(patients["cohort"].value_counts(dropna=False).to_string())

if patients["patient_id"].duplicated().any():
    print("\nWARNING: Duplicate patient IDs detected.")

if len(patients) != EXPECTED_PATIENTS:
    print(
        f"\nWARNING: Expected {EXPECTED_PATIENTS} patients, "
        f"found {len(patients)}."
    )


# ============================================================
# PATIENT-LEVEL AUDIT
# ============================================================

audit_rows = []
error_rows = []

for index, row in patients.iterrows():

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])

    print(
        f"\n[{index + 1}/{len(patients)}] "
        f"{patient_id} | {cohort}"
    )

    record = {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": row["label"],
        "ct_exists": False,
        "mask_exists": False,
        "metadata_exists": False,
        "ct_load_pass": False,
        "mask_load_pass": False,
        "metadata_load_pass": False,
        "shape_match": False,
        "affine_match": False,
        "axis_ras_pass": False,
        "spacing_pass": False,
        "ct_finite_pass": False,
        "ct_range_pass": False,
        "mask_finite_pass": False,
        "mask_binary_pass": False,
        "mask_nonempty_pass": False,
        "ct_min": np.nan,
        "ct_max": np.nan,
        "ct_mean": np.nan,
        "ct_std": np.nan,
        "ct_zero_fraction": np.nan,
        "ct_unique_rounded_4dp": np.nan,
        "mask_voxels": np.nan,
        "shape": None,
        "axis_codes": None,
        "spacing_x_mm": np.nan,
        "spacing_y_mm": np.nan,
        "spacing_z_mm": np.nan,
        "physical_extent_x_mm": np.nan,
        "physical_extent_y_mm": np.nan,
        "physical_extent_z_mm": np.nan,
        "centroid_shift_mm_from_step22p": safe_float(
            row.get("centroid_shift_mm", np.nan)
        ),
        "status": "FAIL",
        "failure_reason": "",
    }

    try:
        ct_path = resolve_path(row["ct_output"])
        mask_path = resolve_path(row["mask_output"])
        metadata_path = resolve_path(row["metadata_output"])

        record["ct_exists"] = bool(ct_path and ct_path.exists())
        record["mask_exists"] = bool(mask_path and mask_path.exists())
        record["metadata_exists"] = bool(
            metadata_path and metadata_path.exists()
        )

        if not record["ct_exists"]:
            raise FileNotFoundError(f"CT file missing: {ct_path}")

        if not record["mask_exists"]:
            raise FileNotFoundError(f"Mask file missing: {mask_path}")

        if not record["metadata_exists"]:
            raise FileNotFoundError(
                f"Metadata file missing: {metadata_path}"
            )

        # ----------------------------------------------------
        # Load CT
        # ----------------------------------------------------
        ct_img = nib.load(str(ct_path))
        ct = np.asarray(ct_img.dataobj, dtype=np.float32)

        record["ct_load_pass"] = True

        # ----------------------------------------------------
        # Load mask
        # ----------------------------------------------------
        mask_img = nib.load(str(mask_path))
        mask = np.asarray(mask_img.dataobj)

        record["mask_load_pass"] = True

        # ----------------------------------------------------
        # Load metadata
        # ----------------------------------------------------
        metadata = np.load(str(metadata_path), allow_pickle=False)

        metadata_keys = list(metadata.files)
        record["metadata_load_pass"] = True

        # ----------------------------------------------------
        # Shape validation
        # ----------------------------------------------------
        record["shape_match"] = ct.shape == mask.shape

        if not record["shape_match"]:
            raise ValueError(
                f"CT/mask shape mismatch: {ct.shape} vs {mask.shape}"
            )

        record["shape"] = str(ct.shape)

        # ----------------------------------------------------
        # Affine validation
        # ----------------------------------------------------
        ct_affine = np.asarray(ct_img.affine, dtype=np.float64)
        mask_affine = np.asarray(mask_img.affine, dtype=np.float64)

        affine_difference = float(
            np.max(np.abs(ct_affine - mask_affine))
        )

        record["affine_match"] = (
            affine_difference <= AFFINE_TOLERANCE
        )

        if not record["affine_match"]:
            raise ValueError(
                f"CT/mask affine mismatch: {affine_difference}"
            )

        # ----------------------------------------------------
        # Orientation validation
        # ----------------------------------------------------
        codes = axis_codes(ct_affine)
        record["axis_codes"] = "".join(codes)
        record["axis_ras_pass"] = codes == ("R", "A", "S")

        if not record["axis_ras_pass"]:
            raise ValueError(f"Target orientation is not RAS: {codes}")

        # ----------------------------------------------------
        # Spacing validation
        # ----------------------------------------------------
        spacing = nib.affines.voxel_sizes(ct_affine)

        record["spacing_x_mm"] = float(spacing[0])
        record["spacing_y_mm"] = float(spacing[1])
        record["spacing_z_mm"] = float(spacing[2])

        record["spacing_pass"] = bool(
            np.all(
                np.abs(spacing - EXPECTED_SPACING)
                <= SPACING_TOLERANCE
            )
        )

        if not record["spacing_pass"]:
            raise ValueError(
                f"Unexpected target spacing: {spacing}"
            )

        # ----------------------------------------------------
        # Physical extent
        # ----------------------------------------------------
        extent = physical_extent(ct.shape, ct_affine)

        record["physical_extent_x_mm"] = float(extent[0])
        record["physical_extent_y_mm"] = float(extent[1])
        record["physical_extent_z_mm"] = float(extent[2])

        # ----------------------------------------------------
        # CT integrity
        # ----------------------------------------------------
        record["ct_finite_pass"] = bool(np.isfinite(ct).all())

        if not record["ct_finite_pass"]:
            raise ValueError("CT contains NaN or infinite values.")

        record["ct_min"] = float(np.min(ct))
        record["ct_max"] = float(np.max(ct))
        record["ct_mean"] = float(np.mean(ct, dtype=np.float64))
        record["ct_std"] = float(np.std(ct, dtype=np.float64))

        record["ct_range_pass"] = bool(
            record["ct_min"] >= -INTENSITY_TOLERANCE
            and record["ct_max"] <= 1.0 + INTENSITY_TOLERANCE
        )

        if not record["ct_range_pass"]:
            raise ValueError(
                "CT intensity outside [0,1]: "
                f"{record['ct_min']} to {record['ct_max']}"
            )

        record["ct_zero_fraction"] = float(
            np.mean(np.isclose(ct, 0.0, atol=INTENSITY_TOLERANCE))
        )

        record["ct_unique_rounded_4dp"] = int(
            np.unique(np.round(ct, 4)).size
        )

        # ----------------------------------------------------
        # Mask integrity
        # ----------------------------------------------------
        record["mask_finite_pass"] = bool(np.isfinite(mask).all())

        if not record["mask_finite_pass"]:
            raise ValueError("Mask contains NaN or infinite values.")

        mask_values = np.unique(mask)

        record["mask_binary_pass"] = bool(
            np.all(np.isin(mask_values, [0, 1]))
        )

        if not record["mask_binary_pass"]:
            raise ValueError(
                f"Mask is not binary. Unique values: "
                f"{mask_values[:20]}"
            )

        mask_voxels = int(np.count_nonzero(mask))
        record["mask_voxels"] = mask_voxels
        record["mask_nonempty_pass"] = mask_voxels > 0

        if not record["mask_nonempty_pass"]:
            raise ValueError("Pancreas mask is empty.")

        # ----------------------------------------------------
        # Metadata affine comparison, if keys are present
        # ----------------------------------------------------
        metadata_affine_pass = None

        if "target_affine" in metadata_keys:
            metadata_affine = np.asarray(
                metadata["target_affine"], dtype=np.float64
            )

            metadata_affine_pass = bool(
                metadata_affine.shape == (4, 4)
                and np.max(np.abs(ct_affine - metadata_affine))
                <= AFFINE_TOLERANCE
            )

            if not metadata_affine_pass:
                raise ValueError(
                    "CT affine does not match metadata target_affine."
                )

        if "target_shape" in metadata_keys:
            metadata_shape = tuple(
                int(x) for x in metadata["target_shape"]
            )

            if metadata_shape != ct.shape:
                raise ValueError(
                    f"Metadata shape mismatch: {metadata_shape} "
                    f"vs {ct.shape}"
                )

        record["metadata_affine_pass"] = (
            metadata_affine_pass
            if metadata_affine_pass is not None
            else "NOT_AVAILABLE"
        )

        record["status"] = "PASS"

        print(
            f"PASS | Shape={ct.shape} | "
            f"Spacing={np.round(spacing, 4)} | "
            f"CT=[{record['ct_min']:.4f}, "
            f"{record['ct_max']:.4f}] | "
            f"Mask voxels={mask_voxels}"
        )

        metadata.close()

    except Exception as exc:

        record["status"] = "FAIL"
        record["failure_reason"] = str(exc)

        error_rows.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })

        print(f"FAIL | {exc}")

    audit_rows.append(record)


# ============================================================
# SAVE PATIENT-LEVEL AUDIT
# ============================================================

audit_df = pd.DataFrame(audit_rows)

audit_csv = AUDIT_OUT / "step22q_patient_integrity_results.csv"
audit_df.to_csv(audit_csv, index=False)

errors_df = pd.DataFrame(
    error_rows,
    columns=["patient_id", "cohort", "error", "traceback"]
)

errors_csv = AUDIT_OUT / "step22q_errors.csv"
errors_df.to_csv(errors_csv, index=False)


# ============================================================
# COHORT-LEVEL SUMMARY
# ============================================================

cohort_rows = []

for cohort, group in audit_df.groupby("cohort"):

    passed = int((group["status"] == "PASS").sum())
    failed = int((group["status"] == "FAIL").sum())

    cohort_rows.append({
        "cohort": cohort,
        "patients": int(len(group)),
        "pass": passed,
        "fail": failed,
        "mean_ct_intensity": float(group["ct_mean"].mean()),
        "std_ct_intensity": float(group["ct_mean"].std()),
        "mean_ct_std": float(group["ct_std"].mean()),
        "mean_zero_fraction": float(
            group["ct_zero_fraction"].mean()
        ),
        "mean_mask_voxels": float(group["mask_voxels"].mean()),
        "mean_centroid_shift_mm": float(
            group["centroid_shift_mm_from_step22p"].mean()
        ),
        "mean_extent_x_mm": float(
            group["physical_extent_x_mm"].mean()
        ),
        "mean_extent_y_mm": float(
            group["physical_extent_y_mm"].mean()
        ),
        "mean_extent_z_mm": float(
            group["physical_extent_z_mm"].mean()
        ),
    })

cohort_df = pd.DataFrame(cohort_rows)

cohort_csv = AUDIT_OUT / "step22q_cohort_summary.csv"
cohort_df.to_csv(cohort_csv, index=False)


# ============================================================
# INTENSITY SUMMARY
# ============================================================

intensity_columns = [
    "ct_min",
    "ct_max",
    "ct_mean",
    "ct_std",
    "ct_zero_fraction",
    "ct_unique_rounded_4dp",
]

intensity_summary = (
    audit_df.groupby("cohort")[intensity_columns]
    .agg(["min", "max", "mean", "std"])
)

intensity_csv = AUDIT_OUT / "step22q_intensity_summary.csv"
intensity_summary.to_csv(intensity_csv)


# ============================================================
# GEOMETRY SUMMARY
# ============================================================

geometry_columns = [
    "spacing_x_mm",
    "spacing_y_mm",
    "spacing_z_mm",
    "physical_extent_x_mm",
    "physical_extent_y_mm",
    "physical_extent_z_mm",
    "centroid_shift_mm_from_step22p",
]

geometry_summary = (
    audit_df.groupby("cohort")[geometry_columns]
    .agg(["min", "max", "mean", "std"])
)

geometry_csv = AUDIT_OUT / "step22q_geometry_summary.csv"
geometry_summary.to_csv(geometry_csv)


# ============================================================
# CHECK COUNTS
# ============================================================

check_columns = [
    "ct_exists",
    "mask_exists",
    "metadata_exists",
    "ct_load_pass",
    "mask_load_pass",
    "metadata_load_pass",
    "shape_match",
    "affine_match",
    "axis_ras_pass",
    "spacing_pass",
    "ct_finite_pass",
    "ct_range_pass",
    "mask_finite_pass",
    "mask_binary_pass",
    "mask_nonempty_pass",
]

check_counts = {
    col: int(audit_df[col].fillna(False).astype(bool).sum())
    for col in check_columns
}


# ============================================================
# FINAL SUMMARY
# ============================================================

summary = {
    "step": "22Q",
    "audit_name": "Full-cohort harmonized output integrity audit",
    "total_patients": int(len(audit_df)),
    "passed_patients": int((audit_df["status"] == "PASS").sum()),
    "failed_patients": int((audit_df["status"] == "FAIL").sum()),
    "error_records": int(len(errors_df)),
    "cohort_counts": {
        str(k): int(v)
        for k, v in audit_df["cohort"].value_counts().items()
    },
    "check_pass_counts": check_counts,
    "expected_spacing_mm": EXPECTED_SPACING,
    "spacing_tolerance_mm": SPACING_TOLERANCE,
    "affine_tolerance": AFFINE_TOLERANCE,
    "intensity_range": [0.0, 1.0],
    "outputs": {
        "patient_results": str(audit_csv),
        "errors": str(errors_csv),
        "cohort_summary": str(cohort_csv),
        "intensity_summary": str(intensity_csv),
        "geometry_summary": str(geometry_csv),
    },
    "interpretation_limitations": [
        "Technical integrity does not establish clinical anatomical correctness.",
        "Intensity distribution similarity does not establish domain equivalence.",
        "Centroid shift is inherited from the STEP 22P source-to-target comparison.",
        "This audit does not establish tumour coverage or clinical diagnostic performance."
    ]
}

summary_path = AUDIT_OUT / "step22q_summary.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)


# ============================================================
# PRINT FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("STEP 22Q FINAL AUDIT REPORT")
print("=" * 75)

print(f"Total patients : {summary['total_patients']}")
print(f"Passed         : {summary['passed_patients']}")
print(f"Failed         : {summary['failed_patients']}")
print(f"Error records  : {summary['error_records']}")

print("\nCHECK PASS COUNTS")
for key, value in check_counts.items():
    print(f"{key:25s}: {value}/{len(audit_df)}")

print("\nCOHORT SUMMARY")
print(cohort_df.to_string(index=False))

print("\nINTENSITY SUMMARY")
print(intensity_summary.to_string())

print("\nGEOMETRY SUMMARY")
print(geometry_summary.to_string())

print("\nOUTPUT DIRECTORY")
print(AUDIT_OUT)

print("\nSTEP 22Q AUDIT FINISHED")
