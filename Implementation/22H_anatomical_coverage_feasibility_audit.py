
from pathlib import Path
import ast
import json
import traceback
import time

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
from nibabel.processing import resample_from_to


# ============================================================
# STEP 22H - CORRECTED ANATOMICAL COVERAGE FEASIBILITY AUDIT
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

MAPPING_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

LOADER_PATH = ROOT / "04_build_patient_volume_loader.py"

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22h_anatomical_coverage_feasibility_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = {
    "CPTAC_median_spacing": {
        "spacing_mm": 1.743304,
        "fov_mm": 390.500096
    },
    "TCIA_median_spacing": {
        "spacing_mm": 1.964286,
        "fov_mm": 440.000064
    },
    "pooled_median_spacing": {
        "spacing_mm": 1.798929,
        "fov_mm": 402.960096
    },
    "maximum_FOV_coverage_spacing": {
        "spacing_mm": 2.232143,
        "fov_mm": 500.000032
    }
}


# ============================================================
# 1. LOAD MANIFESTS
# ============================================================

print("=" * 78)
print("STEP 22H - CORRECTED ANATOMICAL COVERAGE FEASIBILITY AUDIT")
print("=" * 78)

manifest = pd.read_csv(MANIFEST_PATH)
mapping = pd.read_csv(MAPPING_PATH)

manifest = manifest[
    manifest["cohort"].isin(
        ["CPTAC-PDA", "TCIA-Pancreas-CT"]
    )
].copy()

manifest["patient_id"] = manifest["patient_id"].astype(str)

if manifest["patient_id"].duplicated().any():
    raise RuntimeError("Duplicate patient IDs in primary manifest.")

if len(manifest) != 122:
    raise RuntimeError(
        f"Expected 122 primary patients, found {len(manifest)}"
    )

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

print("Patients:", len(manifest))
print(manifest["cohort"].value_counts().to_string())


# ============================================================
# 2. SELECTIVELY LOAD EXISTING LOADER FUNCTIONS
# ============================================================

print("\nLoading existing loader function definitions...")

source_text = LOADER_PATH.read_text(encoding="utf-8")
tree = ast.parse(source_text)

required_functions = {
    "normalize_ct",
    "load_nifti_patient",
    "read_dicom_ct_series",
    "get_frame_referenced_sop_uids",
    "load_tcia_pancreas_seg",
    "load_tcia_patient"
}

selected = [
    node for node in tree.body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    and node.name in required_functions
]

loaded_names = {node.name for node in selected}
missing = required_functions - loaded_names

if missing:
    raise RuntimeError(
        f"Missing loader functions: {sorted(missing)}"
    )

loader_namespace = {
    "Path": Path,
    "np": np,
    "pd": pd,
    "nib": nib,
    "pydicom": pydicom,
    "resample_from_to": resample_from_to,
    "mapping_lookup": mapping_lookup,
    "LOWER_BOUND": -200.0,
    "UPPER_BOUND": 300.0
}

module = ast.Module(body=selected, type_ignores=[])

exec(
    compile(module, str(LOADER_PATH), "exec"),
    loader_namespace
)

load_nifti_patient = loader_namespace["load_nifti_patient"]
load_tcia_patient = loader_namespace["load_tcia_patient"]

print("Existing loader functions loaded:", len(loaded_names))


# ============================================================
# 3. COVERAGE CALCULATION
# ============================================================

def calculate_candidate_coverage(
    mask,
    spacing_x,
    spacing_y,
    fov_mm
):
    """
    Mask must be in Z,Y,X order.

    The square physical FOV is centered on the
    pancreas-mask bounding-box center.

    Coverage is calculated analytically.
    No cropping or resampling is performed.
    """

    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        raise ValueError("Empty pancreas mask.")

    # Validated array layout: Z,Y,X
    z_min, y_min, x_min = coords.min(axis=0)
    z_max, y_max, x_max = coords.max(axis=0)

    center_y = (y_min + y_max) / 2.0
    center_x = (x_min + x_max) / 2.0

    half_fov = fov_mm / 2.0

    x_distance_mm = (
        np.abs(coords[:, 2] - center_x) * spacing_x
    )

    y_distance_mm = (
        np.abs(coords[:, 1] - center_y) * spacing_y
    )

    inside = (
        (x_distance_mm <= half_fov)
        & (y_distance_mm <= half_fov)
    )

    total_voxels = int(len(coords))
    retained_voxels = int(inside.sum())
    lost_voxels = total_voxels - retained_voxels

    retention = retained_voxels / total_voxels

    bbox_width_mm = (x_max - x_min) * spacing_x
    bbox_height_mm = (y_max - y_min) * spacing_y

    bbox_fits = (
        bbox_width_mm <= fov_mm
        and bbox_height_mm <= fov_mm
    )

    if retained_voxels == total_voxels:
        coverage_status = "COMPLETE_MASK_VOXEL_RETENTION"
    elif retained_voxels > 0:
        coverage_status = "PARTIAL_MASK_RETENTION"
    else:
        coverage_status = "NO_MASK_VOXELS_RETAINED"

    return {
        "total_mask_voxels": total_voxels,
        "retained_mask_voxels": retained_voxels,
        "lost_mask_voxels": lost_voxels,
        "retention_fraction": float(retention),
        "retention_percent": float(retention * 100.0),
        "bbox_width_mm": float(bbox_width_mm),
        "bbox_height_mm": float(bbox_height_mm),
        "bbox_fully_inside_fov": bool(bbox_fits),
        "complete_voxel_retention": bool(
            retained_voxels == total_voxels
        ),
        "coverage_status": coverage_status
    }


# ============================================================
# 4. LOAD PATIENTS AND EVALUATE CANDIDATES
# ============================================================

patient_rows = []
candidate_rows = []
errors = []

start_time = time.time()

for index, (_, row) in enumerate(
    manifest.iterrows(), start=1
):

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])

    print(
        f"\n[{index}/{len(manifest)}] "
        f"{patient_id} | {cohort}"
    )

    try:

        if cohort == "CPTAC-PDA":
            patient = load_nifti_patient(row)

        elif cohort == "TCIA-Pancreas-CT":
            patient = load_tcia_patient(row)

        else:
            raise ValueError(
                f"Unsupported cohort: {cohort}"
            )

        mask = np.asarray(
            patient["pancreas_mask"],
            dtype=np.uint8
        )

        if mask.ndim != 3:
            raise RuntimeError(
                f"Expected 3D mask, got {mask.shape}"
            )

        if mask.sum() == 0:
            raise RuntimeError("Empty pancreas mask.")

        # ----------------------------------------------------
        # CRITICAL AXIS-ORDER CORRECTION
        # ----------------------------------------------------
        if cohort == "CPTAC-PDA":

            # load_nifti_patient returns canonical RAS arrays
            # in NIfTI X,Y,Z order.
            #
            # Convert the in-memory mask to Z,Y,X so that
            # the coverage function uses the correct axes.
            #
            # This does not modify the source mask.

            original_shape = mask.shape

            mask = np.transpose(mask, (2, 1, 0))

            spacing = np.asarray(
                patient["spacing"],
                dtype=float
            )

            # NIfTI spacing order: X,Y,Z
            spacing_x = float(spacing[0])
            spacing_y = float(spacing[1])

            array_order = "XYZ_TO_ZYX"

            print(
                "  NIfTI axis correction:",
                original_shape,
                "->",
                mask.shape
            )

        else:

            # DICOM loader already returns Z,Y,X.
            # Do not transpose the DICOM mask.

            ct_information = loader_namespace[
                "read_dicom_ct_series"
            ](row["dicom_directory"])

            pixel_spacing = np.asarray(
                ct_information["pixel_spacing"],
                dtype=float
            )

            # DICOM PixelSpacing order: row(Y), column(X)
            spacing_y = float(pixel_spacing[0])
            spacing_x = float(pixel_spacing[1])

            array_order = "DICOM_ZYX_UNCHANGED"

        if (
            not np.isfinite(spacing_x)
            or not np.isfinite(spacing_y)
            or spacing_x <= 0
            or spacing_y <= 0
        ):
            raise RuntimeError("Invalid in-plane spacing.")

        patient_base = {
            "patient_id": patient_id,
            "cohort": cohort,
            "label": int(row["label"]),
            "source_format": patient["source_format"],
            "array_order_used": array_order,
            "volume_shape_zyx": str(tuple(mask.shape)),
            "spacing_x_mm": spacing_x,
            "spacing_y_mm": spacing_y,
            "inplane_spacing_ratio": (
                max(spacing_x, spacing_y)
                / min(spacing_x, spacing_y)
            ),
            "mask_voxels": int(mask.sum())
        }

        patient_rows.append(patient_base)

        for candidate_name, config in CANDIDATES.items():

            result = calculate_candidate_coverage(
                mask=mask,
                spacing_x=spacing_x,
                spacing_y=spacing_y,
                fov_mm=config["fov_mm"]
            )

            candidate_rows.append({
                **patient_base,
                "candidate_name": candidate_name,
                "target_spacing_mm": config["spacing_mm"],
                "candidate_fov_mm": config["fov_mm"],
                **result
            })

        print(
            "  Mask voxels:", int(mask.sum()),
            "| Spacing:",
            round(spacing_x, 4),
            "x",
            round(spacing_y, 4),
            "mm",
            "| Order:", array_order
        )

        del patient, mask

    except Exception as exc:

        error_text = traceback.format_exc()

        errors.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc),
            "traceback": error_text
        })

        print("  ERROR:", str(exc))


# ============================================================
# 5. SAVE PATIENT-LEVEL RESULTS
# ============================================================

patient_df = pd.DataFrame(patient_rows)
candidate_df = pd.DataFrame(candidate_rows)
error_df = pd.DataFrame(errors)

patient_df.to_csv(
    OUTPUT_DIR / "step22h_patient_geometry.csv",
    index=False
)

candidate_df.to_csv(
    OUTPUT_DIR / "step22h_patient_candidate_coverage.csv",
    index=False
)

error_df.to_csv(
    OUTPUT_DIR / "step22h_patient_errors.csv",
    index=False
)


# ============================================================
# 6. AGGREGATE CANDIDATE RESULTS
# ============================================================

summary_rows = []

for candidate_name, config in CANDIDATES.items():

    subset = candidate_df[
        candidate_df["candidate_name"] == candidate_name
    ]

    for cohort_name in [
        "ALL",
        "CPTAC-PDA",
        "TCIA-Pancreas-CT"
    ]:

        if cohort_name == "ALL":
            group = subset
        else:
            group = subset[
                subset["cohort"] == cohort_name
            ]

        if len(group) == 0:
            continue

        summary_rows.append({
            "candidate_name": candidate_name,
            "cohort": cohort_name,
            "target_spacing_mm": config["spacing_mm"],
            "candidate_fov_mm": config["fov_mm"],
            "patients_evaluated": int(len(group)),

            "mean_retention_percent": float(
                group["retention_percent"].mean()
            ),

            "median_retention_percent": float(
                group["retention_percent"].median()
            ),

            "minimum_retention_percent": float(
                group["retention_percent"].min()
            ),

            "patients_100pct_voxel_retention": int(
                group["complete_voxel_retention"].sum()
            ),

            "patients_partial_retention": int(
                (
                    group["retention_fraction"] < 1.0
                ).sum()
            ),

            "patients_bbox_fully_inside": int(
                group["bbox_fully_inside_fov"].sum()
            ),

            "total_mask_voxels": int(
                group["total_mask_voxels"].sum()
            ),

            "total_retained_mask_voxels": int(
                group["retained_mask_voxels"].sum()
            ),

            "pooled_voxel_retention_percent": float(
                100.0
                * group["retained_mask_voxels"].sum()
                / group["total_mask_voxels"].sum()
            )
        })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "step22h_candidate_summary.csv",
    index=False
)


# ============================================================
# 7. ANISOTROPY SPECIAL CASES
# ============================================================

anisotropy_df = patient_df[
    patient_df["inplane_spacing_ratio"] > 1.10
].copy()

anisotropy_df.to_csv(
    OUTPUT_DIR / "step22h_anisotropy_special_cases.csv",
    index=False
)


# ============================================================
# 8. REPORT
# ============================================================

elapsed = time.time() - start_time

successful_patients = len(patient_df)
failed_patients = len(error_df)

report_lines = [
    "STEP22H - CORRECTED ANATOMICAL COVERAGE FEASIBILITY AUDIT",
    "=" * 72,
    f"Manifest patients: {len(manifest)}",
    f"Successfully evaluated: {successful_patients}",
    f"Failed patients: {failed_patients}",

    f"CPTAC evaluated: "
    f"{int((patient_df['cohort'] == 'CPTAC-PDA').sum()) if len(patient_df) else 0}",

    f"TCIA evaluated: "
    f"{int((patient_df['cohort'] == 'TCIA-Pancreas-CT').sum()) if len(patient_df) else 0}",

    "",
    "CANDIDATE SUMMARY",
    "-" * 72,
    summary_df.to_string(index=False)
    if len(summary_df) else "No candidate results.",

    "",
    "ANISOTROPY SPECIAL CASES",
    "-" * 72,
    anisotropy_df.to_string(index=False)
    if len(anisotropy_df) else "None detected.",

    "",
    "AXIS ORDER VALIDATION",
    "-" * 72,
    "CPTAC NIfTI canonical RAS: XYZ -> ZYX in memory.",
    "TCIA DICOM: existing ZYX order retained.",
    "NIfTI spacing: X,Y,Z; in-plane X/Y used.",
    "DICOM PixelSpacing: Y,X; mapped to X/Y correctly.",

    "",
    "METHOD",
    "-" * 72,
    "Square in-plane FOV centered on pancreas-mask bounding-box center.",
    "Coverage calculated analytically using source in-plane voxel spacing.",
    "No CT or mask cropping, resampling, or interpolation performed.",
    "No tumour masks used.",

    "",
    "INTERPRETATION LIMITATIONS",
    "-" * 72,
    "Mask-centered evaluation is an oracle localization scenario.",
    "It does not establish deployable localization.",
    "Complete voxel retention and bounding-box containment are distinct metrics.",
    "This is not a test of tumour coverage or diagnostic performance.",
    "No candidate is automatically selected.",

    "",
    "MODIFICATION STATUS",
    "-" * 72,
    "Source CT modified: NO",
    "Pancreas masks modified: NO",
    "Patient bags modified: NO",
    "Checkpoints modified: NO",
    "Models retrained: NO",

    "",
    f"Runtime seconds: {elapsed:.2f}"
]

report_text = "\n".join(report_lines)

(OUTPUT_DIR / "step22h_report.txt").write_text(
    report_text,
    encoding="utf-8"
)


# ============================================================
# 9. SAVE SUMMARY JSON
# ============================================================

summary_json = {
    "step": "22H_CORRECTED",

    "status": (
        "COMPLETED"
        if successful_patients == 122 and failed_patients == 0
        else "COMPLETED_WITH_ERRORS"
    ),

    "manifest_patients": int(len(manifest)),
    "successful_patients": int(successful_patients),
    "failed_patients": int(failed_patients),

    "candidate_count": int(len(CANDIDATES)),

    "candidate_fovs_mm": {
        key: float(value["fov_mm"])
        for key, value in CANDIDATES.items()
    },

    "cptac_axis_correction": "XYZ_TO_ZYX",
    "tcia_axis_correction": "NONE_ALREADY_ZYX",

    "anisotropy_special_patients": (
        anisotropy_df["patient_id"].tolist()
    ),

    "source_ct_modified": False,
    "pancreas_masks_modified": False,
    "patient_bags_modified": False,
    "checkpoints_modified": False,
    "models_retrained": False,

    "runtime_seconds": float(elapsed)
}

with open(
    OUTPUT_DIR / "step22h_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary_json, f, indent=4)


# ============================================================
# 10. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("STEP22H CORRECTED AUDIT COMPLETED")
print("=" * 78)

print("Successful patients:", successful_patients)
print("Failed patients:", failed_patients)

print("\nCANDIDATE SUMMARY")
print(summary_df.to_string(index=False))

print("\nANISOTROPY CASES")

if len(anisotropy_df):
    print(
        anisotropy_df[
            [
                "patient_id",
                "spacing_x_mm",
                "spacing_y_mm",
                "inplane_spacing_ratio"
            ]
        ].to_string(index=False)
    )
else:
    print("None")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nNo source CT, masks, bags, or checkpoints were modified.")

if failed_patients:
    print("\nWARNING: Review step22h_patient_errors.csv")
