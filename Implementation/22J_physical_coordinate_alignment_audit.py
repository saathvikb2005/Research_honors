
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
# STEP 22J - PHYSICAL COORDINATE ALIGNMENT AUDIT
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
    / "step22j_physical_coordinate_alignment_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PILOT_PATIENTS = [
    "C3L_00395",
    "C3L_02109",
    "PANCREAS_0001",
    "PANCREAS_0012"
]

TARGET_SPACING_MM = 1.798929
TARGET_SIZE = 224

TOLERANCE_MM = 0.05

# ============================================================
# 1. LOAD MANIFEST AND MAPPING
# ============================================================

print("=" * 78)
print("STEP 22J - PHYSICAL COORDINATE ALIGNMENT AUDIT")
print("=" * 78)

manifest = pd.read_csv(MANIFEST_PATH)
mapping = pd.read_csv(MAPPING_PATH)

manifest["patient_id"] = manifest["patient_id"].astype(str)

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

manifest = manifest[
    manifest["patient_id"].isin(PILOT_PATIENTS)
].copy()

if manifest["patient_id"].duplicated().any():
    raise RuntimeError("Duplicate pilot patient IDs.")

if set(manifest["patient_id"]) != set(PILOT_PATIENTS):
    raise RuntimeError("One or more pilot patients are missing.")

print("Pilot patients:", len(manifest))
print(manifest[["patient_id", "cohort"]].to_string(index=False))

# ============================================================
# 2. LOAD EXISTING LOADER FUNCTIONS
# ============================================================

print("\nLoading original loader functions...")

tree = ast.parse(
    LOADER_PATH.read_text(encoding="utf-8")
)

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
    if isinstance(node, ast.FunctionDef)
    and node.name in required_functions
]

loaded = {node.name for node in selected}

missing = required_functions - loaded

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

exec(
    compile(
        ast.Module(body=selected, type_ignores=[]),
        str(LOADER_PATH),
        "exec"
    ),
    loader_namespace
)

load_nifti_patient = loader_namespace["load_nifti_patient"]
read_dicom_ct_series = loader_namespace["read_dicom_ct_series"]
load_tcia_patient = loader_namespace["load_tcia_patient"]

print("Loaded:", sorted(loaded))

# ============================================================
# 3. COMMON GEOMETRY UTILITIES
# ============================================================

def validate_affine(affine):

    affine = np.asarray(affine, dtype=np.float64)

    if affine.shape != (4, 4):
        raise ValueError("Affine must be 4x4.")

    if not np.isfinite(affine).all():
        raise ValueError("Affine contains non-finite values.")

    if abs(np.linalg.det(affine[:3, :3])) < 1e-10:
        raise ValueError("Affine is singular.")

    return affine

def voxel_to_world(affine, voxel_xyz):

    voxel_xyz = np.asarray(
        voxel_xyz,
        dtype=np.float64
    )

    homogeneous = np.append(voxel_xyz, 1.0)

    return (affine @ homogeneous)[:3]

def world_to_voxel(affine, world_xyz):

    inverse = np.linalg.inv(affine)

    world_xyz = np.asarray(
        world_xyz,
        dtype=np.float64
    )

    homogeneous = np.append(world_xyz, 1.0)

    return (inverse @ homogeneous)[:3]

def calculate_orientation_metrics(affine):

    matrix = affine[:3, :3]

    spacing = np.linalg.norm(matrix, axis=0)

    directions = matrix / spacing[np.newaxis, :]

    gram = directions.T @ directions

    identity_error = float(
        np.max(np.abs(gram - np.eye(3)))
    )

    determinant = float(
        np.linalg.det(directions)
    )

    return {
        "spacing_x_mm": float(spacing[0]),
        "spacing_y_mm": float(spacing[1]),
        "spacing_z_mm": float(spacing[2]),
        "direction_orthogonality_error": identity_error,
        "direction_determinant": determinant
    }

def physical_mask_bounds(mask_zyx, affine):

    coords = np.argwhere(mask_zyx > 0)

    if len(coords) == 0:
        raise ValueError("Empty mask.")

    # Convert array Z,Y,X to voxel X,Y,Z.
    voxel_xyz = coords[:, [2, 1, 0]].astype(float)

    world = (
        affine[:3, :3] @ voxel_xyz.T
        + affine[:3, 3:4]
    ).T

    return {
        "mask_voxels": int(len(coords)),
        "world_min_x": float(world[:, 0].min()),
        "world_max_x": float(world[:, 0].max()),
        "world_min_y": float(world[:, 1].min()),
        "world_max_y": float(world[:, 1].max()),
        "world_min_z": float(world[:, 2].min()),
        "world_max_z": float(world[:, 2].max()),
        "world_extent_x_mm": float(
            world[:, 0].max() - world[:, 0].min()
        ),
        "world_extent_y_mm": float(
            world[:, 1].max() - world[:, 1].min()
        ),
        "world_extent_z_mm": float(
            world[:, 2].max() - world[:, 2].min()
        )
    }

# ============================================================
# 4. CPTAC NIFTI PHYSICAL GEOMETRY
# ============================================================

def audit_nifti(row):

    patient = load_nifti_patient(row)

    ct = patient["ct"]
    mask = patient["pancreas_mask"]

    affine = validate_affine(patient["affine"])

    if ct.shape != mask.shape:
        raise RuntimeError("NIfTI CT/mask shape mismatch.")

    if len(ct.shape) != 3:
        raise RuntimeError("NIfTI CT is not 3D.")

    orientation = nib.aff2axcodes(affine)

    metrics = calculate_orientation_metrics(affine)

    # Test voxel -> world -> voxel round trip.
    shape_xyz = np.asarray(ct.shape)

    test_voxels = [
        [0, 0, 0],
        [
            (shape_xyz[0] - 1) / 2,
            (shape_xyz[1] - 1) / 2,
            (shape_xyz[2] - 1) / 2
        ],
        [
            shape_xyz[0] - 1,
            shape_xyz[1] - 1,
            shape_xyz[2] - 1
        ]
    ]

    errors = []

    for voxel in test_voxels:

        world = voxel_to_world(affine, voxel)
        recovered = world_to_voxel(affine, world)

        errors.append(
            float(np.max(np.abs(
                recovered - np.asarray(voxel)
            )))
        )

    bounds = physical_mask_bounds(
        mask.transpose(2, 1, 0),
        affine
    )

    metrics.update(bounds)

    metrics.update({
        "patient_id": str(row["patient_id"]),
        "cohort": str(row["cohort"]),
        "source_format": "NIFTI",
        "array_shape_xyz": str(ct.shape),
        "orientation_codes": str(orientation),
        "affine_roundtrip_max_voxel_error": max(errors),
        "origin_x_mm": float(affine[0, 3]),
        "origin_y_mm": float(affine[1, 3]),
        "origin_z_mm": float(affine[2, 3]),
        "affine_determinant": float(
            np.linalg.det(affine[:3, :3])
        ),
        "affine_json": json.dumps(affine.tolist()),
        "status": "PASS"
    })

    return metrics, affine, ct, mask

# ============================================================
# 5. TCIA DICOM PHYSICAL GEOMETRY
# ============================================================

def audit_dicom(row):

    ct_information = read_dicom_ct_series(
        row["dicom_directory"]
    )

    patient = load_tcia_patient(row)

    ct = patient["ct"]
    mask = patient["pancreas_mask"]

    if ct.shape != mask.shape:
        raise RuntimeError("DICOM CT/SEG shape mismatch.")

    orientation = np.asarray(
        ct_information["orientation"],
        dtype=np.float64
    )

    pixel_spacing = np.asarray(
        ct_information["pixel_spacing"],
        dtype=np.float64
    )

    locations = np.asarray(
        ct_information["locations"],
        dtype=np.float64
    )

    datasets = ct_information["datasets"]

    if len(datasets) != ct.shape[0]:
        raise RuntimeError(
            "DICOM slice count does not match dataset count."
        )

    if orientation.shape != (6,):
        raise RuntimeError("Invalid DICOM orientation.")

    if pixel_spacing.shape != (2,):
        raise RuntimeError("Invalid DICOM PixelSpacing.")

    # DICOM orientation:
    # first triplet = direction along increasing column index (X)
    # second triplet = direction along increasing row index (Y)
    direction_x = orientation[:3]
    direction_y = orientation[3:]

    normal = np.cross(direction_x, direction_y)
    normal /= np.linalg.norm(normal)

    spacing_x = float(pixel_spacing[1])
    spacing_y = float(pixel_spacing[0])

    if len(locations) > 1:
        spacing_z = float(
            np.median(np.diff(locations))
        )
    else:
        raise RuntimeError(
            "Cannot determine DICOM slice spacing."
        )

    origin = np.asarray(
        datasets[0].ImagePositionPatient,
        dtype=np.float64
    )

    # Affine maps voxel XYZ to DICOM patient coordinates LPS.
    affine = np.eye(4, dtype=np.float64)

    affine[:3, 0] = direction_x * spacing_x
    affine[:3, 1] = direction_y * spacing_y
    affine[:3, 2] = normal * spacing_z
    affine[:3, 3] = origin

    affine = validate_affine(affine)

    # Check each actual DICOM slice origin against the
    # affine-predicted slice origin.
    slice_origin_errors = []

    for z, ds in enumerate(datasets):

        actual = np.asarray(
            ds.ImagePositionPatient,
            dtype=np.float64
        )

        predicted = voxel_to_world(
            affine,
            [0, 0, z]
        )

        slice_origin_errors.append(
            float(np.linalg.norm(actual - predicted))
        )

    max_slice_origin_error = max(slice_origin_errors)

    metrics = calculate_orientation_metrics(affine)

    bounds = physical_mask_bounds(
        mask,
        affine
    )

    metrics.update(bounds)

    metrics.update({
        "patient_id": str(row["patient_id"]),
        "cohort": str(row["cohort"]),
        "source_format": "DICOM",
        "array_shape_zyx": str(ct.shape),
        "orientation_codes": "DICOM_LPS",
        "dicom_slice_count": int(len(datasets)),
        "dicom_slice_origin_max_error_mm": max_slice_origin_error,
        "dicom_slice_spacing_min_mm": float(
            np.min(np.diff(locations))
        ),
        "dicom_slice_spacing_max_mm": float(
            np.max(np.diff(locations))
        ),
        "dicom_direction_x": json.dumps(direction_x.tolist()),
        "dicom_direction_y": json.dumps(direction_y.tolist()),
        "dicom_slice_normal": json.dumps(normal.tolist()),
        "origin_x_mm": float(origin[0]),
        "origin_y_mm": float(origin[1]),
        "origin_z_mm": float(origin[2]),
        "affine_determinant": float(
            np.linalg.det(affine[:3, :3])
        ),
        "affine_json": json.dumps(affine.tolist()),
        "status": "PASS"
    })

    return metrics, affine, ct, mask

# ============================================================
# 6. RUN PATIENT AUDITS
# ============================================================

patient_results = []
affine_records = []
errors = []

start_time = time.time()

for index, (_, row) in enumerate(
    manifest.iterrows(),
    start=1
):

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])

    print("\n" + "-" * 72)
    print(f"[{index}/{len(manifest)}] {patient_id} | {cohort}")

    try:

        if cohort == "CPTAC-PDA":

            metrics, affine, ct, mask = audit_nifti(row)

        elif cohort == "TCIA-Pancreas-CT":

            metrics, affine, ct, mask = audit_dicom(row)

        else:
            raise ValueError(f"Unsupported cohort: {cohort}")

        patient_results.append(metrics)

        affine_records.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "affine": affine.tolist()
        })

        print("Spacing:", (
            metrics["spacing_x_mm"],
            metrics["spacing_y_mm"],
            metrics["spacing_z_mm"]
        ))

        print("Mask physical extent (mm):", (
            metrics["world_extent_x_mm"],
            metrics["world_extent_y_mm"],
            metrics["world_extent_z_mm"]
        ))

        if cohort == "TCIA-Pancreas-CT":
            print(
                "Maximum DICOM slice-origin error (mm):",
                metrics["dicom_slice_origin_max_error_mm"]
            )
        else:
            print(
                "Affine round-trip error (voxels):",
                metrics["affine_roundtrip_max_voxel_error"]
            )

        # Save source geometry for later physical-grid comparison.
        patient_dir = OUTPUT_DIR / patient_id
        patient_dir.mkdir(parents=True, exist_ok=True)

        np.save(
            patient_dir / "source_affine.npy",
            affine
        )

        np.savez_compressed(
            patient_dir / "source_geometry.npz",
            affine=affine,
            source_shape=np.asarray(ct.shape),
            mask=mask.astype(np.uint8)
        )

        del ct, mask

    except Exception as exc:

        errors.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc),
            "traceback": traceback.format_exc()
        })

        print("FAILED:", str(exc))

# ============================================================
# 7. SAVE TABLES
# ============================================================

results_df = pd.DataFrame(patient_results)
errors_df = pd.DataFrame(errors)

results_df.to_csv(
    OUTPUT_DIR / "step22j_patient_geometry_results.csv",
    index=False
)

errors_df.to_csv(
    OUTPUT_DIR / "step22j_errors.csv",
    index=False
)

with open(
    OUTPUT_DIR / "step22j_affines.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(affine_records, f, indent=2)

# ============================================================
# 8. GEOMETRY VALIDATION SUMMARY
# ============================================================

checks = []

for _, result in results_df.iterrows():

    patient_id = result["patient_id"]

    checks.append({
        "patient_id": patient_id,
        "check": "Affine determinant nonzero",
        "value": result["affine_determinant"],
        "status": (
            "PASS"
            if abs(result["affine_determinant"]) > 1e-8
            else "FAIL"
        )
    })

    checks.append({
        "patient_id": patient_id,
        "check": "Direction orthogonality",
        "value": result["direction_orthogonality_error"],
        "status": (
            "PASS"
            if result["direction_orthogonality_error"] < 1e-4
            else "REVIEW"
        )
    })

    if result["source_format"] == "DICOM":

        value = result["dicom_slice_origin_max_error_mm"]

        checks.append({
            "patient_id": patient_id,
            "check": "DICOM slice origin affine consistency",
            "value": value,
            "status": (
                "PASS"
                if value <= TOLERANCE_MM
                else "REVIEW"
            )
        })

    else:

        value = result["affine_roundtrip_max_voxel_error"]

        checks.append({
            "patient_id": patient_id,
            "check": "NIfTI affine round-trip",
            "value": value,
            "status": (
                "PASS"
                if value < 1e-5
                else "FAIL"
            )
        })

checks_df = pd.DataFrame(checks)

checks_df.to_csv(
    OUTPUT_DIR / "step22j_geometry_checks.csv",
    index=False
)

# ============================================================
# 9. FINAL REPORT
# ============================================================

elapsed = time.time() - start_time

passed = int(
    (checks_df["status"] == "PASS").sum()
) if len(checks_df) else 0

review = int(
    (checks_df["status"] == "REVIEW").sum()
) if len(checks_df) else 0

failed = int(
    (checks_df["status"] == "FAIL").sum()
) if len(checks_df) else 0

report = [
    "STEP 22J - PHYSICAL COORDINATE ALIGNMENT AUDIT",
    "=" * 78,

    f"Patients selected: {len(PILOT_PATIENTS)}",
    f"Patients successfully audited: {len(results_df)}",
    f"Patient errors: {len(errors_df)}",

    "",
    "GEOMETRY CHECK SUMMARY",
    "-" * 78,

    f"Checks passed: {passed}",
    f"Checks requiring review: {review}",
    f"Checks failed: {failed}",

    "",
    "PATIENT GEOMETRY RESULTS",
    "-" * 78,

    results_df.to_string(index=False)
    if len(results_df) else "No patient results.",

    "",
    "INDIVIDUAL CHECKS",
    "-" * 78,

    checks_df.to_string(index=False)
    if len(checks_df) else "No checks.",

    "",
    "IMPORTANT INTERPRETATION",
    "-" * 78,

    "NIfTI affine maps voxel XYZ to the NIfTI world coordinate system.",
    "DICOM affine maps voxel XYZ to DICOM patient LPS coordinates.",
    "The coordinate systems are not directly interchangeable without conversion.",
    "DICOM slice-origin consistency is tested against the reconstructed affine.",
    "This audit does not establish anatomical equivalence between cohorts.",
    "This audit does not validate tumour coverage or diagnostic performance.",
    "The existing Step22I output has no saved source-to-output affine.",
    "Step22I output therefore requires a subsequent physical-grid comparison.",

    "",
    "MODIFICATION STATUS",
    "-" * 78,

    "Source CT files modified: NO",
    "Source masks modified: NO",
    "Existing patient bags modified: NO",
    "Existing checkpoints modified: NO",
    "Model retraining: NO",

    "",
    f"Runtime seconds: {elapsed:.2f}"
]

(OUTPUT_DIR / "step22j_report.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)

summary = {
    "step": "22J",
    "patients_selected": len(PILOT_PATIENTS),
    "patients_audited": len(results_df),
    "patient_errors": len(errors_df),
    "checks_passed": passed,
    "checks_review": review,
    "checks_failed": failed,
    "target_spacing_mm": TARGET_SPACING_MM,
    "target_size": TARGET_SIZE,
    "source_data_modified": False,
    "existing_bags_modified": False,
    "checkpoints_modified": False,
    "models_retrained": False,
    "runtime_seconds": elapsed
}

with open(
    OUTPUT_DIR / "step22j_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

# ============================================================
# 10. CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("STEP 22J COMPLETED")
print("=" * 78)

print("Patients audited:", len(results_df))
print("Patient errors:", len(errors_df))
print("Checks passed:", passed)
print("Checks requiring review:", review)
print("Checks failed:", failed)

if len(results_df):
    print("\nPATIENT RESULTS")

    columns = [
        "patient_id",
        "source_format",
        "spacing_x_mm",
        "spacing_y_mm",
        "spacing_z_mm",
        "direction_orthogonality_error",
        "world_extent_x_mm",
        "world_extent_y_mm",
        "world_extent_z_mm"
    ]

    print(results_df[columns].to_string(index=False))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nNo source data, existing bags or checkpoints were modified.")