
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to

# ============================================================
# STEP 22E-C: COHORT-WIDE IN-PLANE GEOMETRY AUDIT
# CPTAC-PDA NIFTI PATIENTS
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22e_c_cohort_inplane_geometry_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUT = OUTPUT_DIR / "step22e_c_patient_geometry.csv"
JSON_OUT = OUTPUT_DIR / "step22e_c_summary.json"
TXT_OUT = OUTPUT_DIR / "step22e_c_report.txt"

TARGET_SIZE = 224
PATIENT_COHORT = "CPTAC-PDA"

records = []
errors = []
report_lines = []

def log(message=""):
    print(message)
    report_lines.append(str(message))

def get_spacing(affine):
    return np.asarray(
        nib.affines.voxel_sizes(affine),
        dtype=float
    )

def process_patient(row):
    patient_id = str(row["patient_id"])
    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    if not ct_path.is_file():
        raise FileNotFoundError(f"CT not found: {ct_path}")

    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    # Load original files.
    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    original_ct_shape = tuple(ct_img.shape)
    original_mask_shape = tuple(mask_img.shape)

    original_ct_codes = nib.aff2axcodes(ct_img.affine)
    original_mask_codes = nib.aff2axcodes(mask_img.affine)

    original_ct_spacing = get_spacing(ct_img.affine)
    original_mask_spacing = get_spacing(mask_img.affine)

    original_shape_match = (
        original_ct_shape == original_mask_shape
    )

    original_affine_match = np.allclose(
        ct_img.affine,
        mask_img.affine,
        atol=1e-5
    )

    # Reproduce Step 6 canonicalization and mask resampling.
    ct_ras = nib.as_closest_canonical(ct_img)

    mask_aligned = resample_from_to(
        mask_img,
        (ct_ras.shape, ct_ras.affine),
        order=0
    )

    ct_xyz_shape = tuple(ct_ras.shape)
    ct_xyz_spacing = get_spacing(ct_ras.affine)

    mask_xyz_shape = tuple(mask_aligned.shape)

    # Step 6 transpose: XYZ -> ZYX.
    ct_zyx_shape = (
        ct_xyz_shape[2],
        ct_xyz_shape[1],
        ct_xyz_shape[0],
    )

    mask_zyx_shape = (
        mask_xyz_shape[2],
        mask_xyz_shape[1],
        mask_xyz_shape[0],
    )

    # After transpose:
    # axis 0 = canonical axis 2 = slice axis
    # axis 1 = canonical axis 1 = in-plane Y
    # axis 2 = canonical axis 0 = in-plane X

    slice_spacing = float(ct_xyz_spacing[2])
    inplane_y_spacing = float(ct_xyz_spacing[1])
    inplane_x_spacing = float(ct_xyz_spacing[0])

    # Physical dimensions before resizing.
    fov_x_mm = ct_zyx_shape[2] * inplane_x_spacing
    fov_y_mm = ct_zyx_shape[1] * inplane_y_spacing

    # Pixel spacing after resizing to 224 x 224.
    resized_spacing_x = fov_x_mm / TARGET_SIZE
    resized_spacing_y = fov_y_mm / TARGET_SIZE

    # In-plane physical aspect ratio.
    physical_aspect_ratio = (
        max(fov_x_mm, fov_y_mm)
        / min(fov_x_mm, fov_y_mm)
    )

    spacing_ratio = (
        max(inplane_x_spacing, inplane_y_spacing)
        / min(inplane_x_spacing, inplane_y_spacing)
    )

    # How much anisotropic spacing is present.
    anisotropic_spacing = spacing_ratio > 1.10

    # Shape after Step 6 transpose.
    transpose_valid = (
        ct_zyx_shape ==
        (ct_xyz_shape[2], ct_xyz_shape[1], ct_xyz_shape[0])
    )

    # Read mask only for basic mask checks.
    mask_data = (
        mask_aligned.get_fdata(dtype=np.float32) > 0
    ).astype(np.uint8)

    mask_zyx = np.transpose(mask_data, (2, 1, 0))

    mask_slice_counts = mask_zyx.reshape(
        mask_zyx.shape[0], -1
    ).sum(axis=1)

    positive_slices = int(
        np.count_nonzero(mask_slice_counts)
    )

    mask_voxels = int(mask_zyx.sum())

    result = {
        "patient_id": patient_id,
        "cohort": str(row["cohort"]),

        "original_ct_shape": str(original_ct_shape),
        "original_mask_shape": str(original_mask_shape),

        "original_ct_axis_codes": str(original_ct_codes),
        "original_mask_axis_codes": str(original_mask_codes),

        "original_ct_spacing_x_mm": float(original_ct_spacing[0]),
        "original_ct_spacing_y_mm": float(original_ct_spacing[1]),
        "original_ct_spacing_z_mm": float(original_ct_spacing[2]),

        "original_shape_match": bool(original_shape_match),
        "original_affine_match": bool(original_affine_match),

        "canonical_ras_shape": str(ct_xyz_shape),
        "canonical_ras_axis_codes": str(
            nib.aff2axcodes(ct_ras.affine)
        ),

        "canonical_spacing_axis0_mm": float(ct_xyz_spacing[0]),
        "canonical_spacing_axis1_mm": float(ct_xyz_spacing[1]),
        "canonical_spacing_axis2_mm": float(ct_xyz_spacing[2]),

        "step6_zyx_shape": str(ct_zyx_shape),
        "step6_transpose_valid": bool(transpose_valid),

        "slice_spacing_mm": slice_spacing,
        "inplane_x_spacing_mm": inplane_x_spacing,
        "inplane_y_spacing_mm": inplane_y_spacing,

        "inplane_spacing_ratio": float(spacing_ratio),
        "anisotropic_spacing_over_1_10": bool(
            anisotropic_spacing
        ),

        "physical_fov_x_mm": float(fov_x_mm),
        "physical_fov_y_mm": float(fov_y_mm),

        "physical_aspect_ratio": float(
            physical_aspect_ratio
        ),

        "resized_target_pixels": TARGET_SIZE,
        "resized_pixel_spacing_x_mm": float(
            resized_spacing_x
        ),
        "resized_pixel_spacing_y_mm": float(
            resized_spacing_y
        ),

        "resized_pixel_spacing_ratio": float(
            max(resized_spacing_x, resized_spacing_y)
            / min(resized_spacing_x, resized_spacing_y)
        ),

        "mask_shape_after_alignment": str(mask_zyx_shape),
        "mask_positive_slices": positive_slices,
        "mask_positive_voxels": mask_voxels,

        "ct_path": str(ct_path),
        "mask_path": str(mask_path),
    }

    return result

# ============================================================
# EXECUTION
# ============================================================

log("=" * 75)
log("STEP 22E-C: COHORT-WIDE IN-PLANE GEOMETRY AUDIT")
log("=" * 75)

try:
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)

    df = pd.read_csv(MANIFEST, low_memory=False)

    required = [
        "patient_id",
        "cohort",
        "ct_path",
        "pancreas_mask_path",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing manifest columns: {missing}")

    cohort_df = df[
        df["cohort"].astype(str).str.strip()
        == PATIENT_COHORT
    ].copy()

    cohort_df = cohort_df.drop_duplicates(
        subset=["patient_id"]
    )

    log(f"Manifest records: {len(df)}")
    log(f"CPTAC-PDA patients: {len(cohort_df)}")
    log(f"Target resize: {TARGET_SIZE} x {TARGET_SIZE}")

    for index, (_, row) in enumerate(
        cohort_df.iterrows(), start=1
    ):
        patient_id = str(row["patient_id"])

        print(
            f"\n[{index:02d}/{len(cohort_df)}] "
            f"{patient_id}",
            flush=True
        )

        try:
            result = process_patient(row)
            records.append(result)

            print(
                f"  Shape: {result['step6_zyx_shape']} | "
                f"Slice spacing: {result['slice_spacing_mm']:.4f} mm | "
                f"In-plane: "
                f"{result['inplane_x_spacing_mm']:.4f} x "
                f"{result['inplane_y_spacing_mm']:.4f} mm | "
                f"Ratio: {result['inplane_spacing_ratio']:.3f}"
            )

        except Exception as exc:
            errors.append({
                "patient_id": patient_id,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            print(f"  ERROR: {exc}")

    result_df = pd.DataFrame(records)

    if len(result_df):
        result_df.to_csv(CSV_OUT, index=False)

    log("\n" + "=" * 75)
    log("1. EXECUTION SUMMARY")
    log("=" * 75)

    log(f"Patients expected: {len(cohort_df)}")
    log(f"Patients completed: {len(records)}")
    log(f"Patients failed: {len(errors)}")

    if len(result_df):
        log("\n" + "=" * 75)
        log("2. IN-PLANE SPACING SUMMARY")
        log("=" * 75)

        for column in [
            "inplane_x_spacing_mm",
            "inplane_y_spacing_mm",
            "slice_spacing_mm",
            "inplane_spacing_ratio",
            "physical_fov_x_mm",
            "physical_fov_y_mm",
            "physical_aspect_ratio",
            "resized_pixel_spacing_x_mm",
            "resized_pixel_spacing_y_mm",
        ]:
            values = result_df[column].dropna()

            log(
                f"{column}: "
                f"median={values.median():.5f}, "
                f"min={values.min():.5f}, "
                f"max={values.max():.5f}"
            )

        log("\n" + "=" * 75)
        log("3. ANISOTROPY COUNTS")
        log("=" * 75)

        anisotropic_count = int(
            result_df[
                "anisotropic_spacing_over_1_10"
            ].sum()
        )

        log(
            "Patients with in-plane spacing ratio > 1.10: "
            f"{anisotropic_count}/{len(result_df)}"
        )

        log(
            "Patients with spacing ratio <= 1.10: "
            f"{len(result_df) - anisotropic_count}/{len(result_df)}"
        )

        log("\n" + "=" * 75)
        log("4. HIGHEST IN-PLANE SPACING RATIOS")
        log("=" * 75)

        top = result_df.sort_values(
            "inplane_spacing_ratio",
            ascending=False
        ).head(10)

        for _, r in top.iterrows():
            log(
                f"{r['patient_id']}: "
                f"ratio={r['inplane_spacing_ratio']:.4f}, "
                f"spacing="
                f"{r['inplane_x_spacing_mm']:.4f} x "
                f"{r['inplane_y_spacing_mm']:.4f} mm, "
                f"FOV="
                f"{r['physical_fov_x_mm']:.1f} x "
                f"{r['physical_fov_y_mm']:.1f} mm"
            )

        log("\n" + "=" * 75)
        log("5. C3L_02109 REFERENCE")
        log("=" * 75)

        reference = result_df[
            result_df["patient_id"] == "C3L_02109"
        ]

        if len(reference):
            r = reference.iloc[0]

            log(f"Shape: {r['step6_zyx_shape']}")
            log(
                f"In-plane spacing: "
                f"{r['inplane_x_spacing_mm']:.5f} x "
                f"{r['inplane_y_spacing_mm']:.5f} mm"
            )
            log(
                f"Spacing ratio: "
                f"{r['inplane_spacing_ratio']:.5f}"
            )
            log(
                f"Physical FOV: "
                f"{r['physical_fov_x_mm']:.2f} x "
                f"{r['physical_fov_y_mm']:.2f} mm"
            )

    summary = {
        "step": "22E-C",
        "status": (
            "COMPLETED"
            if len(records) == len(cohort_df)
            and len(errors) == 0
            else "COMPLETED_WITH_ERRORS"
        ),
        "cohort": PATIENT_COHORT,
        "patients_expected": int(len(cohort_df)),
        "patients_completed": int(len(records)),
        "patients_failed": int(len(errors)),
        "target_size": TARGET_SIZE,
        "anisotropy_threshold": 1.10,
        "anisotropic_patient_count": (
            int(result_df[
                "anisotropic_spacing_over_1_10"
            ].sum())
            if len(result_df) else None
        ),
        "errors": errors,
        "outputs": {
            "csv": str(CSV_OUT),
            "json": str(JSON_OUT),
            "report": str(TXT_OUT),
        },
        "source_images_modified": False,
        "source_masks_modified": False,
        "patient_bags_modified": False,
        "checkpoints_modified": False,
    }

    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log("\n" + "=" * 75)
    log("6. LIMITATIONS")
    log("=" * 75)

    log("1. This audit characterizes geometry; it does not correct it.")
    log("2. Spacing ratio measures physical pixel anisotropy.")
    log("3. It does not independently establish anatomical correctness.")
    log("4. It does not compare original source images with model predictions.")
    log("5. It does not establish clinical impact on model performance.")
    log("6. The 1.10 threshold is a diagnostic flag, not a clinical standard.")
    log("7. No preprocessing or model retraining is performed.")

    log("\n" + "=" * 75)
    log("OUTPUTS")
    log("=" * 75)

    log(f"CSV: {CSV_OUT}")
    log(f"JSON: {JSON_OUT}")
    log(f"Report: {TXT_OUT}")

    log(f"\nFINAL STATUS: {summary['status']}")

except Exception as exc:
    summary = {
        "step": "22E-C",
        "status": "FAILED",
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }

    log("\nFATAL ERROR")
    log(str(exc))
    log(traceback.format_exc())

    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

finally:
    TXT_OUT.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

print("\nSTEP22E-C execution finished.")