
# ============================================================
# STEP 22L — SAVED GEOMETRY, ORIENTATION AND INTENSITY AUDIT
# ============================================================
# Read-only audit of Step22K outputs.
#
# Validates:
# 1. Saved NIfTI affine against metadata target_affine
# 2. Saved CT and pancreas-mask grid alignment
# 3. RAS orientation and isotropic spacing
# 4. Saved volume dimensions
# 5. Mask integrity and physical bounding box
# 6. Resampled CT intensity distribution
#
# IMPORTANT:
# Original source CT and masks were not saved by Step22K.
# Therefore this script cannot perform direct source-to-target
# voxel intensity or anatomical correspondence comparisons.
#
# No source files, patient bags or checkpoints are modified.
# ============================================================

from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib


ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

STEP22K_DIR = (
    ROOT / "results" / "model_development"
    / "step22k_physical_space_resampling_pilot"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22l_saved_geometry_orientation_intensity_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENTS = [
    "C3L_00395",
    "C3L_02109",
    "PANCREAS_0001",
    "PANCREAS_0012",
]

EXPECTED_SPACING = 1.8
AFFINE_ATOL = 1e-4
RNG = np.random.default_rng(42)


def physical_bounds(mask, affine):

    coords = np.argwhere(mask)

    if len(coords) == 0:
        return None

    world = nib.affines.apply_affine(
        affine,
        coords
    )

    return {
        "x_min_mm": float(world[:, 0].min()),
        "x_max_mm": float(world[:, 0].max()),
        "y_min_mm": float(world[:, 1].min()),
        "y_max_mm": float(world[:, 1].max()),
        "z_min_mm": float(world[:, 2].min()),
        "z_max_mm": float(world[:, 2].max()),
    }


def intensity_statistics(volume):

    values = volume[np.isfinite(volume)]

    if values.size == 0:
        raise RuntimeError("No finite CT values")

    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "q01": float(np.percentile(values, 1)),
        "q05": float(np.percentile(values, 5)),
        "q25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "q75": float(np.percentile(values, 75)),
        "q95": float(np.percentile(values, 95)),
        "q99": float(np.percentile(values, 99)),
        "fraction_zero": float(np.mean(values == 0)),
        "unique_rounded_4dp": int(
            len(np.unique(np.round(values, 4)))
        ),
    }


def inspect_patient(patient_id):

    print("\n" + "=" * 75)
    print("PATIENT:", patient_id)
    print("=" * 75)

    patient_dir = STEP22K_DIR / patient_id

    ct_path = (
        patient_dir / "ct_resampled_1p8mm_RAS.nii.gz"
    )

    mask_path = (
        patient_dir
        / "pancreas_mask_resampled_1p8mm_RAS.nii.gz"
    )

    metadata_path = patient_dir / "geometry_metadata.npz"

    for path in [ct_path, mask_path, metadata_path]:
        if not path.is_file():
            raise FileNotFoundError(path)

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    ct = ct_img.get_fdata(dtype=np.float32)
    mask_values = mask_img.get_fdata(dtype=np.float32)

    mask = mask_values > 0.5

    with np.load(metadata_path, allow_pickle=False) as meta:

        required = {
            "source_affine",
            "target_affine",
            "source_shape",
            "target_shape",
            "target_spacing_mm",
        }

        missing = required.difference(meta.files)

        if missing:
            raise RuntimeError(
                f"Missing metadata keys: {sorted(missing)}"
            )

        source_affine = meta["source_affine"].copy()
        target_affine = meta["target_affine"].copy()
        source_shape = meta["source_shape"].copy()
        target_shape = meta["target_shape"].copy()
        target_spacing = meta["target_spacing_mm"].copy()

    # --------------------------------------------------------
    # 1. GRID VALIDATION
    # --------------------------------------------------------

    shape_match = (
        ct.shape == tuple(target_shape)
        and mask.shape == tuple(target_shape)
    )

    affine_match = np.allclose(
        ct_img.affine,
        target_affine,
        atol=AFFINE_ATOL
    )

    mask_affine_match = np.allclose(
        mask_img.affine,
        target_affine,
        atol=AFFINE_ATOL
    )

    ct_mask_affine_match = np.allclose(
        ct_img.affine,
        mask_img.affine,
        atol=AFFINE_ATOL
    )

    # --------------------------------------------------------
    # 2. ORIENTATION AND SPACING
    # --------------------------------------------------------

    axis_codes = nib.aff2axcodes(ct_img.affine)

    actual_spacing = nib.affines.voxel_sizes(
        ct_img.affine
    )

    spacing_error = float(
        np.max(
            np.abs(actual_spacing - EXPECTED_SPACING)
        )
    )

    spacing_pass = spacing_error < 1e-4

    orientation_pass = axis_codes == ("R", "A", "S")

    # --------------------------------------------------------
    # 3. MASK VALIDATION
    # --------------------------------------------------------

    mask_binary = np.unique(mask_values)

    mask_voxels = int(mask.sum())

    mask_bounds = physical_bounds(
        mask,
        mask_img.affine
    )

    mask_finite = bool(
        np.isfinite(mask_values).all()
    )

    # --------------------------------------------------------
    # 4. INTENSITY VALIDATION
    # --------------------------------------------------------

    stats = intensity_statistics(ct)

    ct_finite = bool(np.isfinite(ct).all())

    # --------------------------------------------------------
    # 5. SOURCE/TARGET GEOMETRY METADATA
    # --------------------------------------------------------

    source_spacing = nib.affines.voxel_sizes(
        source_affine
    )

    source_axis_codes = nib.aff2axcodes(
        source_affine
    )

    target_metadata_axis_codes = nib.aff2axcodes(
        target_affine
    )

    # --------------------------------------------------------
    # 6. REPORT
    # --------------------------------------------------------

    print("\nSOURCE METADATA")
    print("Source shape:", source_shape)
    print("Source spacing:", source_spacing)
    print("Source axis codes:", source_axis_codes)
    print("Source affine:\n", source_affine)

    print("\nTARGET METADATA")
    print("Target shape:", target_shape)
    print("Target spacing:", target_spacing)
    print("Target metadata axis codes:",
          target_metadata_axis_codes)

    print("\nSAVED NIFTI")
    print("CT shape:", ct.shape)
    print("Mask shape:", mask.shape)
    print("NIfTI axis codes:", axis_codes)
    print("Actual spacing:", actual_spacing)

    print("\nGRID CHECKS")
    print("Shape match:", shape_match)
    print("CT affine matches metadata:", affine_match)
    print("Mask affine matches metadata:", mask_affine_match)
    print("CT/mask affine match:", ct_mask_affine_match)

    print("\nMASK")
    print("Mask voxels:", mask_voxels)
    print("Unique mask values:", mask_binary)
    print("Mask finite:", mask_finite)
    print("Physical bounds:", mask_bounds)

    print("\nINTENSITY")
    for key, value in stats.items():
        print(f"{key}: {value}")

    result = {
        "patient_id": patient_id,
        "source_shape": str(tuple(source_shape)),
        "target_shape": str(tuple(target_shape)),
        "saved_ct_shape": str(ct.shape),
        "saved_mask_shape": str(mask.shape),
        "source_axis_codes": str(source_axis_codes),
        "saved_axis_codes": str(axis_codes),
        "target_axis_codes": str(target_metadata_axis_codes),
        "spacing_x": float(actual_spacing[0]),
        "spacing_y": float(actual_spacing[1]),
        "spacing_z": float(actual_spacing[2]),
        "spacing_error_mm": spacing_error,
        "shape_match": bool(shape_match),
        "ct_affine_match": bool(affine_match),
        "mask_affine_match": bool(mask_affine_match),
        "ct_mask_affine_match": bool(ct_mask_affine_match),
        "orientation_pass": bool(orientation_pass),
        "spacing_pass": bool(spacing_pass),
        "mask_voxels": mask_voxels,
        "mask_finite": mask_finite,
        "ct_finite": ct_finite,
        "mask_bounds": json.dumps(mask_bounds),
    }

    result.update({
        "intensity_" + key: value
        for key, value in stats.items()
    })

    result["geometry_pass"] = bool(
        shape_match
        and affine_match
        and mask_affine_match
        and ct_mask_affine_match
        and orientation_pass
        and spacing_pass
    )

    result["data_integrity_pass"] = bool(
        mask_voxels > 0
        and mask_finite
        and ct_finite
    )

    return result


def main():

    print("=" * 75)
    print("STEP22L — SAVED GEOMETRY AND INTENSITY AUDIT")
    print("=" * 75)

    records = []
    errors = []

    for patient_id in PATIENTS:

        try:
            records.append(
                inspect_patient(patient_id)
            )

        except Exception as exc:

            errors.append({
                "patient_id": patient_id,
                "error": str(exc),
                "traceback": traceback.format_exc()
            })

            print("\nPATIENT FAILED:", patient_id)
            print(exc)

    results = pd.DataFrame(records)
    error_df = pd.DataFrame(errors)

    results.to_csv(
        OUTPUT_DIR / "step22l_patient_results.csv",
        index=False
    )

    error_df.to_csv(
        OUTPUT_DIR / "step22l_errors.csv",
        index=False
    )

    summary = {
        "step": "22L",
        "patients_requested": len(PATIENTS),
        "patients_completed": len(records),
        "patients_failed": len(errors),
        "geometry_pass_count": (
            int(results["geometry_pass"].sum())
            if len(results) else 0
        ),
        "data_integrity_pass_count": (
            int(results["data_integrity_pass"].sum())
            if len(results) else 0
        ),
        "original_source_volumes_available": False,
        "direct_source_intensity_comparison": False,
        "clinical_anatomical_correctness_verified": False,
        "output_directory": str(OUTPUT_DIR),
    }

    with open(
        OUTPUT_DIR / "step22l_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 75)
    print("STEP22L FINAL SUMMARY")
    print("=" * 75)

    print(json.dumps(summary, indent=4))

    print("\nIMPORTANT LIMITATION:")
    print(
        "This audit verifies saved target geometry and "
        "intensity properties. It cannot prove source-to-target "
        "anatomical or intensity preservation."
    )


if __name__ == "__main__":
    main()
 