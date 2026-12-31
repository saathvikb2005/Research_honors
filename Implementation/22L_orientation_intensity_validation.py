
# ============================================================
# STEP 22L — ORIENTATION AND INTENSITY VALIDATION
# ============================================================
# Read-only validation of Step22K resampled volumes.
#
# Checks:
# 1. Source and resampled NIfTI geometry
# 2. Source and resampled physical-coordinate correspondence
# 3. Pancreas-mask physical bounding boxes
# 4. CT intensity distributions
# 5. Resampled volume orientation metadata
#
# Does not modify source data, masks, bags or checkpoints.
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
    / "step22l_orientation_intensity_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENTS = [
    "C3L_00395",
    "C3L_02109",
    "PANCREAS_0001",
    "PANCREAS_0012",
]

SPACING_MM = 1.8
RNG = np.random.default_rng(42)

def load_volume(path):
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)

    return img, data

def mask_world_bounds(mask, affine):
    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        return None

    # Use voxel-centre coordinates.
    world = nib.affines.apply_affine(affine, coords)

    return {
        "x_min": float(world[:, 0].min()),
        "x_max": float(world[:, 0].max()),
        "y_min": float(world[:, 1].min()),
        "y_max": float(world[:, 1].max()),
        "z_min": float(world[:, 2].min()),
        "z_max": float(world[:, 2].max()),
    }

def sample_world_points(mask, affine, max_points=5000):
    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        return np.empty((0, 3))

    if len(coords) > max_points:
        indices = RNG.choice(
            len(coords),
            size=max_points,
            replace=False
        )
        coords = coords[indices]

    return nib.affines.apply_affine(affine, coords)

def nearest_voxel_indices(world_points, affine, shape):
    inverse = np.linalg.inv(affine)

    voxels = nib.affines.apply_affine(
        inverse,
        world_points
    )

    voxels = np.rint(voxels).astype(int)

    valid = np.ones(len(voxels), dtype=bool)

    for axis in range(3):
        valid &= voxels[:, axis] >= 0
        valid &= voxels[:, axis] < shape[axis]

    return voxels, valid

def intensity_summary(data):
    finite = data[np.isfinite(data)]

    if len(finite) == 0:
        raise RuntimeError("No finite CT values")

    return {
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "q01": float(np.percentile(finite, 1)),
        "q05": float(np.percentile(finite, 5)),
        "q25": float(np.percentile(finite, 25)),
        "median": float(np.median(finite)),
        "q75": float(np.percentile(finite, 75)),
        "q95": float(np.percentile(finite, 95)),
        "q99": float(np.percentile(finite, 99)),
        "unique_rounded_4dp": int(
            len(np.unique(np.round(finite, 4)))
        ),
        "fraction_zero": float(np.mean(finite == 0)),
    }

def validate_patient(patient_id):

    patient_dir = STEP22K_DIR / patient_id

    source_ct_path = (
        patient_dir / "ct_source.nii.gz"
    )

    source_mask_path = (
        patient_dir / "pancreas_mask_source.nii.gz"
    )

    resampled_ct_path = (
        patient_dir / "ct_resampled_1p8mm_RAS.nii.gz"
    )

    resampled_mask_path = (
        patient_dir
        / "pancreas_mask_resampled_1p8mm_RAS.nii.gz"
    )

    # Step22K may not have saved source NIfTI files.
    # Never substitute an assumed filename.
    missing = [
        p for p in [
            source_ct_path,
            source_mask_path,
            resampled_ct_path,
            resampled_mask_path,
        ]
        if not p.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required files missing:\n"
            + "\n".join(str(p) for p in missing)
            + "\nCheck the actual Step22K output filenames."
        )

    source_img, source_ct = load_volume(source_ct_path)
    source_mask_img, source_mask_data = load_volume(
        source_mask_path
    )

    resampled_img, resampled_ct = load_volume(
        resampled_ct_path
    )

    resampled_mask_img, resampled_mask_data = load_volume(
        resampled_mask_path
    )

    source_mask = source_mask_data > 0.5
    resampled_mask = resampled_mask_data > 0.5

    if source_ct.shape != source_mask.shape:
        raise RuntimeError(
            "Source CT/mask shape mismatch"
        )

    if resampled_ct.shape != resampled_mask.shape:
        raise RuntimeError(
            "Resampled CT/mask shape mismatch"
        )

    if not np.array_equal(
        source_img.affine,
        source_mask_img.affine
    ):
        raise RuntimeError(
            "Source CT and mask affines differ"
        )

    if not np.array_equal(
        resampled_img.affine,
        resampled_mask_img.affine
    ):
        raise RuntimeError(
            "Resampled CT and mask affines differ"
        )

    source_codes = nib.aff2axcodes(source_img.affine)
    resampled_codes = nib.aff2axcodes(
        resampled_img.affine
    )

    resampled_spacing = nib.affines.voxel_sizes(
        resampled_img.affine
    )

    # Verify the requested isotropic spacing.
    spacing_error = float(
        np.max(np.abs(resampled_spacing - SPACING_MM))
    )

    # Compare physical mask bounds.
    source_bounds = mask_world_bounds(
        source_mask,
        source_img.affine
    )

    resampled_bounds = mask_world_bounds(
        resampled_mask,
        resampled_img.affine
    )

    # Map source mask voxel centres to world coordinates,
    # then locate them in the resampled grid.
    source_world = sample_world_points(
        source_mask,
        source_img.affine
    )

    target_voxels, valid = nearest_voxel_indices(
        source_world,
        resampled_img.affine,
        resampled_mask.shape
    )

    valid_voxels = target_voxels[valid]

    if len(valid_voxels):
        matched = resampled_mask[
            valid_voxels[:, 0],
            valid_voxels[:, 1],
            valid_voxels[:, 2]
        ]

        source_mask_retention = float(
            np.mean(matched)
        )
    else:
        source_mask_retention = 0.0

    # Resampled CT intensity distribution.
    source_stats = intensity_summary(source_ct)
    resampled_stats = intensity_summary(resampled_ct)

    result = {
        "patient_id": patient_id,
        "source_shape": str(source_ct.shape),
        "resampled_shape": str(resampled_ct.shape),
        "source_axis_codes": str(source_codes),
        "resampled_axis_codes": str(resampled_codes),
        "resampled_spacing_x": float(resampled_spacing[0]),
        "resampled_spacing_y": float(resampled_spacing[1]),
        "resampled_spacing_z": float(resampled_spacing[2]),
        "spacing_max_error_mm": spacing_error,
        "source_mask_voxels": int(source_mask.sum()),
        "resampled_mask_voxels": int(resampled_mask.sum()),
        "source_mask_retention_sampled": (
            source_mask_retention
        ),
    }

    for key, value in source_stats.items():
        result["source_" + key] = value

    for key, value in resampled_stats.items():
        result["resampled_" + key] = value

    for key, value in source_bounds.items():
        result["source_mask_" + key] = value

    for key, value in resampled_bounds.items():
        result["resampled_mask_" + key] = value

    print("\n" + "=" * 65)
    print("PATIENT:", patient_id)
    print("=" * 65)

    print("Source axis codes:", source_codes)
    print("Resampled axis codes:", resampled_codes)
    print("Resampled spacing:", resampled_spacing)
    print("Source shape:", source_ct.shape)
    print("Resampled shape:", resampled_ct.shape)

    print("\nSource intensity:", source_stats)
    print("Resampled intensity:", resampled_stats)

    print(
        "\nSampled source-mask correspondence:",
        f"{source_mask_retention:.4f}"
    )

    print("Source mask bounds:", source_bounds)
    print("Resampled mask bounds:", resampled_bounds)

    return result

def main():

    print("=" * 70)
    print("STEP22L — ORIENTATION AND INTENSITY VALIDATION")
    print("=" * 70)

    records = []
    errors = []

    for patient_id in PATIENTS:

        try:
            records.append(
                validate_patient(patient_id)
            )

        except Exception as exc:
            errors.append({
                "patient_id": patient_id,
                "error": str(exc),
                "traceback": traceback.format_exc()
            })

            print("\nFAILED:", patient_id)
            print(exc)

    results_df = pd.DataFrame(records)

    results_df.to_csv(
        OUTPUT_DIR / "step22l_patient_results.csv",
        index=False
    )

    errors_df = pd.DataFrame(errors)

    errors_df.to_csv(
        OUTPUT_DIR / "step22l_errors.csv",
        index=False
    )

    summary = {
        "step": "22L",
        "patients_requested": len(PATIENTS),
        "patients_completed": len(records),
        "patients_failed": len(errors),
        "resampling_spacing_mm": SPACING_MM,
        "output_directory": str(OUTPUT_DIR),
        "interpretation": (
            "This audit checks saved source/resampled geometry "
            "and intensity metadata. It does not establish "
            "clinical anatomical correctness."
        )
    }

    with open(
        OUTPUT_DIR / "step22l_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 70)
    print("STEP22L SUMMARY")
    print("=" * 70)

    print("Completed:", len(records))
    print("Failed:", len(errors))
    print("Output:", OUTPUT_DIR)

    print("\nIMPORTANT:")
    print(
        "Do not approve the harmonization pipeline based "
        "only on this numerical audit."
    )

if __name__ == "__main__":
    main()