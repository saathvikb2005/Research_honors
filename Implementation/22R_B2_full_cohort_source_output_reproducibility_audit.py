
from pathlib import Path
import ast
import traceback
import json
import gc
import time

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
import matplotlib.pyplot as plt

from nibabel.processing import resample_from_to

# ============================================================
# STEP22R-B2: FULL-COHORT SOURCE-TO-OUTPUT REPRODUCIBILITY
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

LOADER_PATH = ROOT / "04_build_patient_volume_loader.py"

MANIFEST_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

MAPPING_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

CONFIG_PATH = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

STEP22P_DIR = (
    ROOT / "results" / "model_development"
    / "step22p_full_cohort_physical_space_harmonization"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22r_b2_full_cohort_source_output_reproducibility_audit"
)

PATIENT_OUTPUT_DIR = OUTPUT_DIR / "patient_overlays"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PATIENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SPACING_MM = 1.8

EXPECTED_COUNTS = {
    "CPTAC-PDA": 42,
    "TCIA-Pancreas-CT": 80
}

EXPECTED_TOTAL = 122

# Set False if you want to run the numerical audit first
# and generate visual overlays in a separate step.
SAVE_OVERLAYS = True

LPS_TO_RAS = np.diag([
    -1.0, -1.0, 1.0, 1.0
])

start_time = time.time()

np.set_printoptions(
    precision=6,
    suppress=True
)

# ============================================================
# 1. VALIDATE INPUT FILES
# ============================================================

print("=" * 85)
print("STEP22R-B2 - FULL-COHORT REPRODUCIBILITY AUDIT")
print("=" * 85)

required_paths = [
    LOADER_PATH,
    MANIFEST_PATH,
    MAPPING_PATH,
    CONFIG_PATH,
    STEP22P_DIR
]

for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(
            f"Required input not found: {path}"
        )

print("All required input paths exist.")

# ============================================================
# 2. LOAD FROZEN CONFIGURATION AND MANIFEST
# ============================================================

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as file:
    CONFIG = json.load(file)

LOWER_BOUND = float(
    CONFIG["intensity"]["lower_bound"]
)

UPPER_BOUND = float(
    CONFIG["intensity"]["upper_bound"]
)

if UPPER_BOUND <= LOWER_BOUND:
    raise RuntimeError("Invalid frozen intensity bounds.")

manifest = pd.read_csv(
    MANIFEST_PATH,
    dtype={"patient_id": str}
)

mapping = pd.read_csv(
    MAPPING_PATH,
    dtype={"patient_id": str}
)

manifest["patient_id"] = (
    manifest["patient_id"].astype(str)
)

manifest = manifest[
    manifest["cohort"].isin(EXPECTED_COUNTS)
].copy()

manifest = manifest.sort_values(
    ["cohort", "patient_id"]
).reset_index(drop=True)

if manifest["patient_id"].duplicated().any():
    duplicates = manifest.loc[
        manifest["patient_id"].duplicated(keep=False),
        "patient_id"
    ].tolist()

    raise RuntimeError(
        f"Duplicate patient IDs in manifest: {duplicates}"
    )

if len(manifest) != EXPECTED_TOTAL:
    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL} patients, "
        f"found {len(manifest)}."
    )

actual_counts = manifest["cohort"].value_counts().to_dict()

for cohort, expected in EXPECTED_COUNTS.items():
    actual = int(actual_counts.get(cohort, 0))

    if actual != expected:
        raise RuntimeError(
            f"{cohort}: expected {expected}, found {actual}."
        )

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

print("\nCOHORT VERIFIED")

for cohort, expected in EXPECTED_COUNTS.items():
    print(f"{cohort}: {actual_counts.get(cohort, 0)}")

print("Total patients:", len(manifest))
print("Frozen intensity bounds:", LOWER_BOUND, UPPER_BOUND)

# ============================================================
# 3. LOAD ORIGINAL LOADER FUNCTIONS WITHOUT SMOKE TEST
# ============================================================

loader_source = LOADER_PATH.read_text(
    encoding="utf-8"
)

loader_tree = ast.parse(loader_source)

REQUIRED_FUNCTIONS = {
    "normalize_ct",
    "load_nifti_patient",
    "read_dicom_ct_series",
    "get_frame_referenced_sop_uids",
    "load_tcia_pancreas_seg"
}

selected_functions = [
    node
    for node in loader_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in REQUIRED_FUNCTIONS
]

loaded_names = {
    node.name for node in selected_functions
}

missing = REQUIRED_FUNCTIONS - loaded_names

if missing:
    raise RuntimeError(
        f"Missing original loader functions: {sorted(missing)}"
    )

loader_namespace = {
    "Path": Path,
    "np": np,
    "pd": pd,
    "nib": nib,
    "pydicom": pydicom,
    "resample_from_to": resample_from_to,
    "LOWER_BOUND": LOWER_BOUND,
    "UPPER_BOUND": UPPER_BOUND,
    "mapping_lookup": mapping_lookup
}

selected_module = ast.Module(
    body=selected_functions,
    type_ignores=[]
)

exec(
    compile(
        selected_module,
        str(LOADER_PATH),
        "exec"
    ),
    loader_namespace
)

print("\nOriginal patient-loader functions loaded.")

# ============================================================
# 4. RECONSTRUCT DICOM RAS AFFINE
#    Same geometry logic as STEP22P / STEP22R-B1
# ============================================================

def make_ras_affine_for_dicom(ct_info):

    datasets = ct_info["datasets"]

    if len(datasets) < 2:
        raise RuntimeError(
            "At least two DICOM slices are required."
        )

    orientation = np.asarray(
        ct_info["orientation"],
        dtype=float
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    normal = np.cross(
        row_direction,
        column_direction
    )

    normal_norm = np.linalg.norm(normal)

    if normal_norm < 1e-8:
        raise RuntimeError(
            "Invalid DICOM slice normal."
        )

    normal /= normal_norm

    pixel_spacing = np.asarray(
        ct_info["pixel_spacing"],
        dtype=float
    )

    locations = np.asarray(
        ct_info["locations"],
        dtype=float
    )

    differences = np.diff(locations)

    if len(differences) == 0 or np.any(differences <= 0):
        raise RuntimeError(
            "Invalid DICOM slice ordering."
        )

    slice_spacing = float(
        np.median(differences)
    )

    origin_lps = np.asarray(
        datasets[0].ImagePositionPatient,
        dtype=float
    )

    affine_lps = np.eye(4)

    affine_lps[:3, 0] = (
        row_direction * pixel_spacing[1]
    )

    affine_lps[:3, 1] = (
        column_direction * pixel_spacing[0]
    )

    affine_lps[:3, 2] = (
        normal * slice_spacing
    )

    affine_lps[:3, 3] = origin_lps

    return LPS_TO_RAS @ affine_lps

# ============================================================
# 5. LOAD ORIGINAL SOURCE PATIENT
# ============================================================

def load_source_patient(row):

    cohort = str(row["cohort"])
    patient_id = str(row["patient_id"])

    if cohort == "CPTAC-PDA":

        patient = loader_namespace[
            "load_nifti_patient"
        ](row)

        return {
            "ct": np.asarray(
                patient["ct"],
                dtype=np.float32
            ),
            "mask": np.asarray(
                patient["pancreas_mask"],
                dtype=np.uint8
            ),
            "affine": np.asarray(
                patient["affine"],
                dtype=float
            ),
            "source_format": "NIFTI"
        }

    elif cohort == "TCIA-Pancreas-CT":

        ct_info = loader_namespace[
            "read_dicom_ct_series"
        ](
            row["dicom_directory"]
        )

        mask_zyx, matched_frames = loader_namespace[
            "load_tcia_pancreas_seg"
        ](
            row["pancreas_mask_path"],
            ct_info
        )

        ct_zyx = np.asarray(
            ct_info["volume"],
            dtype=np.float32
        )

        ct_xyz_raw = np.transpose(
            ct_zyx,
            (2, 1, 0)
        )

        mask_xyz = np.transpose(
            mask_zyx,
            (2, 1, 0)
        ).astype(np.uint8)

        # Apply the original frozen normalization exactly once.
        ct_xyz = loader_namespace[
            "normalize_ct"
        ](ct_xyz_raw)

        affine = make_ras_affine_for_dicom(ct_info)

        if ct_xyz.shape != mask_xyz.shape:
            raise RuntimeError(
                f"{patient_id}: CT/mask shape mismatch."
            )

        return {
            "ct": ct_xyz.astype(np.float32),
            "mask": mask_xyz,
            "affine": affine,
            "source_format": "DICOM",
            "matched_seg_frames": matched_frames
        }

    else:
        raise RuntimeError(
            f"Unsupported cohort: {cohort}"
        )

# ============================================================
# 6. NUMERICAL COMPARISON
# ============================================================

def calculate_metrics(reference, candidate):

    if reference.shape != candidate.shape:
        raise RuntimeError(
            f"Array shape mismatch: "
            f"{reference.shape} vs {candidate.shape}"
        )

    if not np.isfinite(reference).all():
        raise RuntimeError(
            "Reference array contains non-finite values."
        )

    if not np.isfinite(candidate).all():
        raise RuntimeError(
            "Candidate array contains non-finite values."
        )

    difference = (
        candidate.astype(np.float64)
        - reference.astype(np.float64)
    )

    abs_difference = np.abs(difference)

    ref_flat = reference.ravel().astype(np.float64)
    cand_flat = candidate.ravel().astype(np.float64)

    if (
        np.std(ref_flat) < 1e-12
        or np.std(cand_flat) < 1e-12
    ):
        correlation = np.nan
    else:
        correlation = float(
            np.corrcoef(ref_flat, cand_flat)[0, 1]
        )

    return {
        "mae": float(abs_difference.mean()),
        "rmse": float(
            np.sqrt(np.mean(difference ** 2))
        ),
        "max_abs_difference": float(
            abs_difference.max()
        ),
        "correlation": correlation,
        "fraction_difference_gt_1e-4": float(
            np.mean(abs_difference > 1e-4)
        )
    }

def calculate_mask_metrics(reference, candidate):

    reference = reference > 0
    candidate = candidate > 0

    if reference.shape != candidate.shape:
        raise RuntimeError("Mask shape mismatch.")

    intersection = int(
        np.count_nonzero(reference & candidate)
    )

    union = int(
        np.count_nonzero(reference | candidate)
    )

    reference_count = int(reference.sum())
    candidate_count = int(candidate.sum())

    denominator = reference_count + candidate_count

    dice = (
        2.0 * intersection / denominator
        if denominator else 1.0
    )

    iou = (
        intersection / union
        if union else 1.0
    )

    differing_voxels = int(
        np.count_nonzero(reference != candidate)
    )

    return {
        "mask_dice": float(dice),
        "mask_iou": float(iou),
        "mask_equal_fraction": float(
            np.mean(reference == candidate)
        ),
        "mask_differing_voxels": differing_voxels,
        "reference_mask_voxels": reference_count,
        "candidate_mask_voxels": candidate_count
    }

# ============================================================
# 7. OPTIONAL THREE-PLANE OVERLAY
# ============================================================

def make_overlay(
    patient_id,
    independent_ct,
    independent_mask,
    saved_ct,
    saved_mask,
    output_path
):

    coords = np.argwhere(saved_mask > 0)

    if len(coords) == 0:
        raise RuntimeError(
            f"{patient_id}: Empty saved pancreas mask."
        )

    center = np.round(
        coords.mean(axis=0)
    ).astype(int)

    views = [
        ("Axial", 2, center[2]),
        ("Coronal", 1, center[1]),
        ("Sagittal", 0, center[0])
    ]

    fig, axes = plt.subplots(
        3, 3,
        figsize=(15, 14)
    )

    for row_index, (view_name, axis, index) in enumerate(views):

        if axis == 2:
            source_img = independent_ct[:, :, index].T
            source_mask = independent_mask[:, :, index].T
            saved_img = saved_ct[:, :, index].T
            saved_mask_slice = saved_mask[:, :, index].T

        elif axis == 1:
            source_img = independent_ct[:, index, :].T
            source_mask = independent_mask[:, index, :].T
            saved_img = saved_ct[:, index, :].T
            saved_mask_slice = saved_mask[:, index, :].T

        else:
            source_img = independent_ct[index, :, :].T
            source_mask = independent_mask[index, :, :].T
            saved_img = saved_ct[index, :, :].T
            saved_mask_slice = saved_mask[index, :, :].T

        difference = np.abs(
            saved_img - source_img
        )

        axes[row_index, 0].imshow(
            source_img,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        if np.any(source_mask):
            axes[row_index, 0].contour(
                source_mask.astype(float),
                levels=[0.5],
                linewidths=0.7
            )

        axes[row_index, 0].set_title(
            f"{view_name}: Independent source"
        )

        axes[row_index, 1].imshow(
            saved_img,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        if np.any(saved_mask_slice):
            axes[row_index, 1].contour(
                saved_mask_slice.astype(float),
                levels=[0.5],
                linewidths=0.7
            )

        axes[row_index, 1].set_title(
            f"{view_name}: Saved STEP22P"
        )

        axes[row_index, 2].imshow(
            difference,
            cmap="magma",
            vmin=0,
            vmax=max(
                float(np.percentile(difference, 99.5)),
                1e-6
            )
        )

        axes[row_index, 2].set_title(
            f"{view_name}: Absolute difference"
        )

        for column in range(3):
            axes[row_index, column].axis("off")

    fig.suptitle(
        f"STEP22R-B2 | {patient_id}",
        fontsize=14
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)

# ============================================================
# 8. FULL-COHORT PATIENT AUDIT
# ============================================================

results = []
errors = []

print("\nStarting full-cohort audit...")
print("Patients:", EXPECTED_TOTAL)

for patient_number, row in manifest.iterrows():

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])

    print("\n" + "-" * 75)
    print(
        f"[{patient_number + 1}/{EXPECTED_TOTAL}] "
        f"{patient_id} | {cohort}"
    )

    try:

        patient_dir = (
            STEP22P_DIR / "patients" / patient_id
        )

        saved_ct_path = (
            patient_dir
            / "ct_resampled_1p8mm_RAS_normalized.nii.gz"
        )

        saved_mask_path = (
            patient_dir
            / "pancreas_mask_resampled_1p8mm_RAS.nii.gz"
        )

        metadata_path = (
            patient_dir / "geometry_metadata.npz"
        )

        for path in [
            saved_ct_path,
            saved_mask_path,
            metadata_path
        ]:
            if not path.is_file():
                raise FileNotFoundError(path)

        # Reconstruct original source.
        source = load_source_patient(row)

        source_ct = source["ct"]
        source_mask = source["mask"]
        source_affine = source["affine"]

        if source_ct.ndim != 3 or source_mask.ndim != 3:
            raise RuntimeError(
                "Source CT/mask must be 3D."
            )

        if source_ct.shape != source_mask.shape:
            raise RuntimeError(
                "Source CT and mask shapes differ."
            )

        if not np.isfinite(source_ct).all():
            raise RuntimeError(
                "Source CT contains non-finite values."
            )

        if int(source_mask.sum()) == 0:
            raise RuntimeError(
                "Source pancreas mask is empty."
            )

        # Load saved STEP22P files.
        saved_ct_img = nib.load(str(saved_ct_path))
        saved_mask_img = nib.load(str(saved_mask_path))

        saved_ct = saved_ct_img.get_fdata(
            dtype=np.float32
        )

        saved_mask = (
            saved_mask_img.get_fdata(
                dtype=np.float32
            ) > 0.5
        ).astype(np.uint8)

        with np.load(metadata_path) as metadata:

            target_shape = tuple(
                int(x)
                for x in metadata["target_shape"]
            )

            target_affine = (
                metadata["target_affine"].copy()
            )

            metadata_source_shape = tuple(
                int(x)
                for x in metadata["source_shape"]
            )

            metadata_source_affine = (
                metadata["source_affine"].copy()
            )

        # ----------------------------------------------------
        # Saved geometry integrity
        # ----------------------------------------------------

        if saved_ct.shape != target_shape:
            raise RuntimeError(
                "Saved CT shape differs from metadata."
            )

        if saved_mask.shape != target_shape:
            raise RuntimeError(
                "Saved mask shape differs from metadata."
            )

        if metadata_source_shape != source_ct.shape:
            raise RuntimeError(
                "Reconstructed source shape differs "
                "from STEP22P source metadata."
            )

        if not np.allclose(
            saved_ct_img.affine,
            target_affine,
            atol=1e-5
        ):
            raise RuntimeError(
                "Saved CT affine differs from metadata."
            )

        if not np.allclose(
            saved_mask_img.affine,
            target_affine,
            atol=1e-5
        ):
            raise RuntimeError(
                "Saved mask affine differs from metadata."
            )

        if not np.allclose(
            source_affine,
            metadata_source_affine,
            atol=1e-4
        ):
            raise RuntimeError(
                "Reconstructed source affine differs "
                "from STEP22P source affine metadata."
            )

        if not np.isfinite(saved_ct).all():
            raise RuntimeError(
                "Saved CT contains non-finite values."
            )

        # ----------------------------------------------------
        # Independent CT resampling
        # ----------------------------------------------------

        source_ct_img = nib.Nifti1Image(
            source_ct,
            source_affine
        )

        independent_ct_img = resample_from_to(
            source_ct_img,
            (target_shape, target_affine),
            order=1,
            mode="constant",
            cval=0.0
        )

        independent_ct = (
            independent_ct_img.get_fdata(
                dtype=np.float32
            )
        )

        # ----------------------------------------------------
        # Independent mask resampling
        # ----------------------------------------------------

        source_mask_img = nib.Nifti1Image(
            source_mask.astype(np.uint8),
            source_affine
        )

        independent_mask_img = resample_from_to(
            source_mask_img,
            (target_shape, target_affine),
            order=0,
            mode="constant",
            cval=0.0
        )

        independent_mask = (
            independent_mask_img.get_fdata(
                dtype=np.float32
            ) > 0.5
        ).astype(np.uint8)

        # ----------------------------------------------------
        # Numerical comparison
        # ----------------------------------------------------

        ct_metrics = calculate_metrics(
            independent_ct,
            saved_ct
        )

        mask_metrics = calculate_mask_metrics(
            independent_mask,
            saved_mask
        )

        target_spacing = (
            nib.affines.voxel_sizes(target_affine)
        )

        target_axis_codes = (
            nib.aff2axcodes(target_affine)
        )

        # ----------------------------------------------------
        # Slice intensity profile
        # ----------------------------------------------------

        slice_rows = []

        for z in range(saved_ct.shape[2]):

            plane = saved_ct[:, :, z]

            slice_rows.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "slice_z": z,
                "mean": float(plane.mean()),
                "std": float(plane.std()),
                "q05": float(np.percentile(plane, 5)),
                "median": float(np.median(plane)),
                "q95": float(np.percentile(plane, 95)),
                "zero_fraction": float(
                    np.mean(np.abs(plane) < 1e-6)
                )
            })

        slice_df = pd.DataFrame(slice_rows)

        slice_df.to_csv(
            OUTPUT_DIR
            / f"{patient_id}_slice_intensity_profile.csv",
            index=False
        )

        # ----------------------------------------------------
        # Visual comparison
        # ----------------------------------------------------

        overlay_path = ""

        if SAVE_OVERLAYS:

            overlay_path = str(
                PATIENT_OUTPUT_DIR
                / f"{patient_id}_source_vs_saved.png"
            )

            make_overlay(
                patient_id,
                independent_ct,
                independent_mask,
                saved_ct,
                saved_mask,
                overlay_path
            )

        # ----------------------------------------------------
        # Patient result
        # ----------------------------------------------------

        record = {
            "patient_id": patient_id,
            "cohort": cohort,
            "source_format": source["source_format"],

            "source_shape": str(source_ct.shape),
            "target_shape": str(saved_ct.shape),

            "source_axis_codes": str(
                nib.aff2axcodes(source_affine)
            ),

            "target_axis_codes": str(
                target_axis_codes
            ),

            "target_spacing_mm": str(
                target_spacing
            ),

            "ct_mae": ct_metrics["mae"],
            "ct_rmse": ct_metrics["rmse"],
            "ct_max_abs_difference": (
                ct_metrics["max_abs_difference"]
            ),
            "ct_correlation": (
                ct_metrics["correlation"]
            ),
            "ct_fraction_difference_gt_1e-4": (
                ct_metrics["fraction_difference_gt_1e-4"]
            ),

            "mask_dice": mask_metrics["mask_dice"],
            "mask_iou": mask_metrics["mask_iou"],
            "mask_equal_fraction": (
                mask_metrics["mask_equal_fraction"]
            ),
            "mask_differing_voxels": (
                mask_metrics["mask_differing_voxels"]
            ),

            "source_mask_voxels": int(source_mask.sum()),

            "independent_mask_voxels": (
                mask_metrics["reference_mask_voxels"]
            ),

            "saved_mask_voxels": (
                mask_metrics["candidate_mask_voxels"]
            ),

            "slice_mean_std": float(
                slice_df["mean"].std()
            ),

            "slice_mean_range": float(
                slice_df["mean"].max()
                - slice_df["mean"].min()
            ),

            "overlay_path": overlay_path,
            "status": "PASS"
        }

        results.append(record)

        print("CT MAE:", record["ct_mae"])
        print("CT RMSE:", record["ct_rmse"])
        print("CT max difference:", record["ct_max_abs_difference"])
        print("CT correlation:", record["ct_correlation"])
        print("Mask Dice:", record["mask_dice"])
        print("Mask IoU:", record["mask_iou"])
        print(
            "Mask differing voxels:",
            record["mask_differing_voxels"]
        )
        print("STATUS: PASS")

        # Release large arrays before next patient.
        del (
            source,
            source_ct,
            source_mask,
            source_ct_img,
            source_mask_img,
            independent_ct_img,
            independent_mask_img,
            independent_ct,
            independent_mask,
            saved_ct_img,
            saved_mask_img,
            saved_ct,
            saved_mask,
            slice_df,
            slice_rows
        )

        gc.collect()

    except Exception as error:

        traceback.print_exc()

        errors.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(error)
        })

        print("STATUS: ERROR:", error)

        gc.collect()

# ============================================================
# 9. SAVE PATIENT-LEVEL RESULTS AND ERRORS
# ============================================================

results_df = pd.DataFrame(results)

errors_df = pd.DataFrame(
    errors,
    columns=[
        "patient_id",
        "cohort",
        "error"
    ]
)

results_path = (
    OUTPUT_DIR / "step22r_b2_patient_results.csv"
)

errors_path = (
    OUTPUT_DIR / "step22r_b2_errors.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

errors_df.to_csv(
    errors_path,
    index=False
)

# ============================================================
# 10. COHORT-WISE SUMMARY
# ============================================================

cohort_summary = []

for cohort, expected in EXPECTED_COUNTS.items():

    cohort_df = results_df[
        results_df["cohort"] == cohort
    ].copy()

    cohort_errors = errors_df[
        errors_df["cohort"] == cohort
    ]

    summary_row = {
        "cohort": cohort,
        "patients_expected": expected,
        "patients_passed": len(cohort_df),
        "patients_failed": len(cohort_errors)
    }

    metric_columns = [
        "ct_mae",
        "ct_rmse",
        "ct_max_abs_difference",
        "ct_correlation",
        "mask_dice",
        "mask_iou",
        "mask_equal_fraction",
        "mask_differing_voxels"
    ]

    for column in metric_columns:

        if len(cohort_df):
            summary_row[f"mean_{column}"] = float(
                cohort_df[column].mean()
            )

            summary_row[f"max_{column}"] = float(
                cohort_df[column].max()
            )

        else:
            summary_row[f"mean_{column}"] = np.nan
            summary_row[f"max_{column}"] = np.nan

    cohort_summary.append(summary_row)

cohort_summary_df = pd.DataFrame(
    cohort_summary
)

cohort_summary_path = (
    OUTPUT_DIR / "step22r_b2_cohort_summary.csv"
)

cohort_summary_df.to_csv(
    cohort_summary_path,
    index=False
)

# ============================================================
# 11. OVERALL SUMMARY
# ============================================================

passed = int(len(results_df))
failed = int(len(errors_df))

elapsed = time.time() - start_time

summary = {
    "step": "22R-B2",

    "description": (
        "Full-cohort independent source-to-STEP22P "
        "reproducibility audit."
    ),

    "patients_expected": EXPECTED_TOTAL,
    "patients_completed": passed,
    "patients_failed": failed,

    "cohort_expected_counts": EXPECTED_COUNTS,

    "cohort_completed_counts": {
        cohort: int(
            len(
                results_df[
                    results_df["cohort"] == cohort
                ]
            )
        )
        for cohort in EXPECTED_COUNTS
    },

    "target_coordinate_system": "RAS",
    "target_spacing_mm": TARGET_SPACING_MM,

    "ct_interpolation": "linear",
    "mask_interpolation": "nearest_neighbour",

    "intensity_lower_bound": LOWER_BOUND,
    "intensity_upper_bound": UPPER_BOUND,

    "overlays_generated": SAVE_OVERLAYS,

    "read_only": True,

    "source_data_modified": False,
    "step22p_outputs_modified": False,
    "patient_bags_modified": False,
    "model_checkpoints_modified": False,

    "reproducibility_complete": bool(
        passed == EXPECTED_TOTAL and failed == 0
    ),

    "clinical_anatomical_correctness_verified": False,
    "tumour_coverage_verified": False,
    "cross_dataset_clinical_equivalence_established": False,

    "elapsed_seconds": float(elapsed),

    "output_directory": str(OUTPUT_DIR),

    "reports": {
        "patient_results": str(results_path),
        "errors": str(errors_path),
        "cohort_summary": str(cohort_summary_path)
    }
}

summary_path = (
    OUTPUT_DIR / "step22r_b2_summary.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        summary,
        file,
        indent=4
    )

# ============================================================
# 12. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 85)
print("STEP22R-B2 FINAL SUMMARY")
print("=" * 85)

print("Patients expected:", EXPECTED_TOTAL)
print("Patients completed:", passed)
print("Patients failed:", failed)

print("\nCOHORT SUMMARY")

if len(cohort_summary_df):
    print(
        cohort_summary_df.to_string(index=False)
    )

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated reports:")
print("1. step22r_b2_patient_results.csv")
print("2. step22r_b2_errors.csv")
print("3. step22r_b2_cohort_summary.csv")
print("4. step22r_b2_summary.json")
print("5. Individual slice intensity profiles")
print("6. Patient overlays:", SAVE_OVERLAYS)

print("\nElapsed seconds:", round(elapsed, 2))

if passed == EXPECTED_TOTAL and failed == 0:

    print(
        "\nSTEP22R-B2 FULL-COHORT REPRODUCIBILITY "
        "AUDIT COMPLETED."
    )

    print(
        "Manual anatomical and clinical quality review "
        "is still required."
    )

else:

    print(
        "\nSTEP22R-B2 INCOMPLETE: "
        "Review the errors CSV before drawing conclusions."
    )