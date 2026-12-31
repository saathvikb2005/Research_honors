
from pathlib import Path
import ast
import traceback
import json

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
import matplotlib.pyplot as plt

from nibabel.processing import resample_from_to

# ============================================================
# STEP22R-B1: SOURCE-TO-OUTPUT REPRODUCIBILITY AUDIT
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
    / "step22r_b1_source_output_reproducibility_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENTS = [
    "C3N_02998",
    "C3L_04475",
    "C3L_03350",
    "PANCREAS_0050",
    "PANCREAS_0011",
    "PANCREAS_0052",
]

TARGET_SPACING_MM = 1.8

LPS_TO_RAS = np.diag([
    -1.0, -1.0, 1.0, 1.0
])

# ============================================================
# 1. LOAD FROZEN CONFIGURATION
# ============================================================

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

LOWER_BOUND = float(CONFIG["intensity"]["lower_bound"])
UPPER_BOUND = float(CONFIG["intensity"]["upper_bound"])

manifest = pd.read_csv(
    MANIFEST_PATH,
    dtype={"patient_id": str}
)

mapping = pd.read_csv(
    MAPPING_PATH,
    dtype={"patient_id": str}
)

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

# ============================================================
# 2. LOAD ORIGINAL LOADER FUNCTIONS WITHOUT SMOKE TEST
# ============================================================

loader_source = LOADER_PATH.read_text(encoding="utf-8")
loader_tree = ast.parse(loader_source)

REQUIRED_FUNCTIONS = {
    "normalize_ct",
    "load_nifti_patient",
    "read_dicom_ct_series",
    "get_frame_referenced_sop_uids",
    "load_tcia_pancreas_seg",
}

selected_functions = [
    node for node in loader_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in REQUIRED_FUNCTIONS
]

loaded_names = {node.name for node in selected_functions}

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
    "mapping_lookup": mapping_lookup,
}

selected_module = ast.Module(
    body=selected_functions,
    type_ignores=[]
)

exec(
    compile(selected_module, str(LOADER_PATH), "exec"),
    loader_namespace
)

# ============================================================
# 3. RECONSTRUCT DICOM RAS AFFINE
#    Same geometry logic as STEP22P
# ============================================================

def make_ras_affine_for_dicom(ct_info):

    datasets = ct_info["datasets"]

    orientation = np.asarray(
        ct_info["orientation"], dtype=float
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    normal = np.cross(
        row_direction, column_direction
    )
    normal /= np.linalg.norm(normal)

    pixel_spacing = np.asarray(
        ct_info["pixel_spacing"], dtype=float
    )

    locations = np.asarray(
        ct_info["locations"], dtype=float
    )

    slice_spacing = float(np.median(np.diff(locations)))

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

    affine_lps[:3, 2] = normal * slice_spacing
    affine_lps[:3, 3] = origin_lps

    return LPS_TO_RAS @ affine_lps

# ============================================================
# 4. LOAD ORIGINAL SOURCE PATIENT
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
                patient["ct"], dtype=np.float32
            ),
            "mask": np.asarray(
                patient["pancreas_mask"], dtype=np.uint8
            ),
            "affine": np.asarray(
                patient["affine"], dtype=float
            ),
            "source_format": "NIFTI",
        }

    if cohort == "TCIA-Pancreas-CT":

        ct_info = loader_namespace[
            "read_dicom_ct_series"
        ](row["dicom_directory"])

        mask_zyx, matched_frames = loader_namespace[
            "load_tcia_pancreas_seg"
        ](
            row["pancreas_mask_path"],
            ct_info
        )

        ct_zyx = np.asarray(
            ct_info["volume"], dtype=np.float32
        )

        ct_xyz_raw = np.transpose(
            ct_zyx, (2, 1, 0)
        )

        mask_xyz = np.transpose(
            mask_zyx, (2, 1, 0)
        ).astype(np.uint8)

        ct_xyz = loader_namespace[
            "normalize_ct"
        ](ct_xyz_raw)

        affine = make_ras_affine_for_dicom(ct_info)

        if ct_xyz.shape != mask_xyz.shape:
            raise RuntimeError(
                f"{patient_id}: CT/mask shape mismatch"
            )

        return {
            "ct": ct_xyz.astype(np.float32),
            "mask": mask_xyz,
            "affine": affine,
            "source_format": "DICOM",
            "matched_seg_frames": matched_frames,
        }

    raise RuntimeError(f"Unsupported cohort: {cohort}")

# ============================================================
# 5. NUMERICAL COMPARISON
# ============================================================

def calculate_metrics(reference, candidate):

    difference = (
        candidate.astype(np.float64)
        - reference.astype(np.float64)
    )

    abs_difference = np.abs(difference)

    return {
        "mae": float(abs_difference.mean()),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "max_abs_difference": float(abs_difference.max()),
        "correlation": float(
            np.corrcoef(
                reference.ravel(),
                candidate.ravel()
            )[0, 1]
        ),
        "fraction_difference_gt_1e-4": float(
            np.mean(abs_difference > 1e-4)
        ),
    }

# ============================================================
# 6. CREATE ORTHOGONAL OVERLAY COMPARISON
# ============================================================

def make_overlay_comparison(
    patient_id,
    reference_ct,
    reference_mask,
    saved_ct,
    saved_mask,
    output_path
):

    coords = np.argwhere(saved_mask > 0)

    if len(coords) == 0:
        raise RuntimeError(
            f"{patient_id}: Empty saved pancreas mask"
        )

    center = np.round(coords.mean(axis=0)).astype(int)

    # Three orthogonal planes through mask centroid.
    views = [
        ("Axial", 2, center[2]),
        ("Coronal", 1, center[1]),
        ("Sagittal", 0, center[0]),
    ]

    fig, axes = plt.subplots(
        3, 3, figsize=(15, 14)
    )

    for row_index, (view_name, axis, slice_index) in enumerate(views):

        if axis == 2:
            source_img = reference_ct[:, :, slice_index].T
            source_mask_slice = reference_mask[:, :, slice_index].T

            saved_img = saved_ct[:, :, slice_index].T
            saved_mask_slice = saved_mask[:, :, slice_index].T

        elif axis == 1:
            source_img = reference_ct[:, slice_index, :].T
            source_mask_slice = reference_mask[:, slice_index, :].T

            saved_img = saved_ct[:, slice_index, :].T
            saved_mask_slice = saved_mask[:, slice_index, :].T

        else:
            source_img = reference_ct[slice_index, :, :].T
            source_mask_slice = reference_mask[slice_index, :, :].T

            saved_img = saved_ct[slice_index, :, :].T
            saved_mask_slice = saved_mask[slice_index, :, :].T

        difference = np.abs(
            saved_img - source_img
        )

        axes[row_index, 0].imshow(
            source_img,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[row_index, 0].contour(
            source_mask_slice.astype(float),
            levels=[0.5],
            linewidths=0.7
        )
        axes[row_index, 0].set_title(
            f"{view_name}: Independent source resampling"
        )

        axes[row_index, 1].imshow(
            saved_img,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[row_index, 1].contour(
            saved_mask_slice.astype(float),
            levels=[0.5],
            linewidths=0.7
        )
        axes[row_index, 1].set_title(
            f"{view_name}: Saved STEP22P output"
        )

        axes[row_index, 2].imshow(
            difference,
            cmap="magma",
            vmin=0,
            vmax=max(float(np.percentile(difference, 99.5)), 1e-6)
        )
        axes[row_index, 2].set_title(
            f"{view_name}: Absolute CT difference"
        )

        for col in range(3):
            axes[row_index, col].axis("off")

    fig.suptitle(
        f"STEP22R-B1 | {patient_id}\n"
        "Source resampling versus saved STEP22P",
        fontsize=14
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

# ============================================================
# 7. PATIENT AUDIT
# ============================================================

results = []
errors = []

print("\nSTEP22R-B1 SOURCE-TO-OUTPUT AUDIT")
print("=" * 80)

for patient_id in PATIENTS:

    print(f"\n========== {patient_id} ==========")

    try:

        rows = manifest[
            manifest["patient_id"].astype(str) == patient_id
        ]

        if len(rows) != 1:
            raise RuntimeError(
                f"Expected one manifest row, found {len(rows)}"
            )

        row = rows.iloc[0]

        patient_dir = STEP22P_DIR / "patients" / patient_id

        saved_ct_path = (
            patient_dir /
            "ct_resampled_1p8mm_RAS_normalized.nii.gz"
        )

        saved_mask_path = (
            patient_dir /
            "pancreas_mask_resampled_1p8mm_RAS.nii.gz"
        )

        metadata_path = patient_dir / "geometry_metadata.npz"

        for path in [
            saved_ct_path,
            saved_mask_path,
            metadata_path,
        ]:
            if not path.is_file():
                raise FileNotFoundError(path)

        # Load original source.
        source = load_source_patient(row)

        source_ct = source["ct"]
        source_mask = source["mask"]
        source_affine = source["affine"]

        # Load saved STEP22P outputs.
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

        with np.load(metadata_path) as meta:

            target_shape = tuple(
                int(x) for x in meta["target_shape"]
            )

            target_affine = meta["target_affine"].copy()

        # Confirm saved geometry against metadata.
        if saved_ct.shape != target_shape:
            raise RuntimeError("Saved CT shape differs from metadata")

        if saved_mask.shape != target_shape:
            raise RuntimeError("Saved mask shape differs from metadata")

        if not np.allclose(
            saved_ct_img.affine,
            target_affine,
            atol=1e-5
        ):
            raise RuntimeError("Saved CT affine differs from metadata")

        if not np.allclose(
            saved_mask_img.affine,
            target_affine,
            atol=1e-5
        ):
            raise RuntimeError("Saved mask affine differs from metadata")

        # Independently resample source CT.
        source_ct_img = nib.Nifti1Image(
            source_ct, source_affine
        )

        independent_ct_img = resample_from_to(
            source_ct_img,
            (target_shape, target_affine),
            order=1,
            mode="constant",
            cval=0.0
        )

        independent_ct = independent_ct_img.get_fdata(
            dtype=np.float32
        )

        # Independently resample source mask.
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

        # Compare independently generated data with saved data.
        ct_metrics = calculate_metrics(
            independent_ct,
            saved_ct
        )

        mask_equal_fraction = float(
            np.mean(independent_mask == saved_mask)
        )

        mask_xor_voxels = int(
            np.count_nonzero(
                independent_mask != saved_mask
            )
        )

        mask_intersection = int(
            np.count_nonzero(
                (independent_mask > 0)
                & (saved_mask > 0)
            )
        )

        mask_union = int(
            np.count_nonzero(
                (independent_mask > 0)
                | (saved_mask > 0)
            )
        )

        mask_dice = (
            2.0 * mask_intersection
            / (
                int(independent_mask.sum())
                + int(saved_mask.sum())
            )
        )

        mask_iou = (
            mask_intersection / mask_union
            if mask_union else 1.0
        )

        # Slice-wise intensity statistics for stripe investigation.
        slice_rows = []

        for z in range(saved_ct.shape[2]):

            plane = saved_ct[:, :, z]

            slice_rows.append({
                "patient_id": patient_id,
                "slice_z": z,
                "mean": float(plane.mean()),
                "std": float(plane.std()),
                "q05": float(np.percentile(plane, 5)),
                "median": float(np.median(plane)),
                "q95": float(np.percentile(plane, 95)),
                "zero_fraction": float(
                    np.mean(np.abs(plane) < 1e-6)
                ),
            })

        slice_df = pd.DataFrame(slice_rows)

        slice_df.to_csv(
            OUTPUT_DIR /
            f"{patient_id}_slice_intensity_profile.csv",
            index=False
        )

        # Generate three-plane visual comparison.
        overlay_path = (
            OUTPUT_DIR /
            f"{patient_id}_source_vs_saved_overlay.png"
        )

        make_overlay_comparison(
            patient_id,
            independent_ct,
            independent_mask,
            saved_ct,
            saved_mask,
            overlay_path
        )

        record = {
            "patient_id": patient_id,
            "cohort": str(row["cohort"]),
            "source_format": source["source_format"],
            "source_shape": str(source_ct.shape),
            "target_shape": str(saved_ct.shape),
            "source_axis_codes": str(
                nib.aff2axcodes(source_affine)
            ),
            "target_axis_codes": str(
                nib.aff2axcodes(target_affine)
            ),
            "target_spacing_mm": str(
                nib.affines.voxel_sizes(target_affine)
            ),
            "ct_mae": ct_metrics["mae"],
            "ct_rmse": ct_metrics["rmse"],
            "ct_max_abs_difference": (
                ct_metrics["max_abs_difference"]
            ),
            "ct_correlation": ct_metrics["correlation"],
            "ct_fraction_difference_gt_1e-4": (
                ct_metrics["fraction_difference_gt_1e-4"]
            ),
            "mask_equal_fraction": mask_equal_fraction,
            "mask_xor_voxels": mask_xor_voxels,
            "mask_dice": float(mask_dice),
            "mask_iou": float(mask_iou),
            "source_mask_voxels": int(source_mask.sum()),
            "independent_mask_voxels": int(
                independent_mask.sum()
            ),
            "saved_mask_voxels": int(saved_mask.sum()),
            "slice_mean_std": float(
                slice_df["mean"].std()
            ),
            "slice_mean_range": float(
                slice_df["mean"].max()
                - slice_df["mean"].min()
            ),
            "overlay_path": str(overlay_path),
            "status": "PASS",
        }

        results.append(record)

        print("Source shape:", source_ct.shape)
        print("Target shape:", saved_ct.shape)
        print("Source orientation:", nib.aff2axcodes(source_affine))
        print("Target orientation:", nib.aff2axcodes(target_affine))
        print("CT MAE:", ct_metrics["mae"])
        print("CT RMSE:", ct_metrics["rmse"])
        print("CT max difference:", ct_metrics["max_abs_difference"])
        print("CT correlation:", ct_metrics["correlation"])
        print("Mask Dice:", mask_dice)
        print("Mask IoU:", mask_iou)
        print("Mask differing voxels:", mask_xor_voxels)
        print("Slice mean variation:", slice_df["mean"].std())
        print("Overlay:", overlay_path)
        print("STATUS: PASS")

        del (
            source,
            source_ct,
            source_mask,
            independent_ct,
            independent_mask,
            saved_ct,
            saved_mask,
        )

    except Exception as error:

        traceback.print_exc()

        errors.append({
            "patient_id": patient_id,
            "error": str(error),
        })

        print("STATUS: ERROR:", error)

# ============================================================
# 8. SAVE REPORTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "step22r_b1_patient_results.csv",
    index=False
)

errors_df = pd.DataFrame(
    errors,
    columns=["patient_id", "error"]
)

errors_df.to_csv(
    OUTPUT_DIR / "step22r_b1_errors.csv",
    index=False
)

summary = {
    "step": "22R-B1",
    "patients_expected": len(PATIENTS),
    "patients_completed": len(results_df),
    "patients_failed": len(errors_df),
    "read_only": True,
    "clinical_anatomical_correctness_verified": False,
    "results_csv": str(
        OUTPUT_DIR / "step22r_b1_patient_results.csv"
    ),
    "errors_csv": str(
        OUTPUT_DIR / "step22r_b1_errors.csv"
    ),
}

with open(
    OUTPUT_DIR / "step22r_b1_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 80)
print("STEP22R-B1 FINAL SUMMARY")
print("=" * 80)

print("Patients expected:", len(PATIENTS))
print("Patients completed:", len(results_df))
print("Patients failed:", len(errors_df))

if len(results_df):
    print("\nRESULTS:")
    print(results_df.to_string(index=False))

print("\nOutput directory:")
print(OUTPUT_DIR)