from pathlib import Path
import ast
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
import matplotlib.pyplot as plt

from nibabel.processing import resample_from_to

# ============================================================
# STEP 22N - CORRECTED PHYSICAL-SPACE RESAMPLING PILOT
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

# NEW OUTPUT DIRECTORY. DO NOT CHANGE TO THE 22K DIRECTORY.
OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22n_corrected_physical_space_resampling_pilot"
)

PILOT_PATIENTS = [
    "C3L_00395",
    "C3L_02109",
    "PANCREAS_0001",
    "PANCREAS_0012",
]

TARGET_SPACING_MM = 1.8

# DICOM coordinates: LPS
# Target coordinates: RAS
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.set_printoptions(precision=5, suppress=True)

# ============================================================
# 1. LOAD ORIGINAL LOADER FUNCTIONS
# ============================================================

print("=" * 80)
print("STEP 22N - CORRECTED PHYSICAL-SPACE RESAMPLING PILOT")
print("=" * 80)

if not LOADER_PATH.is_file():
    raise FileNotFoundError(
        f"Original loader not found: {LOADER_PATH}"
    )

if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(
        f"Manifest not found: {MANIFEST_PATH}"
    )

if not MAPPING_PATH.is_file():
    raise FileNotFoundError(
        f"TCIA mapping audit not found: {MAPPING_PATH}"
    )

if not CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Frozen preprocessing configuration not found: {CONFIG_PATH}"
    )

source_code = LOADER_PATH.read_text(encoding="utf-8")
tree = ast.parse(source_code)

function_names = {
    "normalize_ct",
    "load_nifti_patient",
    "read_dicom_ct_series",
    "get_frame_referenced_sop_uids",
    "load_tcia_pancreas_seg",
    "load_tcia_patient",
}

function_nodes = [
    node
    for node in tree.body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    and node.name in function_names
]

found = {node.name for node in function_nodes}
missing = function_names - found

if missing:
    raise RuntimeError(
        f"Required loader functions missing: {sorted(missing)}"
    )

manifest = pd.read_csv(MANIFEST_PATH)
mapping = pd.read_csv(MAPPING_PATH)

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

# Load frozen intensity settings.
config = json.loads(
    CONFIG_PATH.read_text(encoding="utf-8")
)

LOWER_BOUND = float(
    config["intensity"]["lower_bound"]
)

UPPER_BOUND = float(
    config["intensity"]["upper_bound"]
)

if not LOWER_BOUND < UPPER_BOUND:
    raise ValueError(
        "Invalid frozen intensity bounds."
    )

namespace = {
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

module = ast.Module(
    body=function_nodes,
    type_ignores=[]
)

exec(
    compile(module, str(LOADER_PATH), "exec"),
    namespace
)

print("Original loader functions loaded:", sorted(found))
print("Frozen lower bound:", LOWER_BOUND)
print("Frozen upper bound:", UPPER_BOUND)
print("Target spacing:", TARGET_SPACING_MM, "mm")
print("Target coordinate system: RAS")

# ============================================================
# 2. INTENSITY NORMALIZATION AND VALIDATION
# ============================================================

def validate_normalized_ct(ct, patient_id, stage):

    ct = np.asarray(ct, dtype=np.float32)

    if ct.ndim != 3:
        raise RuntimeError(
            f"{patient_id}: {stage} CT is not 3D."
        )

    if not np.isfinite(ct).all():
        raise RuntimeError(
            f"{patient_id}: {stage} CT contains non-finite values."
        )

    minimum = float(ct.min())
    maximum = float(ct.max())

    tolerance = 1e-5

    if minimum < -tolerance or maximum > 1.0 + tolerance:
        raise RuntimeError(
            f"{patient_id}: {stage} CT outside [0,1]. "
            f"Minimum={minimum}, Maximum={maximum}"
        )

    return {
        "minimum": minimum,
        "maximum": maximum,
        "mean": float(ct.mean()),
        "std": float(ct.std()),
        "q01": float(np.quantile(ct, 0.01)),
        "q05": float(np.quantile(ct, 0.05)),
        "q25": float(np.quantile(ct, 0.25)),
        "median": float(np.quantile(ct, 0.50)),
        "q75": float(np.quantile(ct, 0.75)),
        "q95": float(np.quantile(ct, 0.95)),
        "q99": float(np.quantile(ct, 0.99)),
        "zero_fraction": float(np.mean(ct == 0)),
    }

def normalize_tcia_once(ct):

    """
    TCIA DICOM loader returns calibrated CT values.
    Apply the frozen normalization exactly once.
    """

    ct = np.asarray(ct, dtype=np.float32)

    if not np.isfinite(ct).all():
        raise RuntimeError(
            "Raw TCIA CT contains non-finite values."
        )

    ct = namespace["normalize_ct"](ct)

    return np.asarray(ct, dtype=np.float32)

# ============================================================
# 3. PHYSICAL GEOMETRY HELPERS
# ============================================================

def dicom_ras_affine(ct_info):

    """
    DICOM loader array order: Z,Y,X.
    Affine voxel order: X,Y,Z.
    DICOM patient coordinates: LPS.
    Returned affine coordinates: RAS.
    """

    datasets = ct_info["datasets"]
    locations = np.asarray(
        ct_info["locations"],
        dtype=float
    )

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

    if normal_norm == 0:
        raise RuntimeError(
            "Invalid DICOM orientation normal."
        )

    normal = normal / normal_norm

    pixel_spacing = np.asarray(
        ct_info["pixel_spacing"],
        dtype=float
    )

    slice_spacing = float(
        np.median(np.diff(locations))
    )

    if not np.isfinite(slice_spacing) or slice_spacing <= 0:
        raise RuntimeError(
            f"Invalid DICOM slice spacing: {slice_spacing}"
        )

    origin_lps = np.asarray(
        datasets[0].ImagePositionPatient,
        dtype=float
    )

    affine_lps = np.eye(4, dtype=float)

    # DICOM first IOP triplet:
    # direction of increasing columns.
    affine_lps[:3, 0] = (
        row_direction * pixel_spacing[1]
    )

    # DICOM second IOP triplet:
    # direction of increasing rows.
    affine_lps[:3, 1] = (
        column_direction * pixel_spacing[0]
    )

    affine_lps[:3, 2] = (
        normal * slice_spacing
    )

    affine_lps[:3, 3] = origin_lps

    affine_ras = LPS_TO_RAS @ affine_lps

    return affine_ras

def volume_corners(shape, affine):

    nx, ny, nz = shape

    indices = np.array([
        [0, 0, 0, 1],
        [nx - 1, 0, 0, 1],
        [0, ny - 1, 0, 1],
        [0, 0, nz - 1, 1],
        [nx - 1, ny - 1, 0, 1],
        [nx - 1, 0, nz - 1, 1],
        [0, ny - 1, nz - 1, 1],
        [nx - 1, ny - 1, nz - 1, 1],
    ], dtype=float)

    world = (affine @ indices.T).T[:, :3]

    return world

def make_common_ras_grid(shape, affine, spacing):

    corners = volume_corners(
        shape,
        affine
    )

    minimum = corners.min(axis=0)
    maximum = corners.max(axis=0)

    extent = maximum - minimum

    target_shape = (
        np.ceil(extent / spacing).astype(int) + 1
    )

    target_affine = np.eye(4, dtype=float)

    target_affine[0, 0] = spacing
    target_affine[1, 1] = spacing
    target_affine[2, 2] = spacing

    target_affine[:3, 3] = minimum

    return (
        tuple(target_shape.tolist()),
        target_affine
    )

def mask_world_extent(mask, affine):

    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        return [0.0, 0.0, 0.0]

    xyz = np.column_stack([
        coords,
        np.ones(len(coords))
    ])

    world = (affine @ xyz.T).T[:, :3]

    return (
        world.max(axis=0) - world.min(axis=0)
    ).tolist()

# ============================================================
# 4. VISUALIZATION HELPERS
# ============================================================

def create_overlay(
    ct,
    mask,
    output_path,
    patient_id,
    title
):

    areas = mask.sum(axis=(0, 1))

    if areas.max() == 0:
        raise RuntimeError(
            f"{patient_id}: Cannot create empty-mask overlay."
        )

    z_index = int(np.argmax(areas))

    image = ct[:, :, z_index].T
    segmentation = mask[:, :, z_index].T

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    ax.imshow(
        image,
        cmap="gray",
        origin="lower",
        vmin=0,
        vmax=1
    )

    masked = np.ma.masked_where(
        segmentation == 0,
        segmentation
    )

    ax.imshow(
        masked,
        cmap="autumn",
        alpha=0.45,
        origin="lower",
        interpolation="nearest"
    )

    ax.set_title(
        f"{patient_id} | {title} | axial index {z_index}"
    )

    ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

# ============================================================
# 5. LOAD PATIENTS WITH CONSISTENT INTENSITY
# ============================================================

def load_patient_with_geometry(row):

    cohort = str(row["cohort"])

    if cohort in ["CPTAC-PDA", "MSD"]:

        # This loader already applies normalize_ct().
        patient = namespace["load_nifti_patient"](row)

        ct = np.asarray(
            patient["ct"],
            dtype=np.float32
        )

        mask = np.asarray(
            patient["pancreas_mask"],
            dtype=np.uint8
        )

        affine = np.asarray(
            patient["affine"],
            dtype=float
        )

        normalization_action = (
            "Already normalized by load_nifti_patient; "
            "no second normalization applied."
        )

        if nib.aff2axcodes(affine) != ("R", "A", "S"):
            raise RuntimeError(
                f"{patient['patient_id']}: NIfTI affine is not RAS."
            )

        source_format = "NIfTI"

    elif cohort == "TCIA-Pancreas-CT":

        # Raw calibrated DICOM CT.
        ct_info = namespace["read_dicom_ct_series"](
            row["dicom_directory"]
        )

        mask, matched_frames = namespace[
            "load_tcia_pancreas_seg"
        ](
            row["pancreas_mask_path"],
            ct_info
        )

        ct_zyx = np.asarray(
            ct_info["volume"],
            dtype=np.float32
        )

        mask_zyx = np.asarray(
            mask,
            dtype=np.uint8
        )

        if ct_zyx.shape != mask_zyx.shape:
            raise RuntimeError(
                "DICOM CT and SEG shapes do not match."
            )

        # Convert Z,Y,X -> X,Y,Z.
        ct_xyz_raw = np.transpose(
            ct_zyx,
            (2, 1, 0)
        )

        mask_xyz = np.transpose(
            mask_zyx,
            (2, 1, 0)
        )

        # CRITICAL STEP 22N CORRECTION:
        # Normalize raw TCIA CT exactly once.
        ct = normalize_tcia_once(
            ct_xyz_raw
        )

        mask = mask_xyz

        affine = dicom_ras_affine(ct_info)

        normalization_action = (
            "Raw DICOM-rescaled CT normalized once using "
            "the frozen normalize_ct function."
        )

        source_format = "DICOM"

        patient = {
            "patient_id": str(row["patient_id"]),
            "cohort": cohort,
            "label": int(row["label"]),
            "ct": ct,
            "pancreas_mask": mask,
            "source_format": source_format,
            "matched_seg_frames": matched_frames,
        }

    else:
        raise ValueError(
            f"Unsupported cohort: {cohort}"
        )

    patient["ct"] = ct
    patient["pancreas_mask"] = mask
    patient["source_format"] = source_format

    return (
        patient,
        affine,
        normalization_action
    )

# ============================================================
# 6. RESAMPLING AND AUDIT
# ============================================================

results = []
intensity_records = []
errors = []

for patient_number, patient_id in enumerate(
    PILOT_PATIENTS,
    start=1
):

    print("\n" + "-" * 80)
    print(
        f"[{patient_number}/{len(PILOT_PATIENTS)}] "
        f"{patient_id}"
    )
    print("-" * 80)

    try:

        matches = manifest[
            manifest["patient_id"].astype(str) == patient_id
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one manifest row; "
                f"found {len(matches)}."
            )

        row = matches.iloc[0]

        patient, source_affine, normalization_action = (
            load_patient_with_geometry(row)
        )

        ct = np.asarray(
            patient["ct"],
            dtype=np.float32
        )

        mask = np.asarray(
            patient["pancreas_mask"],
            dtype=np.uint8
        )

        if ct.shape != mask.shape:
            raise RuntimeError(
                "Source CT and pancreas mask shapes differ."
            )

        if ct.ndim != 3:
            raise RuntimeError(
                "Expected a 3D CT volume."
            )

        if mask.sum() == 0:
            raise RuntimeError(
                "Source pancreas mask is empty."
            )

        if not set(np.unique(mask).tolist()).issubset({0, 1}):
            raise RuntimeError(
                "Source mask is not binary."
            )

        # Validate normalized source intensity.
        source_stats = validate_normalized_ct(
            ct,
            patient_id,
            "SOURCE"
        )

        # Build source images with physical geometry.
        source_img = nib.Nifti1Image(
            ct,
            source_affine
        )

        source_mask_img = nib.Nifti1Image(
            mask,
            source_affine
        )

        target_shape, target_affine = make_common_ras_grid(
            ct.shape,
            source_affine,
            TARGET_SPACING_MM
        )

        print("Cohort:", patient["cohort"])
        print("Source format:", patient["source_format"])
        print("Normalization:", normalization_action)
        print("Source shape:", ct.shape)
        print("Target shape:", target_shape)

        print(
            "Source spacing:",
            nib.affines.voxel_sizes(source_affine)
        )

        print(
            "Target spacing:",
            nib.affines.voxel_sizes(target_affine)
        )

        print(
            "Source intensity range:",
            source_stats["minimum"],
            "to",
            source_stats["maximum"]
        )

        # ----------------------------------------------------
        # CT: linear interpolation
        # ----------------------------------------------------

        resampled_ct_img = resample_from_to(
            source_img,
            (target_shape, target_affine),
            order=1,
            mode="constant",
            cval=0.0
        )

        # ----------------------------------------------------
        # MASK: nearest-neighbour interpolation
        # ----------------------------------------------------

        resampled_mask_img = resample_from_to(
            source_mask_img,
            (target_shape, target_affine),
            order=0,
            mode="constant",
            cval=0.0
        )

        resampled_ct = resampled_ct_img.get_fdata(
            dtype=np.float32
        )

        resampled_mask = (
            resampled_mask_img.get_fdata(
                dtype=np.float32
            ) > 0.5
        ).astype(np.uint8)

        # Validate resampled intensity.
        resampled_stats = validate_normalized_ct(
            resampled_ct,
            patient_id,
            "RESAMPLED"
        )

        # Validate mask.
        if resampled_mask.sum() == 0:
            raise RuntimeError(
                "Pancreas mask disappeared after resampling."
            )

        unique_mask_values = np.unique(
            resampled_mask
        ).tolist()

        if not set(unique_mask_values).issubset({0, 1}):
            raise RuntimeError(
                "Resampled mask is not binary."
            )

        # ----------------------------------------------------
        # Physical mask extent comparison
        # ----------------------------------------------------

        source_voxels = int(mask.sum())
        target_voxels = int(resampled_mask.sum())

        voxel_count_ratio = (
            100.0 * target_voxels / source_voxels
        )

        source_extent = mask_world_extent(
            mask,
            source_affine
        )

        target_extent = mask_world_extent(
            resampled_mask,
            target_affine
        )

        extent_differences = [
            float(target_extent[i] - source_extent[i])
            for i in range(3)
        ]

        # ----------------------------------------------------
        # Save patient outputs
        # ----------------------------------------------------

        patient_dir = OUTPUT_DIR / patient_id
        patient_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        create_overlay(
            ct,
            mask,
            patient_dir / "source_overlay.png",
            patient_id,
            "SOURCE NORMALIZED"
        )

        create_overlay(
            resampled_ct,
            resampled_mask,
            patient_dir / "resampled_overlay.png",
            patient_id,
            "RESAMPLED NORMALIZED"
        )

        # Save normalized resampled CT.
        nib.save(
            nib.Nifti1Image(
                resampled_ct.astype(np.float32),
                target_affine
            ),
            str(
                patient_dir
                / "ct_resampled_1p8mm_RAS_normalized.nii.gz"
            )
        )

        # Save nearest-neighbour resampled mask.
        nib.save(
            nib.Nifti1Image(
                resampled_mask.astype(np.uint8),
                target_affine
            ),
            str(
                patient_dir
                / "pancreas_mask_resampled_1p8mm_RAS.nii.gz"
            )
        )

        # Save geometry and normalization provenance.
        np.savez_compressed(
            patient_dir / "geometry_metadata.npz",
            source_affine=source_affine,
            target_affine=target_affine,
            source_shape=np.asarray(ct.shape),
            target_shape=np.asarray(target_shape),
            target_spacing_mm=np.asarray(
                [TARGET_SPACING_MM] * 3
            ),
            intensity_lower_bound=np.asarray(
                LOWER_BOUND
            ),
            intensity_upper_bound=np.asarray(
                UPPER_BOUND
            ),
            source_intensity_min=np.asarray(
                source_stats["minimum"]
            ),
            source_intensity_max=np.asarray(
                source_stats["maximum"]
            ),
            normalization_applied=np.asarray(True),
            normalization_applied_by_step22n=np.asarray(
                patient["source_format"] == "DICOM"
            ),
        )

        # ----------------------------------------------------
        # Save intensity audit rows
        # ----------------------------------------------------

        intensity_records.append({
            "patient_id": patient_id,
            "cohort": patient["cohort"],
            "source_format": patient["source_format"],
            "normalization_action": normalization_action,

            "source_min": source_stats["minimum"],
            "source_max": source_stats["maximum"],
            "source_mean": source_stats["mean"],
            "source_std": source_stats["std"],
            "source_q01": source_stats["q01"],
            "source_q05": source_stats["q05"],
            "source_q25": source_stats["q25"],
            "source_median": source_stats["median"],
            "source_q75": source_stats["q75"],
            "source_q95": source_stats["q95"],
            "source_q99": source_stats["q99"],
            "source_zero_fraction": source_stats["zero_fraction"],

            "resampled_min": resampled_stats["minimum"],
            "resampled_max": resampled_stats["maximum"],
            "resampled_mean": resampled_stats["mean"],
            "resampled_std": resampled_stats["std"],
            "resampled_q01": resampled_stats["q01"],
            "resampled_q05": resampled_stats["q05"],
            "resampled_q25": resampled_stats["q25"],
            "resampled_median": resampled_stats["median"],
            "resampled_q75": resampled_stats["q75"],
            "resampled_q95": resampled_stats["q95"],
            "resampled_q99": resampled_stats["q99"],
            "resampled_zero_fraction": resampled_stats["zero_fraction"],
        })

        # ----------------------------------------------------
        # Save main results
        # ----------------------------------------------------

        result = {
            "patient_id": patient_id,
            "cohort": patient["cohort"],
            "source_format": patient["source_format"],

            "source_shape": str(ct.shape),
            "target_shape": str(target_shape),

            "source_spacing_x_mm": float(
                nib.affines.voxel_sizes(source_affine)[0]
            ),
            "source_spacing_y_mm": float(
                nib.affines.voxel_sizes(source_affine)[1]
            ),
            "source_spacing_z_mm": float(
                nib.affines.voxel_sizes(source_affine)[2]
            ),

            "target_spacing_mm": TARGET_SPACING_MM,

            "source_mask_voxels": source_voxels,
            "resampled_mask_voxels": target_voxels,
            "mask_voxel_count_ratio_percent": voxel_count_ratio,

            "source_mask_extent_x_mm": source_extent[0],
            "source_mask_extent_y_mm": source_extent[1],
            "source_mask_extent_z_mm": source_extent[2],

            "resampled_mask_extent_x_mm": target_extent[0],
            "resampled_mask_extent_y_mm": target_extent[1],
            "resampled_mask_extent_z_mm": target_extent[2],

            "extent_difference_x_mm": extent_differences[0],
            "extent_difference_y_mm": extent_differences[1],
            "extent_difference_z_mm": extent_differences[2],

            "source_intensity_min": source_stats["minimum"],
            "source_intensity_max": source_stats["maximum"],
            "resampled_intensity_min": resampled_stats["minimum"],
            "resampled_intensity_max": resampled_stats["maximum"],

            "normalization_action": normalization_action,

            "ct_interpolation": "linear",
            "mask_interpolation": "nearest_neighbour",

            "status": "PASS",
        }

        results.append(result)

        print("Source mask voxels:", source_voxels)
        print("Resampled mask voxels:", target_voxels)

        print(
            "Source physical mask extent:",
            source_extent
        )

        print(
            "Resampled physical mask extent:",
            target_extent
        )

        print(
            "Resampled intensity range:",
            resampled_stats["minimum"],
            "to",
            resampled_stats["maximum"]
        )

        print("Status: PASS")

    except Exception as error:

        traceback.print_exc()

        errors.append({
            "patient_id": patient_id,
            "error": str(error),
        })

        results.append({
            "patient_id": patient_id,
            "status": "FAIL",
            "error": str(error),
        })

# ============================================================
# 7. SAVE AUDIT REPORTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "step22n_resampling_results.csv",
    index=False
)

pd.DataFrame(intensity_records).to_csv(
    OUTPUT_DIR / "step22n_intensity_audit.csv",
    index=False
)

pd.DataFrame(errors).to_csv(
    OUTPUT_DIR / "step22n_errors.csv",
    index=False
)

# ============================================================
# 8. FINAL SUMMARY
# ============================================================

passed = int(
    (results_df["status"] == "PASS").sum()
)

failed = int(
    (results_df["status"] == "FAIL").sum()
)

summary = {
    "step": "22N",

    "description": (
        "Corrected physical-space resampling pilot "
        "with consistent frozen CT intensity normalization."
    ),

    "patients_requested": len(PILOT_PATIENTS),
    "patients_passed": passed,
    "patients_failed": failed,

    "target_spacing_mm": TARGET_SPACING_MM,
    "coordinate_system": "RAS",

    "ct_interpolation": "linear",
    "mask_interpolation": "nearest_neighbour",

    "intensity_normalization": {
        "method": "clip_then_linear_scale",
        "lower_bound": LOWER_BOUND,
        "upper_bound": UPPER_BOUND,
        "target_range": [0.0, 1.0],
        "CPTAC_action": (
            "Use existing normalized output from NIfTI loader; "
            "do not normalize again."
        ),
        "TCIA_action": (
            "Apply frozen normalize_ct function once "
            "after DICOM rescale and before resampling."
        ),
    },

    "original_data_modified": False,
    "step22k_outputs_modified": False,
    "existing_patient_bags_modified": False,
    "existing_checkpoints_modified": False,

    "clinical_anatomical_correctness_verified": False,
    "cross_dataset_clinical_equivalence_established": False,
    "model_retraining_performed": False,
}

with open(
    OUTPUT_DIR / "step22n_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        summary,
        file,
        indent=4
    )

# ============================================================
# 9. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 80)
print("STEP 22N FINAL SUMMARY")
print("=" * 80)

print(results_df.to_string(index=False))

print("\nPatients requested:", len(PILOT_PATIENTS))
print("Patients passed:", passed)
print("Patients failed:", failed)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nReports generated:")
print("1. step22n_resampling_results.csv")
print("2. step22n_intensity_audit.csv")
print("3. step22n_errors.csv")
print("4. step22n_summary.json")

print("\nOriginal STEP 22K outputs were not modified.")
print("Original data, patient bags and checkpoints were not modified.")

if failed == 0:
    print("\nSTEP 22N PILOT EXECUTION COMPLETED.")
    print("Manual overlay review is still required.")
else:
    print("\nSTEP 22N HAS FAILURES.")
    print("Review step22n_errors.csv before proceeding.")