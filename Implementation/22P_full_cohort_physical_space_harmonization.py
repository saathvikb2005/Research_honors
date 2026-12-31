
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
# STEP 22P
# FULL-COHORT PHYSICAL-SPACE HARMONIZATION
#
# Primary cohort:
#   CPTAC-PDA:        42 patients
#   TCIA-Pancreas-CT: 80 patients
#   Total:           122 patients
#
# Target:
#   Coordinate system: RAS
#   Spacing:           1.8 mm isotropic
#   CT interpolation:  Linear
#   Mask interpolation: Nearest-neighbour
#
# Non-destructive:
#   Existing patient bags are not modified.
#   Existing model checkpoints are not modified.
#   STEP 22N pilot outputs are not modified.
# ============================================================


# ============================================================
# 1. IMPORTS AND PATHS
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

CONFIG_PATH = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

LOADER_PATH = (
    ROOT / "04_build_patient_volume_loader.py"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22p_full_cohort_physical_space_harmonization"
)

PATIENT_OUTPUT_DIR = OUTPUT_DIR / "patients"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PATIENT_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET_SPACING_MM = 1.8

EXPECTED_COUNTS = {
    "CPTAC-PDA": 42,
    "TCIA-Pancreas-CT": 80
}

EXPECTED_TOTAL = 122

LPS_TO_RAS = np.diag([
    -1.0,
    -1.0,
    1.0,
    1.0
])

np.set_printoptions(
    precision=6,
    suppress=True
)


# ============================================================
# 2. START
# ============================================================

print("=" * 85)
print("STEP 22P - FULL-COHORT PHYSICAL-SPACE HARMONIZATION")
print("=" * 85)

print("Target spacing:", TARGET_SPACING_MM, "mm")
print("Target coordinate system: RAS")
print("Output directory:", OUTPUT_DIR)

for path in [
    MANIFEST_PATH,
    MAPPING_PATH,
    CONFIG_PATH,
    LOADER_PATH
]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# ============================================================
# 3. LOAD FROZEN CONFIGURATION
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
    raise RuntimeError(
        "Invalid frozen intensity bounds."
    )

print(
    "Frozen intensity bounds:",
    LOWER_BOUND,
    "to",
    UPPER_BOUND
)


# ============================================================
# 4. LOAD MANIFEST AND TCIA MAPPING
# ============================================================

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

mapping["patient_id"] = (
    mapping["patient_id"].astype(str)
)

PRIMARY_COHORTS = [
    "CPTAC-PDA",
    "TCIA-Pancreas-CT"
]

manifest = manifest[
    manifest["cohort"].isin(PRIMARY_COHORTS)
].copy()

manifest = manifest.sort_values(
    ["cohort", "patient_id"]
).reset_index(drop=True)

if manifest["patient_id"].duplicated().any():
    raise RuntimeError(
        "Duplicate patient IDs found in primary manifest."
    )

if len(manifest) != EXPECTED_TOTAL:
    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL} patients, "
        f"found {len(manifest)}."
    )

actual_counts = (
    manifest["cohort"].value_counts().to_dict()
)

for cohort, expected in EXPECTED_COUNTS.items():

    actual = int(
        actual_counts.get(cohort, 0)
    )

    if actual != expected:
        raise RuntimeError(
            f"{cohort}: expected {expected}, found {actual}."
        )

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

print("\nPrimary cohort verified.")

for cohort, count in actual_counts.items():
    print(f"{cohort}: {count}")

print("Total:", len(manifest))


# ============================================================
# 5. LOAD ORIGINAL LOADER FUNCTIONS WITHOUT RUNNING ITS
#    TOP-LEVEL SMOKE TEST
# ============================================================

print("\nLoading original loader functions...")

loader_source = LOADER_PATH.read_text(
    encoding="utf-8"
)

loader_tree = ast.parse(
    loader_source
)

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
    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef)
    )
    and node.name in REQUIRED_FUNCTIONS
]

loaded_names = {
    node.name
    for node in selected_functions
}

missing_functions = (
    REQUIRED_FUNCTIONS - loaded_names
)

if missing_functions:
    raise RuntimeError(
        "Missing original loader functions: "
        f"{sorted(missing_functions)}"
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

print(
    "Loaded functions:",
    sorted(REQUIRED_FUNCTIONS)
)


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def make_ras_affine_for_dicom(ct_info):

    """
    Construct a physical RAS affine for the X,Y,Z array
    reconstructed from the original DICOM CT series.

    The original DICOM geometry is expressed in LPS.
    Convert the physical coordinates to RAS.
    """

    datasets = ct_info["datasets"]

    if len(datasets) < 2:
        raise RuntimeError(
            "At least two CT slices are required."
        )

    orientation = np.asarray(
        ct_info["orientation"],
        dtype=float
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    row_norm = np.linalg.norm(row_direction)
    column_norm = np.linalg.norm(column_direction)

    if not np.isclose(
        row_norm,
        1.0,
        atol=1e-4
    ):
        raise RuntimeError(
            "Invalid DICOM row direction cosine."
        )

    if not np.isclose(
        column_norm,
        1.0,
        atol=1e-4
    ):
        raise RuntimeError(
            "Invalid DICOM column direction cosine."
        )

    if abs(
        np.dot(
            row_direction,
            column_direction
        )
    ) > 1e-4:

        raise RuntimeError(
            "DICOM in-plane direction vectors are not orthogonal."
        )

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

    if (
        len(pixel_spacing) != 2
        or not np.isfinite(pixel_spacing).all()
        or np.any(pixel_spacing <= 0)
    ):
        raise RuntimeError(
            "Invalid DICOM pixel spacing."
        )

    locations = np.asarray(
        ct_info["locations"],
        dtype=float
    )

    differences = np.diff(locations)

    if len(differences) == 0:
        raise RuntimeError(
            "Insufficient DICOM slice locations."
        )

    if np.any(differences <= 0):
        raise RuntimeError(
            "DICOM slices are not strictly ordered."
        )

    slice_spacing = float(
        np.median(differences)
    )

    if not np.isfinite(slice_spacing) or slice_spacing <= 0:
        raise RuntimeError(
            "Invalid DICOM slice spacing."
        )

    if not np.allclose(
        differences,
        slice_spacing,
        rtol=0.05,
        atol=0.05
    ):
        raise RuntimeError(
            "Irregular DICOM slice spacing detected."
        )

    origin_lps = np.asarray(
        datasets[0].ImagePositionPatient,
        dtype=float
    )

    affine_lps = np.eye(4)

    # X index: increasing DICOM column index.
    affine_lps[:3, 0] = (
        row_direction * pixel_spacing[1]
    )

    # Y index: increasing DICOM row index.
    affine_lps[:3, 1] = (
        column_direction * pixel_spacing[0]
    )

    # Z index: ascending physical slice order.
    affine_lps[:3, 2] = (
        normal * slice_spacing
    )

    affine_lps[:3, 3] = origin_lps

    affine_ras = (
        LPS_TO_RAS @ affine_lps
    )

    if not np.isfinite(affine_ras).all():
        raise RuntimeError(
            "DICOM RAS affine contains non-finite values."
        )

    if abs(
        np.linalg.det(affine_ras[:3, :3])
    ) < 1e-8:

        raise RuntimeError(
            "DICOM RAS affine is singular."
        )

    return affine_ras, slice_spacing


def build_axis_aligned_ras_grid(
    source_shape,
    source_affine,
    spacing
):

    """
    Construct an axis-aligned RAS grid covering the
    complete source voxel-centre bounding box.
    """

    nx, ny, nz = source_shape

    corners = np.array([
        [0, 0, 0, 1],
        [nx - 1, 0, 0, 1],
        [0, ny - 1, 0, 1],
        [0, 0, nz - 1, 1],
        [nx - 1, ny - 1, 0, 1],
        [nx - 1, 0, nz - 1, 1],
        [0, ny - 1, nz - 1, 1],
        [nx - 1, ny - 1, nz - 1, 1]
    ], dtype=float)

    world_corners = (
        source_affine @ corners.T
    ).T[:, :3]

    minimum = world_corners.min(axis=0)
    maximum = world_corners.max(axis=0)

    extent = maximum - minimum

    target_shape = (
        np.ceil(
            extent / spacing
        ).astype(int) + 1
    )

    target_affine = np.eye(4)

    target_affine[0, 0] = spacing
    target_affine[1, 1] = spacing
    target_affine[2, 2] = spacing

    target_affine[:3, 3] = minimum

    return (
        tuple(target_shape.tolist()),
        target_affine
    )


def get_mask_extent(mask, affine):

    coords = np.argwhere(
        mask > 0
    )

    if len(coords) == 0:
        raise RuntimeError(
            "Cannot measure empty pancreas mask."
        )

    homogeneous = np.column_stack([
        coords,
        np.ones(len(coords))
    ])

    world = (
        affine @ homogeneous.T
    ).T[:, :3]

    return (
        world.max(axis=0)
        - world.min(axis=0)
    )


def get_mask_centroid(mask, affine):

    coords = np.argwhere(
        mask > 0
    )

    if len(coords) == 0:
        raise RuntimeError(
            "Cannot calculate empty-mask centroid."
        )

    centroid_voxel = coords.mean(axis=0)

    centroid_world = (
        affine @ np.append(
            centroid_voxel,
            1.0
        )
    )[:3]

    return centroid_world


def validate_source_orientation(
    cohort,
    affine
):

    axis_codes = nib.aff2axcodes(
        affine
    )

    if not np.isfinite(affine).all():
        raise RuntimeError(
            "Source affine contains non-finite values."
        )

    if abs(
        np.linalg.det(affine[:3, :3])
    ) < 1e-8:

        raise RuntimeError(
            "Source affine is singular."
        )

    if cohort == "CPTAC-PDA":

        if axis_codes != ("R", "A", "S"):
            raise RuntimeError(
                "CPTAC canonical NIfTI source is not RAS: "
                f"{axis_codes}"
            )

    elif cohort == "TCIA-Pancreas-CT":

        if any(
            code is None
            for code in axis_codes
        ):
            raise RuntimeError(
                f"Invalid DICOM source orientation: {axis_codes}"
            )

    else:
        raise RuntimeError(
            f"Unsupported cohort: {cohort}"
        )

    return axis_codes


def save_nifti(
    data,
    affine,
    path,
    dtype
):

    image = nib.Nifti1Image(
        np.asarray(data, dtype=dtype),
        affine
    )

    image.set_data_dtype(dtype)

    image.set_qform(
        affine,
        code=1
    )

    image.set_sform(
        affine,
        code=1
    )

    nib.save(
        image,
        str(path)
    )


# ============================================================
# 7. LOAD SOURCE PATIENT WITH PHYSICAL GEOMETRY
# ============================================================

def load_patient_with_geometry(row):

    cohort = str(row["cohort"])
    patient_id = str(row["patient_id"])

    if cohort == "CPTAC-PDA":

        patient = loader_namespace[
            "load_nifti_patient"
        ](row)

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
            "Original NIfTI loader applied frozen normalization; "
            "no second normalization."
        )

        source_format = "NIfTI"

        dicom_spacing = np.nan
        matched_frames = np.nan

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

        if ct_zyx.shape != mask_zyx.shape:
            raise RuntimeError(
                f"{patient_id}: CT/SEG shape mismatch."
            )

        # DICOM reconstruction uses Z,Y,X.
        # Convert both to X,Y,Z for physical affine processing.

        ct_xyz_raw = np.transpose(
            ct_zyx,
            (2, 1, 0)
        )

        mask_xyz = np.transpose(
            mask_zyx,
            (2, 1, 0)
        ).astype(np.uint8)

        # DICOM CT has not yet been normalized.
        # Apply the frozen normalization exactly once.

        ct = loader_namespace[
            "normalize_ct"
        ](ct_xyz_raw)

        affine, dicom_spacing = (
            make_axis_aligned_affine_result
            if False else make_ras_affine_for_dicom(ct_info)
        )

        normalization_action = (
            "Raw DICOM-rescaled CT normalized once using "
            "the frozen original normalize_ct function."
        )

        mask = mask_xyz

        source_format = "DICOM"

    else:
        raise RuntimeError(
            f"Unsupported cohort: {cohort}"
        )

    if ct.ndim != 3 or mask.ndim != 3:
        raise RuntimeError(
            f"{patient_id}: CT and mask must be 3D."
        )

    if ct.shape != mask.shape:
        raise RuntimeError(
            f"{patient_id}: Source CT/mask shape mismatch."
        )

    if not np.isfinite(ct).all():
        raise RuntimeError(
            f"{patient_id}: Source CT contains non-finite values."
        )

    if (
        float(ct.min()) < -1e-5
        or float(ct.max()) > 1.00001
    ):
        raise RuntimeError(
            f"{patient_id}: Source CT is outside [0,1]."
        )

    mask = (
        mask > 0
    ).astype(np.uint8)

    if mask.sum() == 0:
        raise RuntimeError(
            f"{patient_id}: Empty pancreas mask."
        )

    source_axis_codes = validate_source_orientation(
        cohort,
        affine
    )

    return {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": int(row["label"]),
        "ct": ct,
        "mask": mask,
        "affine": affine,
        "source_format": source_format,
        "source_axis_codes": str(source_axis_codes),
        "normalization_action": normalization_action,
        "dicom_slice_spacing_mm": dicom_spacing,
        "matched_seg_frames": matched_frames
    }


# ============================================================
# 8. PATIENT-LEVEL PROCESSING
# ============================================================

results = []
errors = []

start_time = time.time()

print("\n" + "=" * 85)
print("STARTING FULL-COHORT RESAMPLING")
print("=" * 85)

for patient_number, (_, row) in enumerate(
    manifest.iterrows(),
    start=1
):

    patient_id = str(
        row["patient_id"]
    )

    cohort = str(
        row["cohort"]
    )

    print("\n" + "-" * 85)

    print(
        f"[{patient_number}/{EXPECTED_TOTAL}] "
        f"{patient_id} | {cohort}",
        flush=True
    )

    print("-" * 85)

    patient_start = time.time()

    try:

        # ----------------------------------------------------
        # A. Load original source data
        # ----------------------------------------------------

        patient = load_patient_with_geometry(
            row
        )

        source_ct = patient["ct"]
        source_mask = patient["mask"]
        source_affine = patient["affine"]

        source_shape = tuple(
            source_ct.shape
        )

        source_spacing = nib.affines.voxel_sizes(
            source_affine
        )

        source_axis_codes = patient[
            "source_axis_codes"
        ]

        # ----------------------------------------------------
        # B. Calculate source physical measurements
        # ----------------------------------------------------

        source_mask_voxels = int(
            source_mask.sum()
        )

        source_extent = get_mask_extent(
            source_mask,
            source_affine
        )

        source_centroid = get_mask_centroid(
            source_mask,
            source_affine
        )

        # ----------------------------------------------------
        # C. Construct common RAS grid
        # ----------------------------------------------------

        target_shape, target_affine = (
            build_axis_aligned_ras_grid(
                source_shape,
                source_affine,
                TARGET_SPACING_MM
            )
        )

        target_axis_codes = nib.aff2axcodes(
            target_affine
        )

        target_spacing = nib.affines.voxel_sizes(
            target_affine
        )

        if target_axis_codes != ("R", "A", "S"):
            raise RuntimeError(
                f"{patient_id}: Target grid is not RAS."
            )

        if not np.allclose(
            target_spacing,
            [TARGET_SPACING_MM] * 3,
            atol=1e-5
        ):
            raise RuntimeError(
                f"{patient_id}: Incorrect target spacing."
            )

        # ----------------------------------------------------
        # D. Resample CT
        # ----------------------------------------------------

        source_ct_img = nib.Nifti1Image(
            source_ct,
            source_affine
        )

        target_ct_img = resample_from_to(
            source_ct_img,
            (
                target_shape,
                target_affine
            ),
            order=1,
            mode="constant",
            cval=0.0
        )

        target_ct = target_ct_img.get_fdata(
            dtype=np.float32
        )

        del source_ct_img

        # ----------------------------------------------------
        # E. Resample pancreas mask
        # ----------------------------------------------------

        source_mask_img = nib.Nifti1Image(
            source_mask,
            source_affine
        )

        target_mask_img = resample_from_to(
            source_mask_img,
            (
                target_shape,
                target_affine
            ),
            order=0,
            mode="constant",
            cval=0.0
        )

        target_mask = (
            target_mask_img.get_fdata(
                dtype=np.float32
            ) > 0.5
        ).astype(np.uint8)

        del source_mask_img

        # ----------------------------------------------------
        # F. Validate resampled data
        # ----------------------------------------------------

        if target_ct.shape != target_shape:
            raise RuntimeError(
                f"{patient_id}: Resampled CT shape mismatch."
            )

        if target_mask.shape != target_shape:
            raise RuntimeError(
                f"{patient_id}: Resampled mask shape mismatch."
            )

        if not np.isfinite(target_ct).all():
            raise RuntimeError(
                f"{patient_id}: Target CT contains non-finite values."
            )

        if (
            float(target_ct.min()) < -1e-5
            or float(target_ct.max()) > 1.00001
        ):
            raise RuntimeError(
                f"{patient_id}: Target CT outside [0,1]."
            )

        if target_mask.sum() == 0:
            raise RuntimeError(
                f"{patient_id}: Resampled pancreas mask is empty."
            )

        unique_mask_values = np.unique(
            target_mask
        ).tolist()

        if not set(unique_mask_values).issubset({0, 1}):
            raise RuntimeError(
                f"{patient_id}: Mask is not binary."
            )

        # ----------------------------------------------------
        # G. Physical-space measurements after resampling
        # ----------------------------------------------------

        target_mask_voxels = int(
            target_mask.sum()
        )

        target_extent = get_mask_extent(
            target_mask,
            target_affine
        )

        target_centroid = get_mask_centroid(
            target_mask,
            target_affine
        )

        centroid_shift_mm = float(
            np.linalg.norm(
                target_centroid - source_centroid
            )
        )

        extent_difference = (
            target_extent - source_extent
        )

        voxel_count_ratio = (
            100.0 * target_mask_voxels
            / source_mask_voxels
        )

        # ----------------------------------------------------
        # H. Save patient output separately
        # ----------------------------------------------------

        patient_dir = (
            PATIENT_OUTPUT_DIR / patient_id
        )

        patient_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        ct_path = (
            patient_dir
            / "ct_resampled_1p8mm_RAS_normalized.nii.gz"
        )

        mask_path = (
            patient_dir
            / "pancreas_mask_resampled_1p8mm_RAS.nii.gz"
        )

        metadata_path = (
            patient_dir
            / "geometry_metadata.npz"
        )

        save_nifti(
            target_ct,
            target_affine,
            ct_path,
            np.float32
        )

        save_nifti(
            target_mask,
            target_affine,
            mask_path,
            np.uint8
        )

        np.savez_compressed(
            metadata_path,

            source_affine=source_affine,
            target_affine=target_affine,

            source_shape=np.asarray(
                source_shape,
                dtype=np.int64
            ),

            target_shape=np.asarray(
                target_shape,
                dtype=np.int64
            ),

            source_spacing_mm=np.asarray(
                source_spacing,
                dtype=np.float64
            ),

            target_spacing_mm=np.asarray(
                target_spacing,
                dtype=np.float64
            ),

            source_axis_codes=np.asarray(
                source_axis_codes
            ),

            target_axis_codes=np.asarray(
                target_axis_codes
            ),

            target_coordinate_system=np.asarray(
                "RAS"
            ),

            target_spacing_requested_mm=np.asarray(
                TARGET_SPACING_MM
            ),

            normalization_lower_bound=np.asarray(
                LOWER_BOUND
            ),

            normalization_upper_bound=np.asarray(
                UPPER_BOUND
            ),

            source_mask_voxels=np.asarray(
                source_mask_voxels
            ),

            target_mask_voxels=np.asarray(
                target_mask_voxels
            ),

            source_mask_extent_mm=source_extent,

            target_mask_extent_mm=target_extent,

            source_mask_centroid_ras_mm=source_centroid,

            target_mask_centroid_ras_mm=target_centroid
        )

        # ----------------------------------------------------
        # I. Patient audit record
        # ----------------------------------------------------

        patient_seconds = (
            time.time() - patient_start
        )

        record = {
            "patient_id": patient_id,
            "cohort": cohort,
            "label": int(row["label"]),

            "source_format": patient["source_format"],
            "source_axis_codes": source_axis_codes,
            "target_axis_codes": str(target_axis_codes),

            "source_shape": str(source_shape),
            "target_shape": str(target_shape),

            "source_spacing_x_mm": float(source_spacing[0]),
            "source_spacing_y_mm": float(source_spacing[1]),
            "source_spacing_z_mm": float(source_spacing[2]),

            "target_spacing_x_mm": float(target_spacing[0]),
            "target_spacing_y_mm": float(target_spacing[1]),
            "target_spacing_z_mm": float(target_spacing[2]),

            "source_mask_voxels": source_mask_voxels,
            "target_mask_voxels": target_mask_voxels,

            "mask_voxel_count_ratio_percent":
                float(voxel_count_ratio),

            "source_mask_extent_x_mm":
                float(source_extent[0]),

            "source_mask_extent_y_mm":
                float(source_extent[1]),

            "source_mask_extent_z_mm":
                float(source_extent[2]),

            "target_mask_extent_x_mm":
                float(target_extent[0]),

            "target_mask_extent_y_mm":
                float(target_extent[1]),

            "target_mask_extent_z_mm":
                float(target_extent[2]),

            "extent_difference_x_mm":
                float(extent_difference[0]),

            "extent_difference_y_mm":
                float(extent_difference[1]),

            "extent_difference_z_mm":
                float(extent_difference[2]),

            "source_centroid_x_ras_mm":
                float(source_centroid[0]),

            "source_centroid_y_ras_mm":
                float(source_centroid[1]),

            "source_centroid_z_ras_mm":
                float(source_centroid[2]),

            "target_centroid_x_ras_mm":
                float(target_centroid[0]),

            "target_centroid_y_ras_mm":
                float(target_centroid[1]),

            "target_centroid_z_ras_mm":
                float(target_centroid[2]),

            "centroid_shift_mm":
                centroid_shift_mm,

            "source_intensity_min":
                float(patient["ct"].min()),

            "source_intensity_max":
                float(patient["ct"].max()),

            "target_intensity_min":
                float(target_ct.min()),

            "target_intensity_max":
                float(target_ct.max()),

            "target_intensity_mean":
                float(target_ct.mean()),

            "target_intensity_std":
                float(target_ct.std()),

            "ct_interpolation": "linear",
            "mask_interpolation": "nearest_neighbour",

            "normalization_action":
                patient["normalization_action"],

            "dicom_slice_spacing_mm":
                patient["dicom_slice_spacing_mm"],

            "matched_seg_frames":
                patient["matched_seg_frames"],

            "ct_output": str(ct_path),
            "mask_output": str(mask_path),
            "metadata_output": str(metadata_path),

            "processing_seconds": patient_seconds,

            "status": "PASS"
        }

        results.append(record)

        print(
            "Source shape:", source_shape,
            "| Target shape:", target_shape
        )

        print(
            "Source axis:", source_axis_codes,
            "| Target axis:", target_axis_codes
        )

        print(
            "Source spacing:", source_spacing
        )

        print(
            "Target spacing:", target_spacing
        )

        print(
            "Source mask voxels:", source_mask_voxels,
            "| Target mask voxels:", target_mask_voxels
        )

        print(
            "Physical centroid shift (mm):",
            round(centroid_shift_mm, 4)
        )

        print(
            "Target intensity range:",
            round(float(target_ct.min()), 6),
            "to",
            round(float(target_ct.max()), 6)
        )

        print(
            "Processing seconds:",
            round(patient_seconds, 2)
        )

        print("Status: PASS", flush=True)

        # Release large patient arrays before next patient.
        del (
            patient,
            source_ct,
            source_mask,
            source_affine,
            target_ct,
            target_mask,
            target_ct_img,
            target_mask_img
        )

    except Exception as error:

        traceback.print_exc()

        errors.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(error)
        })

        results.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "status": "FAIL",
            "error": str(error)
        })

        print(
            f"FAILED: {patient_id} | {error}",
            flush=True
        )


# ============================================================
# 9. SAVE FULL-COHORT REPORTS
# ============================================================

results_df = pd.DataFrame(
    results
)

errors_df = pd.DataFrame(
    errors
)

results_path = (
    OUTPUT_DIR
    / "step22p_patient_harmonization_results.csv"
)

errors_path = (
    OUTPUT_DIR
    / "step22p_errors.csv"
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

successful = results_df[
    results_df["status"] == "PASS"
].copy()

cohort_summary = []

for cohort in PRIMARY_COHORTS:

    cohort_df = successful[
        successful["cohort"] == cohort
    ]

    cohort_summary.append({
        "cohort": cohort,

        "patients_expected":
            EXPECTED_COUNTS[cohort],

        "patients_passed":
            int(len(cohort_df)),

        "patients_failed":
            int(
                len(
                    errors_df[
                        errors_df["cohort"] == cohort
                    ]
                )
            ),

        "mean_centroid_shift_mm":
            float(
                cohort_df["centroid_shift_mm"].mean()
            ) if len(cohort_df) else np.nan,

        "median_centroid_shift_mm":
            float(
                cohort_df["centroid_shift_mm"].median()
            ) if len(cohort_df) else np.nan,

        "mean_mask_voxel_count_ratio_percent":
            float(
                cohort_df[
                    "mask_voxel_count_ratio_percent"
                ].mean()
            ) if len(cohort_df) else np.nan,

        "mean_extent_difference_x_mm":
            float(
                cohort_df["extent_difference_x_mm"].mean()
            ) if len(cohort_df) else np.nan,

        "mean_extent_difference_y_mm":
            float(
                cohort_df["extent_difference_y_mm"].mean()
            ) if len(cohort_df) else np.nan,

        "mean_extent_difference_z_mm":
            float(
                cohort_df["extent_difference_z_mm"].mean()
            ) if len(cohort_df) else np.nan
    })

cohort_summary_df = pd.DataFrame(
    cohort_summary
)

cohort_summary_path = (
    OUTPUT_DIR
    / "step22p_cohort_summary.csv"
)

cohort_summary_df.to_csv(
    cohort_summary_path,
    index=False
)


# ============================================================
# 11. INTENSITY AUDIT
# ============================================================

if len(successful):

    intensity_columns = [
        "patient_id",
        "cohort",
        "source_intensity_min",
        "source_intensity_max",
        "target_intensity_min",
        "target_intensity_max",
        "target_intensity_mean",
        "target_intensity_std",
        "normalization_action"
    ]

    intensity_df = successful[
        intensity_columns
    ].copy()

else:

    intensity_df = pd.DataFrame()

intensity_path = (
    OUTPUT_DIR
    / "step22p_intensity_audit.csv"
)

intensity_df.to_csv(
    intensity_path,
    index=False
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

passed = int(
    len(successful)
)

failed = int(
    len(errors_df)
)

elapsed = (
    time.time() - start_time
)

summary = {
    "step": "22P",

    "description": (
        "Full-cohort physical-space harmonization "
        "using the corrected STEP 22N/22O pilot approach."
    ),

    "patients_expected": EXPECTED_TOTAL,
    "patients_passed": passed,
    "patients_failed": failed,

    "cohort_expected_counts": EXPECTED_COUNTS,

    "cohort_passed_counts": {
        cohort: int(
            len(
                successful[
                    successful["cohort"] == cohort
                ]
            )
        )
        for cohort in PRIMARY_COHORTS
    },

    "target_coordinate_system": "RAS",
    "target_spacing_mm": TARGET_SPACING_MM,

    "ct_interpolation": "linear",
    "mask_interpolation": "nearest_neighbour",

    "intensity_lower_bound": LOWER_BOUND,
    "intensity_upper_bound": UPPER_BOUND,

    "normalization_policy": (
        "CPTAC: normalized once by original NIfTI loader. "
        "TCIA: raw DICOM-rescaled CT normalized once "
        "using original frozen normalization function."
    ),

    "source_data_modified": False,
    "step22n_outputs_modified": False,
    "patient_bags_modified": False,
    "checkpoints_modified": False,

    "clinical_anatomical_correctness_verified": False,
    "tumour_coverage_verified": False,
    "cross_dataset_clinical_equivalence_established": False,

    "full_cohort_technical_processing_completed":
        bool(
            passed == EXPECTED_TOTAL
            and failed == 0
        ),

    "elapsed_seconds": float(elapsed),

    "output_directory": str(OUTPUT_DIR),

    "reports": {
        "patient_results": str(results_path),
        "errors": str(errors_path),
        "cohort_summary": str(cohort_summary_path),
        "intensity_audit": str(intensity_path)
    }
}

summary_path = (
    OUTPUT_DIR
    / "step22p_summary.json"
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
# 13. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 85)
print("STEP 22P - FINAL SUMMARY")
print("=" * 85)

print(
    "Patients expected:",
    EXPECTED_TOTAL
)

print(
    "Patients passed:",
    passed
)

print(
    "Patients failed:",
    failed
)

print("\nCOHORT SUMMARY")

print(
    cohort_summary_df.to_string(
        index=False
    )
)

print("\nElapsed time (seconds):", round(elapsed, 2))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated reports:")
print("1. step22p_patient_harmonization_results.csv")
print("2. step22p_errors.csv")
print("3. step22p_cohort_summary.csv")
print("4. step22p_intensity_audit.csv")
print("5. step22p_summary.json")

print("\nOriginal patient bags were not modified.")
print("STEP 22N outputs were not modified.")
print("Original data and checkpoints were not modified.")

if passed == EXPECTED_TOTAL and failed == 0:

    print(
        "\nSTEP 22P FULL-COHORT TECHNICAL PROCESSING COMPLETED."
    )

    print(
        "Manual anatomical and quality review is still required."
    )

else:

    print(
        "\nSTEP 22P HAS INCOMPLETE PATIENT PROCESSING."
    )

    print(
        "Review step22p_errors.csv before proceeding."
    )
