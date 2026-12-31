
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
# STEP 22O - PHYSICAL ORIENTATION AND ALIGNMENT VALIDATION
# CORRECTED VERSION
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

STEP22N_DIR = (
    ROOT / "results" / "model_development"
    / "step22n_corrected_physical_space_resampling_pilot"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22o_physical_orientation_alignment_validation"
)

PILOT_PATIENTS = [
    "C3L_00395",
    "C3L_02109",
    "PANCREAS_0001",
    "PANCREAS_0012",
]

TARGET_SPACING_MM = 1.8

LPS_TO_RAS = np.diag([
    -1.0, -1.0, 1.0, 1.0
])

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

np.set_printoptions(
    precision=6,
    suppress=True
)


# ============================================================
# 1. VALIDATE REQUIRED FILES
# ============================================================

print("=" * 80)
print("STEP 22O - PHYSICAL ORIENTATION AND ALIGNMENT VALIDATION")
print("CORRECTED VERSION")
print("=" * 80)

for required_path in [
    LOADER_PATH,
    MANIFEST_PATH,
    MAPPING_PATH,
    CONFIG_PATH,
    STEP22N_DIR,
]:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required input not found: {required_path}"
        )


# ============================================================
# 2. LOAD ORIGINAL LOADER FUNCTIONS
# ============================================================

source_code = LOADER_PATH.read_text(
    encoding="utf-8"
)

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
    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef)
    )
    and node.name in function_names
]

found = {
    node.name
    for node in function_nodes
}

missing = function_names - found

if missing:
    raise RuntimeError(
        f"Missing loader functions: {sorted(missing)}"
    )

manifest = pd.read_csv(MANIFEST_PATH)
mapping = pd.read_csv(MAPPING_PATH)

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

config = json.loads(
    CONFIG_PATH.read_text(
        encoding="utf-8"
    )
)

LOWER_BOUND = float(
    config["intensity"]["lower_bound"]
)

UPPER_BOUND = float(
    config["intensity"]["upper_bound"]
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
    compile(
        module,
        str(LOADER_PATH),
        "exec"
    ),
    namespace
)

print("Original loader functions loaded.")
print("Frozen intensity bounds:", LOWER_BOUND, UPPER_BOUND)


# ============================================================
# 3. GEOMETRY FUNCTIONS
# ============================================================

def dicom_ras_affine(ct_info):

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

    if normal_norm < 1e-8:
        raise RuntimeError(
            "Invalid DICOM orientation: slice normal is zero."
        )

    normal = normal / normal_norm

    pixel_spacing = np.asarray(
        ct_info["pixel_spacing"],
        dtype=float
    )

    if len(pixel_spacing) != 2:
        raise RuntimeError(
            "Invalid DICOM pixel spacing."
        )

    if not np.isfinite(pixel_spacing).all():
        raise RuntimeError(
            "Non-finite DICOM pixel spacing."
        )

    if np.any(pixel_spacing <= 0):
        raise RuntimeError(
            "DICOM pixel spacing must be positive."
        )

    location_differences = np.diff(locations)

    if len(location_differences) == 0:
        raise RuntimeError(
            "Insufficient DICOM slice locations."
        )

    slice_spacing = float(
        np.median(np.abs(location_differences))
    )

    if not np.isfinite(slice_spacing) or slice_spacing <= 0:
        raise RuntimeError(
            "Invalid DICOM slice spacing."
        )

    origin_lps = np.asarray(
        datasets[0].ImagePositionPatient,
        dtype=float
    )

    affine_lps = np.eye(4)

    # Source array is X,Y,Z after Z,Y,X -> X,Y,Z.
    affine_lps[:3, 0] = (
        row_direction * pixel_spacing[1]
    )

    affine_lps[:3, 1] = (
        column_direction * pixel_spacing[0]
    )

    # Slice direction follows the ordered DICOM stack.
    slice_sign = 1.0

    if len(location_differences) > 0:
        if np.median(location_differences) < 0:
            slice_sign = -1.0

    affine_lps[:3, 2] = (
        normal * slice_spacing * slice_sign
    )

    affine_lps[:3, 3] = origin_lps

    affine_ras = LPS_TO_RAS @ affine_lps

    if not np.isfinite(affine_ras).all():
        raise RuntimeError(
            "Generated DICOM RAS affine is non-finite."
        )

    if abs(np.linalg.det(affine_ras[:3, :3])) < 1e-8:
        raise RuntimeError(
            "Generated DICOM RAS affine is singular."
        )

    return affine_ras


def make_common_ras_grid(
    shape,
    affine,
    spacing
):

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

    corners = (
        affine @ indices.T
    ).T[:, :3]

    minimum = corners.min(axis=0)
    maximum = corners.max(axis=0)

    extent = maximum - minimum

    target_shape = (
        np.ceil(extent / spacing).astype(int) + 1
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


def physical_centroid(mask, affine):

    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        raise RuntimeError(
            "Cannot calculate centroid of empty mask."
        )

    centroid_voxel = coords.mean(axis=0)

    centroid_world = (
        affine @ np.append(
            centroid_voxel,
            1.0
        )
    )[:3]

    return centroid_voxel, centroid_world


def physical_extent(mask, affine):

    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        raise RuntimeError(
            "Cannot calculate extent of empty mask."
        )

    world = (
        affine @ np.column_stack([
            coords,
            np.ones(len(coords))
        ]).T
    ).T[:, :3]

    return (
        world.max(axis=0) - world.min(axis=0)
    )


def calculate_dice(mask_a, mask_b):

    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    intersection = np.logical_and(
        mask_a,
        mask_b
    ).sum()

    denominator = (
        mask_a.sum() + mask_b.sum()
    )

    if denominator == 0:
        return 1.0

    return float(
        2.0 * intersection / denominator
    )


def calculate_iou(mask_a, mask_b):

    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    intersection = np.logical_and(
        mask_a,
        mask_b
    ).sum()

    union = np.logical_or(
        mask_a,
        mask_b
    ).sum()

    if union == 0:
        return 1.0

    return float(
        intersection / union
    )


# ============================================================
# 4. DICOM ORIENTATION AUDIT
# ============================================================

def audit_dicom_geometry(ct_info):

    datasets = ct_info["datasets"]

    orientation = np.asarray(
        ct_info["orientation"],
        dtype=float
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    row_norm = float(
        np.linalg.norm(row_direction)
    )

    column_norm = float(
        np.linalg.norm(column_direction)
    )

    orthogonality = float(
        np.dot(
            row_direction,
            column_direction
        )
    )

    normal = np.cross(
        row_direction,
        column_direction
    )

    normal_norm = np.linalg.norm(normal)

    if normal_norm < 1e-8:
        raise RuntimeError(
            "Invalid DICOM orientation normal."
        )

    normal = normal / normal_norm

    positions = np.asarray([
        ds.ImagePositionPatient
        for ds in datasets
    ], dtype=float)

    if not np.isfinite(positions).all():
        raise RuntimeError(
            "DICOM image positions contain non-finite values."
        )

    first_position = positions[0]

    relative = positions - first_position

    projections = relative @ normal

    perpendicular_vectors = (
        relative
        - np.outer(projections, normal)
    )

    perpendicular_errors = np.linalg.norm(
        perpendicular_vectors,
        axis=1
    )

    maximum_perpendicular_error = float(
        perpendicular_errors.max()
    )

    location_values = np.asarray(
        ct_info["locations"],
        dtype=float
    )

    location_differences = np.diff(
        location_values
    )

    if len(location_differences) > 0:

        median_spacing = float(
            np.median(np.abs(location_differences))
        )

        spacing_deviation = float(
            np.max(
                np.abs(
                    np.abs(location_differences)
                    - median_spacing
                )
            )
        )

    else:
        median_spacing = np.nan
        spacing_deviation = np.nan

    return {
        "dicom_slice_count": len(datasets),
        "row_direction_norm": row_norm,
        "column_direction_norm": column_norm,
        "direction_dot_product": orthogonality,
        "maximum_perpendicular_position_error_mm":
            maximum_perpendicular_error,
        "median_slice_spacing_mm": median_spacing,
        "maximum_slice_spacing_deviation_mm":
            spacing_deviation,
        "slice_positions_monotonic": bool(
            np.all(location_differences > 0)
            or np.all(location_differences < 0)
        ),
    }


# ============================================================
# 5. LOAD ORIGINAL SOURCE PATIENT
# ============================================================

def load_source_patient(row):

    cohort = str(row["cohort"])

    if cohort in ["CPTAC-PDA", "MSD"]:

        patient = namespace[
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

        return (
            patient,
            ct,
            mask,
            affine,
            None
        )

    if cohort == "TCIA-Pancreas-CT":

        ct_info = namespace[
            "read_dicom_ct_series"
        ](
            row["dicom_directory"]
        )

        mask_zyx, matched_frames = namespace[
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
                "TCIA source CT/SEG shape mismatch."
            )

        # Z,Y,X -> X,Y,Z
        ct_xyz = np.transpose(
            ct_zyx,
            (2, 1, 0)
        )

        mask_xyz = np.transpose(
            mask_zyx,
            (2, 1, 0)
        ).astype(np.uint8)

        # Apply normalization exactly once.
        ct_xyz = namespace[
            "normalize_ct"
        ](ct_xyz)

        affine = dicom_ras_affine(
            ct_info
        )

        patient = {
            "patient_id": str(row["patient_id"]),
            "cohort": cohort,
            "label": int(row["label"]),
            "source_format": "DICOM",
            "matched_seg_frames": matched_frames,
        }

        dicom_audit = audit_dicom_geometry(
            ct_info
        )

        return (
            patient,
            np.asarray(ct_xyz, dtype=np.float32),
            mask_xyz,
            affine,
            dicom_audit
        )

    raise ValueError(
        f"Unsupported cohort: {cohort}"
    )


# ============================================================
# 6. SAVE PHYSICAL-SPACE COMPARISON OVERLAY
# ============================================================

def save_comparison_overlay(
    saved_ct,
    regenerated_mask,
    saved_mask,
    output_path,
    patient_id
):

    areas = saved_mask.sum(
        axis=(0, 1)
    )

    if areas.max() == 0:
        raise RuntimeError(
            "Saved mask is empty."
        )

    z_index = int(
        np.argmax(areas)
    )

    image = saved_ct[:, :, z_index].T

    regenerated = (
        regenerated_mask[:, :, z_index].T
    )

    saved = (
        saved_mask[:, :, z_index].T
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 6)
    )

    axes[0].imshow(
        image,
        cmap="gray",
        origin="lower",
        vmin=0,
        vmax=1
    )

    axes[0].imshow(
        np.ma.masked_where(
            regenerated == 0,
            regenerated
        ),
        cmap="Blues",
        alpha=0.45,
        origin="lower",
        interpolation="nearest"
    )

    axes[0].set_title(
        "Regenerated source mask"
    )

    axes[1].imshow(
        image,
        cmap="gray",
        origin="lower",
        vmin=0,
        vmax=1
    )

    axes[1].imshow(
        np.ma.masked_where(
            saved == 0,
            saved
        ),
        cmap="autumn",
        alpha=0.45,
        origin="lower",
        interpolation="nearest"
    )

    axes[1].set_title(
        "Saved STEP 22N mask"
    )

    axes[2].imshow(
        image,
        cmap="gray",
        origin="lower",
        vmin=0,
        vmax=1
    )

    # Blue = regenerated only.
    # Red = saved only.
    # Yellow = overlap.

    overlap = np.zeros(
        (*saved.shape, 3),
        dtype=np.float32
    )

    overlap[regenerated.astype(bool)] = [
        0.0, 0.3, 1.0
    ]

    overlap[saved.astype(bool)] = [
        1.0, 0.2, 0.0
    ]

    overlap[
        np.logical_and(
            regenerated.astype(bool),
            saved.astype(bool)
        )
    ] = [
        1.0, 1.0, 0.0
    ]

    axes[2].imshow(
        overlap,
        origin="lower",
        alpha=0.7
    )

    axes[2].set_title(
        "Overlay agreement"
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{patient_id} | Physical-space alignment | "
        f"target axial index {z_index}"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 7. PATIENT VALIDATION
# ============================================================

results = []
errors = []
dicom_records = []

for number, patient_id in enumerate(
    PILOT_PATIENTS,
    start=1
):

    print("\n" + "=" * 80)
    print(
        f"[{number}/{len(PILOT_PATIENTS)}] "
        f"{patient_id}"
    )
    print("=" * 80)

    try:

        matches = manifest[
            manifest["patient_id"].astype(str)
            == patient_id
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one manifest row; found {len(matches)}."
            )

        row = matches.iloc[0]

        (
            patient,
            source_ct,
            source_mask,
            source_affine,
            dicom_audit
        ) = load_source_patient(row)

        if source_ct.shape != source_mask.shape:
            raise RuntimeError(
                "Source CT/mask shape mismatch."
            )

        if not np.isfinite(source_ct).all():
            raise RuntimeError(
                "Source CT contains non-finite values."
            )

        if (
            source_ct.min() < -1e-5
            or source_ct.max() > 1.00001
        ):
            raise RuntimeError(
                "Source CT is outside normalized [0,1] range."
            )

        if source_mask.sum() == 0:
            raise RuntimeError(
                "Source pancreas mask is empty."
            )

        # ----------------------------------------------------
        # Source orientation validation
        # ----------------------------------------------------

        source_axis_codes = nib.aff2axcodes(
            source_affine
        )

        if not np.isfinite(source_affine).all():
            raise RuntimeError(
                "Source affine contains non-finite values."
            )

        if abs(np.linalg.det(source_affine[:3, :3])) < 1e-8:
            raise RuntimeError(
                "Source affine is singular."
            )

        if patient["cohort"] in ["CPTAC-PDA", "MSD"]:

            if source_axis_codes != ("R", "A", "S"):
                raise RuntimeError(
                    f"Canonical NIfTI source must be RAS; "
                    f"found {source_axis_codes}."
                )

        elif patient["cohort"] == "TCIA-Pancreas-CT":

            if any(
                code is None
                for code in source_axis_codes
            ):
                raise RuntimeError(
                    f"Invalid DICOM source axis codes: "
                    f"{source_axis_codes}"
                )

            if dicom_audit is None:
                raise RuntimeError(
                    "DICOM geometry audit is missing."
                )

        else:
            raise RuntimeError(
                f"Unsupported cohort: {patient['cohort']}"
            )

        print(
            "Source axis codes:",
            source_axis_codes
        )

        # ----------------------------------------------------
        # Record DICOM audit before later checks
        # ----------------------------------------------------

        if dicom_audit is not None:

            dicom_audit_record = {
                "patient_id": patient_id,
                "cohort": patient["cohort"],
                "source_axis_codes": str(
                    source_axis_codes
                ),
                **dicom_audit,
            }

            dicom_records.append(
                dicom_audit_record
            )

        # ----------------------------------------------------
        # Load STEP 22N saved outputs
        # ----------------------------------------------------

        patient_dir = STEP22N_DIR / patient_id

        saved_ct_path = (
            patient_dir
            / "ct_resampled_1p8mm_RAS_normalized.nii.gz"
        )

        saved_mask_path = (
            patient_dir
            / "pancreas_mask_resampled_1p8mm_RAS.nii.gz"
        )

        metadata_path = (
            patient_dir
            / "geometry_metadata.npz"
        )

        for path in [
            saved_ct_path,
            saved_mask_path,
            metadata_path
        ]:
            if not path.is_file():
                raise FileNotFoundError(path)

        saved_ct_img = nib.load(
            str(saved_ct_path)
        )

        saved_mask_img = nib.load(
            str(saved_mask_path)
        )

        saved_ct = saved_ct_img.get_fdata(
            dtype=np.float32
        )

        saved_mask = (
            saved_mask_img.get_fdata(
                dtype=np.float32
            ) > 0.5
        ).astype(np.uint8)

        metadata = np.load(
            metadata_path
        )

        saved_source_affine = metadata[
            "source_affine"
        ]

        saved_target_affine = metadata[
            "target_affine"
        ]

        saved_source_shape = tuple(
            metadata["source_shape"].tolist()
        )

        saved_target_shape = tuple(
            metadata["target_shape"].tolist()
        )

        # ----------------------------------------------------
        # Verify source geometry matches metadata
        # ----------------------------------------------------

        source_shape_match = (
            tuple(source_ct.shape)
            == saved_source_shape
        )

        source_affine_difference = float(
            np.max(
                np.abs(
                    source_affine - saved_source_affine
                )
            )
        )

        if not source_shape_match:
            raise RuntimeError(
                "Source shape differs from STEP 22N metadata."
            )

        if source_affine_difference > 1e-4:
            raise RuntimeError(
                "Source affine differs from STEP 22N metadata."
            )

        # ----------------------------------------------------
        # Verify target geometry
        # ----------------------------------------------------

        target_shape_match = (
            saved_ct.shape == saved_target_shape
            and saved_mask.shape == saved_target_shape
        )

        target_affine_difference = float(
            np.max(
                np.abs(
                    saved_ct_img.affine
                    - saved_target_affine
                )
            )
        )

        mask_affine_difference = float(
            np.max(
                np.abs(
                    saved_mask_img.affine
                    - saved_target_affine
                )
            )
        )

        ct_mask_affine_difference = float(
            np.max(
                np.abs(
                    saved_ct_img.affine
                    - saved_mask_img.affine
                )
            )
        )

        target_axis_codes = nib.aff2axcodes(
            saved_target_affine
        )

        target_spacing = nib.affines.voxel_sizes(
            saved_target_affine
        )

        if not target_shape_match:
            raise RuntimeError(
                "Saved CT/mask target shapes do not match metadata."
            )

        if target_axis_codes != ("R", "A", "S"):
            raise RuntimeError(
                f"Target axis codes are {target_axis_codes}, not RAS."
            )

        if not np.allclose(
            target_spacing,
            [TARGET_SPACING_MM] * 3,
            atol=1e-4
        ):
            raise RuntimeError(
                f"Unexpected target spacing: {target_spacing}"
            )

        # ----------------------------------------------------
        # Reproduce source-to-target transformation
        # ----------------------------------------------------

        regenerated_shape, regenerated_affine = (
            make_common_ras_grid(
                source_ct.shape,
                source_affine,
                TARGET_SPACING_MM
            )
        )

        regenerated_ct_img = resample_from_to(
            nib.Nifti1Image(
                source_ct,
                source_affine
            ),
            (
                regenerated_shape,
                regenerated_affine
            ),
            order=1,
            mode="constant",
            cval=0.0
        )

        regenerated_mask_img = resample_from_to(
            nib.Nifti1Image(
                source_mask,
                source_affine
            ),
            (
                regenerated_shape,
                regenerated_affine
            ),
            order=0,
            mode="constant",
            cval=0.0
        )

        regenerated_ct = regenerated_ct_img.get_fdata(
            dtype=np.float32
        )

        regenerated_mask = (
            regenerated_mask_img.get_fdata(
                dtype=np.float32
            ) > 0.5
        ).astype(np.uint8)

        # ----------------------------------------------------
        # Compare regenerated and saved target geometry
        # ----------------------------------------------------

        regenerated_shape_match = (
            regenerated_shape == saved_target_shape
        )

        regenerated_affine_difference = float(
            np.max(
                np.abs(
                    regenerated_affine
                    - saved_target_affine
                )
            )
        )

        if not regenerated_shape_match:
            raise RuntimeError(
                "Regenerated target shape differs from saved target."
            )

        if regenerated_affine_difference > 1e-4:
            raise RuntimeError(
                "Regenerated target affine differs from saved target."
            )

        # ----------------------------------------------------
        # Mask correspondence metrics
        # ----------------------------------------------------

        dice = calculate_dice(
            regenerated_mask,
            saved_mask
        )

        iou = calculate_iou(
            regenerated_mask,
            saved_mask
        )

        regenerated_voxels = int(
            regenerated_mask.sum()
        )

        saved_voxels = int(
            saved_mask.sum()
        )

        mask_voxel_difference = abs(
            regenerated_voxels - saved_voxels
        )

        # ----------------------------------------------------
        # Physical centroid comparison
        # ----------------------------------------------------

        source_centroid_voxel, source_centroid_world = (
            physical_centroid(
                source_mask,
                source_affine
            )
        )

        regenerated_centroid_voxel, regenerated_centroid_world = (
            physical_centroid(
                regenerated_mask,
                regenerated_affine
            )
        )

        saved_centroid_voxel, saved_centroid_world = (
            physical_centroid(
                saved_mask,
                saved_target_affine
            )
        )

        centroid_difference_mm = float(
            np.linalg.norm(
                regenerated_centroid_world
                - saved_centroid_world
            )
        )

        source_to_target_centroid_shift_mm = float(
            np.linalg.norm(
                source_centroid_world
                - saved_centroid_world
            )
        )

        # ----------------------------------------------------
        # Physical mask extent comparison
        # ----------------------------------------------------

        source_extent = physical_extent(
            source_mask,
            source_affine
        )

        regenerated_extent = physical_extent(
            regenerated_mask,
            regenerated_affine
        )

        saved_extent = physical_extent(
            saved_mask,
            saved_target_affine
        )

        extent_regenerated_saved_difference = (
            regenerated_extent - saved_extent
        )

        extent_source_saved_difference = (
            saved_extent - source_extent
        )

        # ----------------------------------------------------
        # CT intensity comparison
        # ----------------------------------------------------

        if not np.isfinite(saved_ct).all():
            raise RuntimeError(
                "Saved target CT contains non-finite values."
            )

        if (
            saved_ct.min() < -1e-5
            or saved_ct.max() > 1.00001
        ):
            raise RuntimeError(
                "Saved target CT is outside [0,1]."
            )

        if not np.isfinite(regenerated_ct).all():
            raise RuntimeError(
                "Regenerated target CT contains non-finite values."
            )

        if regenerated_ct.shape != saved_ct.shape:
            raise RuntimeError(
                "Regenerated and saved target CT shapes differ."
            )

        ct_absolute_difference = np.abs(
            regenerated_ct - saved_ct
        )

        ct_mae = float(
            ct_absolute_difference.mean()
        )

        ct_max_abs_difference = float(
            ct_absolute_difference.max()
        )

        # ----------------------------------------------------
        # Save physical-space comparison overlay
        # ----------------------------------------------------

        comparison_path = (
            OUTPUT_DIR
            / f"{patient_id}_physical_alignment_comparison.png"
        )

        save_comparison_overlay(
            saved_ct,
            regenerated_mask,
            saved_mask,
            comparison_path,
            patient_id
        )

        # ----------------------------------------------------
        # Save detailed result
        # ----------------------------------------------------

        result = {
            "patient_id": patient_id,
            "cohort": patient["cohort"],
            "source_format": patient.get(
                "source_format",
                "NIfTI"
            ),

            "source_axis_codes": str(source_axis_codes),

            "source_shape_match": source_shape_match,
            "source_affine_max_difference":
                source_affine_difference,

            "target_shape_match": target_shape_match,
            "target_axis_codes": str(target_axis_codes),

            "target_spacing_x_mm": float(target_spacing[0]),
            "target_spacing_y_mm": float(target_spacing[1]),
            "target_spacing_z_mm": float(target_spacing[2]),

            "target_ct_affine_difference":
                target_affine_difference,

            "target_mask_affine_difference":
                mask_affine_difference,

            "ct_mask_affine_difference":
                ct_mask_affine_difference,

            "regenerated_shape_match":
                regenerated_shape_match,

            "regenerated_affine_difference":
                regenerated_affine_difference,

            "regenerated_mask_voxels":
                regenerated_voxels,

            "saved_mask_voxels":
                saved_voxels,

            "mask_voxel_difference":
                mask_voxel_difference,

            "mask_dice": dice,
            "mask_iou": iou,

            "source_centroid_x_ras_mm":
                float(source_centroid_world[0]),

            "source_centroid_y_ras_mm":
                float(source_centroid_world[1]),

            "source_centroid_z_ras_mm":
                float(source_centroid_world[2]),

            "saved_centroid_x_ras_mm":
                float(saved_centroid_world[0]),

            "saved_centroid_y_ras_mm":
                float(saved_centroid_world[1]),

            "saved_centroid_z_ras_mm":
                float(saved_centroid_world[2]),

            "regenerated_saved_centroid_difference_mm":
                centroid_difference_mm,

            "source_saved_centroid_shift_mm":
                source_to_target_centroid_shift_mm,

            "source_extent_x_mm":
                float(source_extent[0]),

            "source_extent_y_mm":
                float(source_extent[1]),

            "source_extent_z_mm":
                float(source_extent[2]),

            "saved_extent_x_mm":
                float(saved_extent[0]),

            "saved_extent_y_mm":
                float(saved_extent[1]),

            "saved_extent_z_mm":
                float(saved_extent[2]),

            "regenerated_saved_extent_difference_x_mm":
                float(extent_regenerated_saved_difference[0]),

            "regenerated_saved_extent_difference_y_mm":
                float(extent_regenerated_saved_difference[1]),

            "regenerated_saved_extent_difference_z_mm":
                float(extent_regenerated_saved_difference[2]),

            "source_saved_extent_difference_x_mm":
                float(extent_source_saved_difference[0]),

            "source_saved_extent_difference_y_mm":
                float(extent_source_saved_difference[1]),

            "source_saved_extent_difference_z_mm":
                float(extent_source_saved_difference[2]),

            "regenerated_saved_ct_mae":
                ct_mae,

            "regenerated_saved_ct_max_abs_difference":
                ct_max_abs_difference,

            "comparison_overlay":
                str(comparison_path),

            "status": "PASS",
        }

        results.append(result)

        print("Target axis codes:", target_axis_codes)
        print("Target spacing:", target_spacing)
        print("Mask Dice:", dice)
        print("Mask IoU:", iou)

        print(
            "Regenerated/saved centroid difference (mm):",
            centroid_difference_mm
        )

        print(
            "Source/saved centroid shift (mm):",
            source_to_target_centroid_shift_mm
        )

        print("CT MAE:", ct_mae)

        print(
            "CT maximum absolute difference:",
            ct_max_abs_difference
        )

        if dicom_audit is not None:
            print(
                "DICOM perpendicular position error (mm):",
                dicom_audit[
                    "maximum_perpendicular_position_error_mm"
                ]
            )

            print(
                "DICOM median slice spacing (mm):",
                dicom_audit[
                    "median_slice_spacing_mm"
                ]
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
# 8. SAVE REPORTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "step22o_alignment_results.csv",
    index=False
)

pd.DataFrame(errors).to_csv(
    OUTPUT_DIR / "step22o_errors.csv",
    index=False
)

pd.DataFrame(dicom_records).to_csv(
    OUTPUT_DIR / "step22o_dicom_geometry_audit.csv",
    index=False
)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

passed = int(
    (results_df["status"] == "PASS").sum()
)

failed = int(
    (results_df["status"] == "FAIL").sum()
)

summary = {
    "step": "22O",

    "description": (
        "Physical orientation and alignment validation "
        "of the four STEP 22N pilot patients."
    ),

    "patients_requested": len(PILOT_PATIENTS),
    "patients_passed": passed,
    "patients_failed": failed,

    "target_spacing_mm": TARGET_SPACING_MM,
    "target_coordinate_system": "RAS",

    "source_orientation_policy": {
        "CPTAC-PDA": (
            "Canonical RAS NIfTI required."
        ),
        "MSD": (
            "Canonical RAS NIfTI required."
        ),
        "TCIA-Pancreas-CT": (
            "Valid native DICOM orientation accepted; "
            "physical coordinates converted from LPS to RAS."
        ),
    },

    "dicom_audit_recorded_before_alignment_checks": True,

    "checks": [
        "Source shape and affine consistency",
        "Source orientation validation",
        "Target shape and affine consistency",
        "Target RAS orientation",
        "Target isotropic spacing",
        "Regenerated versus saved mask Dice",
        "Regenerated versus saved mask IoU",
        "Physical centroid comparison",
        "Physical mask extent comparison",
        "Regenerated versus saved CT intensity comparison",
        "DICOM geometry audit",
    ],

    "clinical_anatomical_correctness_verified": False,
    "clinical_mask_correctness_verified": False,
    "cross_dataset_clinical_equivalence_established": False,
    "model_retraining_performed": False,

    "original_data_modified": False,
    "step22n_outputs_modified": False,
    "patient_bags_modified": False,
    "checkpoints_modified": False,
}

with open(
    OUTPUT_DIR / "step22o_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 10. PRINT FINAL REPORT
# ============================================================

print("\n" + "=" * 80)
print("STEP 22O FINAL SUMMARY")
print("=" * 80)

print(
    results_df.to_string(index=False)
)

print("\nPatients requested:", len(PILOT_PATIENTS))
print("Patients passed:", passed)
print("Patients failed:", failed)

print("\nDICOM audit records:", len(dicom_records))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated reports:")
print("1. step22o_alignment_results.csv")
print("2. step22o_errors.csv")
print("3. step22o_dicom_geometry_audit.csv")
print("4. step22o_summary.json")

print("\nGenerated comparison overlays:")

for patient_id in PILOT_PATIENTS:

    print(
        OUTPUT_DIR
        / f"{patient_id}_physical_alignment_comparison.png"
    )

print("\nSTEP 22N outputs were not modified.")
print("Original data, patient bags and checkpoints were not modified.")

if failed == 0:

    print("\nSTEP 22O EXECUTION COMPLETED.")
    print("Review numerical alignment metrics and overlays.")

else:

    print("\nSTEP 22O HAS FAILURES.")
    print("Review step22o_errors.csv before proceeding.")
