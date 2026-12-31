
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
# STEP 22K - PHYSICAL-SPACE RESAMPLING PILOT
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

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22k_physical_space_resampling_pilot"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PILOT_PATIENTS = [
    "C3L_00395",
    "C3L_02109",
    "PANCREAS_0001",
    "PANCREAS_0012",
]

TARGET_SPACING_MM = 1.8

# Explicit coordinate conversion:
# DICOM patient coordinates = LPS
# NIfTI canonical coordinates = RAS
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])

np.set_printoptions(precision=5, suppress=True)


# ============================================================
# 1. LOAD ORIGINAL LOADER FUNCTIONS WITHOUT RUNNING SMOKE TEST
# ============================================================

print("=" * 78)
print("STEP 22K - PHYSICAL-SPACE RESAMPLING PILOT")
print("=" * 78)

if not LOADER_PATH.is_file():
    raise FileNotFoundError(LOADER_PATH)

source = LOADER_PATH.read_text(encoding="utf-8")
tree = ast.parse(source)

function_names = {
    "normalize_ct",
    "load_nifti_patient",
    "read_dicom_ct_series",
    "get_frame_referenced_sop_uids",
    "load_tcia_pancreas_seg",
    "load_tcia_patient",
}

function_nodes = [
    node for node in tree.body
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

namespace = {
    "Path": Path,
    "np": np,
    "pd": pd,
    "nib": nib,
    "pydicom": pydicom,
    "resample_from_to": resample_from_to,
    "LOWER_BOUND": -200.0,
    "UPPER_BOUND": 300.0,
    "mapping_lookup": mapping_lookup,
}

# Use frozen intensity settings if available.
config_path = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

if config_path.is_file():
    config = json.loads(config_path.read_text(encoding="utf-8"))
    namespace["LOWER_BOUND"] = float(
        config["intensity"]["lower_bound"]
    )
    namespace["UPPER_BOUND"] = float(
        config["intensity"]["upper_bound"]
    )
else:
    raise FileNotFoundError(
        f"Frozen preprocessing config missing: {config_path}"
    )

module = ast.Module(body=function_nodes, type_ignores=[])
exec(compile(module, str(LOADER_PATH), "exec"), namespace)

print("Original loader functions loaded:", sorted(found))
print("Target spacing:", TARGET_SPACING_MM, "mm isotropic")
print("Coordinate convention: RAS")
print("CT interpolation: linear")
print("Mask interpolation: nearest neighbour")


# ============================================================
# 2. GEOMETRY HELPERS
# ============================================================

def dicom_ras_affine(ct_info):
    """
    Construct affine for DICOM volume.

    DICOM loader array order: Z,Y,X.
    Affine voxel order: X,Y,Z.
    DICOM patient coordinates: LPS.
    Returned affine coordinates: RAS.
    """

    datasets = ct_info["datasets"]
    locations = np.asarray(ct_info["locations"], dtype=float)

    if len(datasets) < 2:
        raise RuntimeError("At least two CT slices required.")

    orientation = np.asarray(
        ct_info["orientation"], dtype=float
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    normal = np.cross(row_direction, column_direction)
    normal = normal / np.linalg.norm(normal)

    pixel_spacing = np.asarray(
        ct_info["pixel_spacing"], dtype=float
    )

    slice_spacing = float(np.median(np.diff(locations)))

    origin_lps = np.asarray(
        datasets[0].ImagePositionPatient,
        dtype=float
    )

    affine_lps = np.eye(4, dtype=float)

    # DICOM first IOP triplet: direction of increasing columns.
    affine_lps[:3, 0] = row_direction * pixel_spacing[1]

    # DICOM second IOP triplet: direction of increasing rows.
    affine_lps[:3, 1] = column_direction * pixel_spacing[0]

    affine_lps[:3, 2] = normal * slice_spacing
    affine_lps[:3, 3] = origin_lps

    affine_ras = LPS_TO_RAS @ affine_lps

    return affine_ras


def volume_corners(shape, affine):
    """Return all eight voxel-centre corner coordinates in world space."""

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
    """
    Construct axis-aligned RAS grid covering the complete
    source volume's voxel-centre bounding box.
    """

    corners = volume_corners(shape, affine)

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

    return tuple(target_shape.tolist()), target_affine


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


def create_overlay(ct, mask, output_path, patient_id, title):
    """
    Save an axial overlay at the slice with the largest
    pancreas-mask area.
    """

    areas = mask.sum(axis=(0, 1))

    if areas.max() == 0:
        raise RuntimeError("Cannot create overlay from empty mask.")

    z_index = int(np.argmax(areas))

    image = ct[:, :, z_index].T
    segmentation = mask[:, :, z_index].T

    fig, ax = plt.subplots(figsize=(8, 8))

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
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 3. LOAD A PATIENT WITH VALID PHYSICAL AFFINE
# ============================================================

def load_patient_with_geometry(row):

    cohort = str(row["cohort"])

    if cohort in ["CPTAC-PDA", "MSD"]:

        patient = namespace["load_nifti_patient"](row)

        ct = patient["ct"]
        mask = patient["pancreas_mask"]
        affine = np.asarray(patient["affine"], dtype=float)

        if nib.aff2axcodes(affine) != ("R", "A", "S"):
            raise RuntimeError(
                f"{patient['patient_id']}: NIfTI affine is not RAS"
            )

        return patient, affine

    if cohort == "TCIA-Pancreas-CT":

        ct_info = namespace["read_dicom_ct_series"](
            row["dicom_directory"]
        )

        mask, matched_frames = namespace[
            "load_tcia_pancreas_seg"
        ](
            row["pancreas_mask_path"],
            ct_info
        )

        ct_zyx = ct_info["volume"]

        if ct_zyx.shape != mask.shape:
            raise RuntimeError("DICOM CT/SEG shape mismatch.")

        # Convert array order Z,Y,X -> X,Y,Z.
        ct = np.transpose(ct_zyx, (2, 1, 0))
        mask_xyz = np.transpose(mask, (2, 1, 0))

        affine = dicom_ras_affine(ct_info)

        patient = {
            "patient_id": str(row["patient_id"]),
            "cohort": cohort,
            "label": int(row["label"]),
            "ct": ct.astype(np.float32),
            "pancreas_mask": mask_xyz.astype(np.uint8),
            "source_format": "DICOM",
            "matched_seg_frames": matched_frames,
        }

        return patient, affine

    raise ValueError(f"Unsupported cohort: {cohort}")


# ============================================================
# 4. RESAMPLE CT AND MASK TO COMMON RAS GRID
# ============================================================

results = []
errors = []

for patient_number, patient_id in enumerate(PILOT_PATIENTS, start=1):

    print("\n" + "-" * 78)
    print(f"[{patient_number}/{len(PILOT_PATIENTS)}] {patient_id}")
    print("-" * 78)

    try:

        matches = manifest[
            manifest["patient_id"].astype(str) == patient_id
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one manifest row, found {len(matches)}"
            )

        row = matches.iloc[0]

        patient, source_affine = load_patient_with_geometry(row)

        ct = np.asarray(patient["ct"], dtype=np.float32)
        mask = np.asarray(
            patient["pancreas_mask"], dtype=np.uint8
        )

        if ct.shape != mask.shape:
            raise RuntimeError("Source CT and mask shapes differ.")

        if ct.ndim != 3:
            raise RuntimeError("Expected a 3D source volume.")

        if not np.isfinite(ct).all():
            raise RuntimeError("Source CT contains non-finite values.")

        if mask.sum() == 0:
            raise RuntimeError("Source pancreas mask is empty.")

        # Source image and mask share the same physical grid.
        source_img = nib.Nifti1Image(ct, source_affine)
        source_mask_img = nib.Nifti1Image(mask, source_affine)

        target_shape, target_affine = make_common_ras_grid(
            ct.shape,
            source_affine,
            TARGET_SPACING_MM
        )

        print("Source shape:", ct.shape)
        print("Target shape:", target_shape)
        print("Source spacing:",
              nib.affines.voxel_sizes(source_affine))
        print("Target spacing:",
              nib.affines.voxel_sizes(target_affine))

        # CT: linear interpolation.
        resampled_ct_img = resample_from_to(
            source_img,
            (target_shape, target_affine),
            order=1,
            mode="constant",
            cval=0.0
        )

        # Mask: nearest-neighbour interpolation.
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
            resampled_mask_img.get_fdata(dtype=np.float32) > 0.5
        ).astype(np.uint8)

        if not np.isfinite(resampled_ct).all():
            raise RuntimeError("Resampled CT contains non-finite values.")

        if resampled_mask.sum() == 0:
            raise RuntimeError(
                "Pancreas mask disappeared after resampling."
            )

        # Verify mask values remain binary.
        unique_mask_values = np.unique(resampled_mask).tolist()

        if not set(unique_mask_values).issubset({0, 1}):
            raise RuntimeError("Resampled mask is not binary.")

        source_voxels = int(mask.sum())
        target_voxels = int(resampled_mask.sum())

        retention = (
            100.0 * target_voxels / source_voxels
        )

        source_extent = mask_world_extent(mask, source_affine)
        target_extent = mask_world_extent(
            resampled_mask, target_affine
        )

        # Save before/after overlays.
        patient_dir = OUTPUT_DIR / patient_id
        patient_dir.mkdir(parents=True, exist_ok=True)

        create_overlay(
            ct,
            mask,
            patient_dir / "source_overlay.png",
            patient_id,
            "SOURCE"
        )

        create_overlay(
            resampled_ct,
            resampled_mask,
            patient_dir / "resampled_overlay.png",
            patient_id,
            "RESAMPLED"
        )

        # Save resampled volumes separately.
        nib.save(
            nib.Nifti1Image(resampled_ct, target_affine),
            str(patient_dir / "ct_resampled_1p8mm_RAS.nii.gz")
        )

        nib.save(
            nib.Nifti1Image(
                resampled_mask.astype(np.uint8),
                target_affine
            ),
            str(patient_dir / "pancreas_mask_resampled_1p8mm_RAS.nii.gz")
        )

        np.savez_compressed(
            patient_dir / "geometry_metadata.npz",
            source_affine=source_affine,
            target_affine=target_affine,
            source_shape=np.asarray(ct.shape),
            target_shape=np.asarray(target_shape),
            target_spacing_mm=np.asarray(
                [TARGET_SPACING_MM] * 3
            ),
        )

        result = {
            "patient_id": patient_id,
            "cohort": patient["cohort"],
            "source_format": patient["source_format"],
            "source_shape": str(ct.shape),
            "target_shape": str(target_shape),
            "source_mask_voxels": source_voxels,
            "resampled_mask_voxels": target_voxels,
            "mask_voxel_count_ratio_percent": retention,
            "source_mask_extent_x_mm": source_extent[0],
            "source_mask_extent_y_mm": source_extent[1],
            "source_mask_extent_z_mm": source_extent[2],
            "resampled_mask_extent_x_mm": target_extent[0],
            "resampled_mask_extent_y_mm": target_extent[1],
            "resampled_mask_extent_z_mm": target_extent[2],
            "target_spacing_mm": TARGET_SPACING_MM,
            "status": "PASS",
        }

        results.append(result)

        print("Source mask voxels:", source_voxels)
        print("Resampled mask voxels:", target_voxels)
        print("Voxel-count ratio (%):", round(retention, 2))
        print("Source physical mask extent:", source_extent)
        print("Resampled physical mask extent:", target_extent)
        print("Status: PASS")

    except Exception as error:

        traceback.print_exc()

        errors.append({
            "patient_id": patient_id,
            "error": str(error)
        })

        results.append({
            "patient_id": patient_id,
            "status": "FAIL",
            "error": str(error)
        })


# ============================================================
# 5. SAVE AUDIT REPORTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "step22k_resampling_results.csv",
    index=False
)

pd.DataFrame(errors).to_csv(
    OUTPUT_DIR / "step22k_errors.csv",
    index=False
)

summary = {
    "step": "22K",
    "patients_requested": len(PILOT_PATIENTS),
    "patients_passed": int(
        (results_df["status"] == "PASS").sum()
    ),
    "patients_failed": int(
        (results_df["status"] == "FAIL").sum()
    ),
    "target_spacing_mm": TARGET_SPACING_MM,
    "coordinate_system": "RAS",
    "ct_interpolation": "linear",
    "mask_interpolation": "nearest",
    "original_data_modified": False,
    "existing_bags_modified": False,
    "checkpoints_modified": False,
}

with open(
    OUTPUT_DIR / "step22k_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 78)
print("STEP 22K SUMMARY")
print("=" * 78)

print(results_df.to_string(index=False))
print("\nPassed:", summary["patients_passed"])
print("Failed:", summary["patients_failed"])
print("Output:", OUTPUT_DIR)

if summary["patients_failed"] == 0:
    print("\nSTEP 22K PILOT EXECUTION COMPLETED.")
    print("Manual overlay review is still required.")
else:
    print("\nSTEP 22K HAS FAILURES. REVIEW ERROR REPORT.")

print("\nOriginal source data, patient bags and checkpoints were not modified.")
