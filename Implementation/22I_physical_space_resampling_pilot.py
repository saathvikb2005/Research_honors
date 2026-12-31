
from pathlib import Path
import ast
import json
import time
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom

from scipy.ndimage import map_coordinates
from nibabel.processing import resample_from_to


# ============================================================
# STEP 22I - PHYSICAL-SPACE RESAMPLING PILOT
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
    / "step22i_physical_space_resampling_pilot"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SPACING_MM = 1.798929
TARGET_SIZE = 224

# Representative pilot:
# - two CPTAC patients
# - two TCIA patients
# - includes the known anisotropic CPTAC case

PILOT_PATIENTS = [
    "C3L_00395",
    "C3L_02109",
    "PANCREAS_0001",
    "PANCREAS_0012"
]


# ============================================================
# 1. INITIALIZATION
# ============================================================

print("=" * 78)
print("STEP 22I - PHYSICAL-SPACE RESAMPLING PILOT")
print("=" * 78)

print("Target spacing:", TARGET_SPACING_MM, "mm/pixel")
print("Target dimensions:", TARGET_SIZE, "x", TARGET_SIZE)
print("Pilot patients:", PILOT_PATIENTS)

manifest = pd.read_csv(MANIFEST_PATH)
mapping = pd.read_csv(MAPPING_PATH)

manifest["patient_id"] = manifest["patient_id"].astype(str)

manifest = manifest[
    manifest["cohort"].isin(
        ["CPTAC-PDA", "TCIA-Pancreas-CT"]
    )
].copy()

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

pilot_manifest = manifest[
    manifest["patient_id"].isin(PILOT_PATIENTS)
].copy()

found_ids = set(pilot_manifest["patient_id"])
missing_ids = set(PILOT_PATIENTS) - found_ids

if missing_ids:
    raise RuntimeError(
        f"Pilot patients missing from manifest: {sorted(missing_ids)}"
    )

if len(pilot_manifest) != len(PILOT_PATIENTS):
    raise RuntimeError("Duplicate or unexpected pilot patients.")

print("\nSelected cohort distribution:")
print(pilot_manifest["cohort"].value_counts().to_string())


# ============================================================
# 2. LOAD EXISTING LOADER FUNCTIONS WITHOUT RUNNING WORKFLOW
# ============================================================

print("\nLoading existing patient loader functions...")

source_text = LOADER_PATH.read_text(encoding="utf-8")
tree = ast.parse(source_text)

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
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    and node.name in required_functions
]

loaded_names = {node.name for node in selected}
missing_functions = required_functions - loaded_names

if missing_functions:
    raise RuntimeError(
        f"Missing loader functions: {sorted(missing_functions)}"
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

module = ast.Module(body=selected, type_ignores=[])

exec(
    compile(module, str(LOADER_PATH), "exec"),
    loader_namespace
)

load_nifti_patient = loader_namespace["load_nifti_patient"]
load_tcia_patient = loader_namespace["load_tcia_patient"]
read_dicom_ct_series = loader_namespace["read_dicom_ct_series"]

print("Loaded functions:", len(loaded_names))


# ============================================================
# 3. PHYSICAL-SPACE IN-PLANE RESAMPLING
# ============================================================

def resample_volume_inplane(
    ct_zyx,
    mask_zyx,
    spacing_x,
    spacing_y,
    target_spacing,
    target_size
):
    """
    Resample every axial slice onto a fixed physical in-plane grid.

    Input:
        CT: Z,Y,X
        Mask: Z,Y,X

    Output:
        CT: Z,224,224
        Mask: Z,224,224

    CT interpolation: linear
    Mask interpolation: nearest-neighbour

    The output FOV is centered on the 3D pancreas-mask
    bounding-box center in the in-plane dimensions.

    Original slice count and slice ordering are preserved.
    """

    if ct_zyx.shape != mask_zyx.shape:
        raise ValueError(
            f"CT/mask shape mismatch: "
            f"{ct_zyx.shape} vs {mask_zyx.shape}"
        )

    if ct_zyx.ndim != 3:
        raise ValueError("Expected 3D Z,Y,X arrays.")

    coords = np.argwhere(mask_zyx > 0)

    if len(coords) == 0:
        raise ValueError("Empty pancreas mask.")

    # Pancreas bounding-box center in Z,Y,X coordinates.
    _, y_min, x_min = coords.min(axis=0)
    _, y_max, x_max = coords.max(axis=0)

    center_y = (y_min + y_max) / 2.0
    center_x = (x_min + x_max) / 2.0

    # Output pixel centers relative to physical center.
    output_axis = (
        np.arange(target_size, dtype=np.float32)
        - (target_size - 1) / 2.0
    )

    # Convert output physical coordinates to source voxel indices.
    source_x = (
        center_x
        + output_axis * target_spacing / spacing_x
    )

    source_y = (
        center_y
        + output_axis * target_spacing / spacing_y
    )

    grid_y, grid_x = np.meshgrid(
        source_y,
        source_x,
        indexing="ij"
    )

    coordinates = np.stack(
        [grid_y, grid_x],
        axis=0
    )

    output_ct = np.zeros(
        (ct_zyx.shape[0], target_size, target_size),
        dtype=np.float32
    )

    output_mask = np.zeros(
        (mask_zyx.shape[0], target_size, target_size),
        dtype=np.uint8
    )

    for z in range(ct_zyx.shape[0]):

        # CT: linear interpolation.
        output_ct[z] = map_coordinates(
            ct_zyx[z].astype(np.float32),
            coordinates,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False
        )

        # Pancreas mask: nearest-neighbour interpolation.
        output_mask[z] = (
            map_coordinates(
                mask_zyx[z].astype(np.float32),
                coordinates,
                order=0,
                mode="constant",
                cval=0.0,
                prefilter=False
            ) > 0.5
        ).astype(np.uint8)

    geometry = {
        "center_x_source_voxel": float(center_x),
        "center_y_source_voxel": float(center_y),
        "bbox_width_source_voxels": int(x_max - x_min + 1),
        "bbox_height_source_voxels": int(y_max - y_min + 1),
        "source_spacing_x_mm": float(spacing_x),
        "source_spacing_y_mm": float(spacing_y),
        "target_spacing_mm": float(target_spacing),
        "target_size": int(target_size),
        "target_fov_mm": float(target_size * target_spacing)
    }

    return output_ct, output_mask, geometry


# ============================================================
# 4. LOAD PATIENT IN Z,Y,X ORDER
# ============================================================

def load_patient_zyx(row):

    cohort = str(row["cohort"])

    if cohort == "CPTAC-PDA":

        patient = load_nifti_patient(row)

        # Canonical NIfTI arrays are X,Y,Z.
        ct = np.asarray(patient["ct"], dtype=np.float32)
        mask = np.asarray(
            patient["pancreas_mask"],
            dtype=np.uint8
        )

        if ct.ndim != 3 or mask.ndim != 3:
            raise ValueError("CPTAC volumes must be 3D.")

        original_shape = ct.shape

        # Convert both arrays to Z,Y,X.
        ct = np.transpose(ct, (2, 1, 0))
        mask = np.transpose(mask, (2, 1, 0))

        spacing = np.asarray(
            patient["spacing"],
            dtype=float
        )

        spacing_x = float(spacing[0])
        spacing_y = float(spacing[1])
        spacing_z = float(spacing[2])

        axis_order = "NIFTI_XYZ_TO_ZYX"

    elif cohort == "TCIA-Pancreas-CT":

        patient = load_tcia_patient(row)

        # DICOM loader already returns Z,Y,X.
        ct = np.asarray(patient["ct"], dtype=np.float32)
        mask = np.asarray(
            patient["pancreas_mask"],
            dtype=np.uint8
        )

        original_shape = ct.shape

        ct_information = read_dicom_ct_series(
            row["dicom_directory"]
        )

        pixel_spacing = np.asarray(
            ct_information["pixel_spacing"],
            dtype=float
        )

        # DICOM PixelSpacing is row(Y), column(X).
        spacing_y = float(pixel_spacing[0])
        spacing_x = float(pixel_spacing[1])

        locations = np.asarray(
            ct_information["locations"],
            dtype=float
        )

        if len(locations) > 1:
            spacing_z = float(
                np.median(np.abs(np.diff(locations)))
            )
        else:
            spacing_z = float("nan")

        axis_order = "DICOM_ZYX_UNCHANGED"

    else:
        raise ValueError(f"Unsupported cohort: {cohort}")

    if ct.shape != mask.shape:
        raise ValueError(
            f"CT/mask shape mismatch for {row['patient_id']}: "
            f"{ct.shape} vs {mask.shape}"
        )

    if mask.sum() == 0:
        raise ValueError("Empty pancreas mask.")

    if not np.isfinite(spacing_x) or spacing_x <= 0:
        raise ValueError("Invalid X spacing.")

    if not np.isfinite(spacing_y) or spacing_y <= 0:
        raise ValueError("Invalid Y spacing.")

    return {
        "ct": ct,
        "mask": mask,
        "spacing_x": spacing_x,
        "spacing_y": spacing_y,
        "spacing_z": spacing_z,
        "axis_order": axis_order,
        "original_shape": original_shape
    }


# ============================================================
# 5. PROCESS PILOT PATIENTS
# ============================================================

results = []
errors = []

start_time = time.time()

for index, (_, row) in enumerate(
    pilot_manifest.iterrows(),
    start=1
):

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])

    print("\n" + "-" * 72)
    print(f"[{index}/{len(pilot_manifest)}] {patient_id} | {cohort}")

    try:

        data = load_patient_zyx(row)

        ct = data["ct"]
        mask = data["mask"]

        spacing_x = data["spacing_x"]
        spacing_y = data["spacing_y"]

        source_mask_voxels = int(mask.sum())

        source_mask_area = (
            source_mask_voxels * spacing_x * spacing_y
        )

        output_ct, output_mask, geometry = (
            resample_volume_inplane(
                ct_zyx=ct,
                mask_zyx=mask,
                spacing_x=spacing_x,
                spacing_y=spacing_y,
                target_spacing=TARGET_SPACING_MM,
                target_size=TARGET_SIZE
            )
        )

        output_mask_voxels = int(output_mask.sum())

        output_mask_area = (
            output_mask_voxels
            * TARGET_SPACING_MM
            * TARGET_SPACING_MM
        )

        if source_mask_area > 0:
            area_ratio = output_mask_area / source_mask_area
            area_error_percent = (
                abs(area_ratio - 1.0) * 100.0
            )
        else:
            area_ratio = float("nan")
            area_error_percent = float("nan")

        # Detect mask pixels touching the output boundary.
        boundary_mask_pixels = int(
            output_mask[:, 0, :].sum()
            + output_mask[:, -1, :].sum()
            + output_mask[:, :, 0].sum()
            + output_mask[:, :, -1].sum()
        )

        mask_touches_boundary = boundary_mask_pixels > 0

        # Check whether output contains any mask.
        if output_mask_voxels == 0:
            raise RuntimeError(
                "Resampled pancreas mask is empty."
            )

        # Save output without modifying original bags.
        patient_output = OUTPUT_DIR / patient_id
        patient_output.mkdir(parents=True, exist_ok=True)

        output_npz = patient_output / "resampled_pilot.npz"

        np.savez_compressed(
            output_npz,
            images=output_ct[:, None, :, :].astype(np.float32),
            masks=output_mask[:, None, :, :].astype(np.uint8),
            target_spacing_mm=np.float32(TARGET_SPACING_MM),
            patient_id=np.asarray(patient_id),
            cohort=np.asarray(cohort)
        )

        # Select a slice containing the largest mask area.
        slice_mask_counts = output_mask.reshape(
            output_mask.shape[0], -1
        ).sum(axis=1)

        preview_z = int(np.argmax(slice_mask_counts))

        # Save a preview using matplotlib.
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(
                1, 2,
                figsize=(10, 5)
            )

            axes[0].imshow(
                ct[preview_z],
                cmap="gray",
                origin="lower"
            )
            axes[0].contour(
                mask[preview_z],
                levels=[0.5],
                colors="red",
                linewidths=0.7
            )
            axes[0].set_title(
                f"Original | {patient_id}"
            )
            axes[0].axis("off")

            axes[1].imshow(
                output_ct[preview_z],
                cmap="gray",
                origin="lower"
            )
            axes[1].contour(
                output_mask[preview_z],
                levels=[0.5],
                colors="red",
                linewidths=0.7
            )
            axes[1].set_title(
                f"Resampled | {TARGET_SPACING_MM:.4f} mm"
            )
            axes[1].axis("off")

            plt.tight_layout()

            preview_path = patient_output / "preview.png"

            plt.savefig(
                preview_path,
                dpi=150,
                bbox_inches="tight"
            )

            plt.close(fig)

        except Exception as preview_error:
            preview_path = None
            print("Preview warning:", str(preview_error))

        result = {
            "patient_id": patient_id,
            "cohort": cohort,
            "label": int(row["label"]),

            "axis_order": data["axis_order"],
            "source_shape_zyx": str(tuple(ct.shape)),
            "output_shape_zyx": str(tuple(output_ct.shape)),

            "source_spacing_x_mm": spacing_x,
            "source_spacing_y_mm": spacing_y,
            "source_spacing_z_mm": data["spacing_z"],

            "target_spacing_mm": TARGET_SPACING_MM,
            "target_fov_mm": TARGET_SIZE * TARGET_SPACING_MM,

            "source_mask_voxels": source_mask_voxels,
            "output_mask_voxels": output_mask_voxels,

            "source_mask_area_mm2_slice_sum": source_mask_area,
            "output_mask_area_mm2_slice_sum": output_mask_area,

            "mask_area_ratio": area_ratio,
            "mask_area_absolute_error_percent": area_error_percent,

            "boundary_mask_pixels": boundary_mask_pixels,
            "mask_touches_output_boundary": mask_touches_boundary,

            "preview_slice": preview_z,
            "output_npz": str(output_npz),
            "preview_path": (
                str(preview_path) if preview_path else ""
            ),

            "status": "PASS"
        }

        results.append(result)

        print("Axis order:", data["axis_order"])
        print("Source shape:", ct.shape)
        print("Output shape:", output_ct.shape)
        print("Source spacing:", spacing_x, "x", spacing_y)
        print("Source mask voxels:", source_mask_voxels)
        print("Output mask voxels:", output_mask_voxels)
        print("Mask area error (%):", round(area_error_percent, 3))
        print("Mask touches output boundary:", mask_touches_boundary)
        print("Saved:", output_npz)

        del data, ct, mask, output_ct, output_mask

    except Exception as exc:

        errors.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc),
            "traceback": traceback.format_exc()
        })

        print("ERROR:", str(exc))


# ============================================================
# 6. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)
errors_df = pd.DataFrame(errors)

results_df.to_csv(
    OUTPUT_DIR / "step22i_patient_results.csv",
    index=False
)

errors_df.to_csv(
    OUTPUT_DIR / "step22i_errors.csv",
    index=False
)


# ============================================================
# 7. PILOT SUMMARY
# ============================================================

elapsed = time.time() - start_time

if len(results_df):

    summary_rows = []

    for cohort, group in results_df.groupby("cohort"):

        summary_rows.append({
            "cohort": cohort,
            "patients": len(group),
            "mean_mask_area_error_percent": float(
                group["mask_area_absolute_error_percent"].mean()
            ),
            "maximum_mask_area_error_percent": float(
                group["mask_area_absolute_error_percent"].max()
            ),
            "patients_touching_boundary": int(
                group["mask_touches_output_boundary"].sum()
            ),
            "patients_pass": int(
                (group["status"] == "PASS").sum()
            )
        })

    summary_df = pd.DataFrame(summary_rows)

else:
    summary_df = pd.DataFrame()

summary_df.to_csv(
    OUTPUT_DIR / "step22i_cohort_summary.csv",
    index=False
)


# ============================================================
# 8. REPORT
# ============================================================

report_lines = [
    "STEP 22I - PHYSICAL-SPACE RESAMPLING PILOT",
    "=" * 72,

    f"Selected patients: {len(PILOT_PATIENTS)}",
    f"Successful patients: {len(results_df)}",
    f"Failed patients: {len(errors_df)}",

    f"Target spacing: {TARGET_SPACING_MM} mm",
    f"Target dimensions: {TARGET_SIZE} x {TARGET_SIZE}",
    f"Target FOV: {TARGET_SIZE * TARGET_SPACING_MM:.6f} mm",

    "",
    "PATIENT RESULTS",
    "-" * 72,
    results_df.to_string(index=False)
    if len(results_df) else "No successful patients.",

    "",
    "COHORT SUMMARY",
    "-" * 72,
    summary_df.to_string(index=False)
    if len(summary_df) else "No summary available.",

    "",
    "METHOD",
    "-" * 72,
    "CPTAC NIfTI arrays converted from XYZ to ZYX.",
    "TCIA DICOM arrays retained in ZYX.",
    "CT resampled using linear interpolation.",
    "Pancreas mask resampled using nearest-neighbour interpolation.",
    "Target grid: 224 x 224 at pooled candidate spacing.",
    "Target grid centered on pancreas-mask bounding-box center.",
    "Original slice count and slice ordering retained.",
    "No through-plane resampling performed.",

    "",
    "LIMITATIONS",
    "-" * 72,
    "This is an oracle-centered in-plane resampling pilot.",
    "It does not establish automatic pancreas localization.",
    "Mask area error is an approximation of physical-area preservation.",
    "Boundary contact requires visual review.",
    "This does not establish tumour preservation or diagnostic performance.",
    "Four patients are not sufficient for cohort-wide validation.",

    "",
    "MODIFICATION STATUS",
    "-" * 72,
    "Original CT: NOT MODIFIED",
    "Original pancreas masks: NOT MODIFIED",
    "Existing patient bags: NOT MODIFIED",
    "Existing model checkpoints: NOT MODIFIED",
    "Models retrained: NO",

    "",
    f"Runtime seconds: {elapsed:.2f}"
]

(OUTPUT_DIR / "step22i_report.txt").write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# ============================================================
# 9. SUMMARY JSON
# ============================================================

summary_json = {
    "step": "22I",
    "status": (
        "COMPLETED"
        if len(results_df) == len(PILOT_PATIENTS)
        and len(errors_df) == 0
        else "COMPLETED_WITH_ERRORS"
    ),

    "selected_patients": PILOT_PATIENTS,
    "successful_patients": int(len(results_df)),
    "failed_patients": int(len(errors_df)),

    "target_spacing_mm": TARGET_SPACING_MM,
    "target_size": TARGET_SIZE,
    "target_fov_mm": TARGET_SIZE * TARGET_SPACING_MM,

    "ct_interpolation": "linear",
    "mask_interpolation": "nearest",
    "through_plane_resampling": False,

    "source_ct_modified": False,
    "source_masks_modified": False,
    "existing_bags_modified": False,
    "checkpoints_modified": False,
    "models_retrained": False,

    "runtime_seconds": float(elapsed)
}

with open(
    OUTPUT_DIR / "step22i_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary_json, f, indent=4)


# ============================================================
# 10. FINAL CONSOLE OUTPUT
# ============================================================

print("\n" + "=" * 78)
print("STEP22I PHYSICAL-SPACE RESAMPLING PILOT COMPLETED")
print("=" * 78)

print("Successful patients:", len(results_df))
print("Failed patients:", len(errors_df))

print("\nPATIENT RESULTS")

if len(results_df):
    print(
        results_df[
            [
                "patient_id",
                "cohort",
                "source_spacing_x_mm",
                "source_spacing_y_mm",
                "mask_area_absolute_error_percent",
                "mask_touches_output_boundary",
                "status"
            ]
        ].to_string(index=False)
    )

print("\nCOHORT SUMMARY")

if len(summary_df):
    print(summary_df.to_string(index=False))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nOriginal data, bags and checkpoints were not modified.")
