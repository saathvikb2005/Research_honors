
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom

from nibabel.processing import resample_from_to


# ============================================================
# STEP 22D
# ACTUAL CT AND PANCREAS MASK GEOMETRY AUDIT
#
# READ ONLY
# No images, masks, bags or checkpoints are modified.
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "preprocessing"
    / "step22d_actual_ct_mask_geometry_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUTPUT_DIR / "step22d_audit_report.txt"
CSV_PATH = OUTPUT_DIR / "step22d_patient_geometry_results.csv"
JSON_PATH = OUTPUT_DIR / "step22d_summary.json"


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def safe_float(value):
    try:
        return float(value)
    except Exception:
        return np.nan


def direction_vector(affine, axis):
    vector = np.asarray(affine[:3, axis], dtype=float)
    norm = np.linalg.norm(vector)

    if norm == 0:
        return None

    return vector / norm


def orientation_string(affine):
    try:
        return "".join(nib.aff2axcodes(affine))
    except Exception:
        return "UNKNOWN"


def get_sequence_item(dataset, sequence_name):
    sequence = getattr(dataset, sequence_name, None)

    if sequence and len(sequence) > 0:
        return sequence[0]

    return None


def get_frame_sequence_item(frame_group, shared_group, name):
    item = get_sequence_item(frame_group, name)

    if item is not None:
        return item

    if shared_group is not None:
        return get_sequence_item(shared_group, name)

    return None


def get_seg_references(frame_group):
    references = []

    derivations = getattr(
        frame_group,
        "DerivationImageSequence",
        []
    )

    for derivation in derivations:
        sources = getattr(
            derivation,
            "SourceImageSequence",
            []
        )

        for source in sources:
            uid = getattr(
                source,
                "ReferencedSOPInstanceUID",
                None
            )

            if uid:
                references.append(str(uid))

    if not references:
        sources = getattr(
            frame_group,
            "SourceImageSequence",
            []
        )

        for source in sources:
            uid = getattr(
                source,
                "ReferencedSOPInstanceUID",
                None
            )

            if uid:
                references.append(str(uid))

    return list(dict.fromkeys(references))


def vector_angle_degrees(a, b):
    if a is None or b is None:
        return np.nan

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 or nb == 0:
        return np.nan

    cosine = np.dot(a, b) / (na * nb)
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


# ------------------------------------------------------------
# NIfTI audit
# ------------------------------------------------------------

def audit_nifti(row):
    result = {
        "patient_id": str(row["patient_id"]),
        "cohort": str(row["cohort"]),
        "source_type": "NIFTI",
        "status": "FAIL"
    }

    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    if not ct_path.is_file():
        raise FileNotFoundError(f"CT missing: {ct_path}")

    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask missing: {mask_path}")

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    if len(ct_img.shape) != 3 or len(mask_img.shape) != 3:
        raise ValueError("Expected 3D CT and mask.")

    ct_original_shape = tuple(ct_img.shape)
    mask_original_shape = tuple(mask_img.shape)

    ct_original_affine = np.asarray(ct_img.affine, dtype=float)
    mask_original_affine = np.asarray(mask_img.affine, dtype=float)

    # Exact Step 6 NIfTI operation.
    ct_ras = nib.as_closest_canonical(ct_img)

    mask_aligned = resample_from_to(
        mask_img,
        (ct_ras.shape, ct_ras.affine),
        order=0
    )

    # Verify resulting CT and mask grids.
    grid_shape_match = (
        tuple(ct_ras.shape) == tuple(mask_aligned.shape)
    )

    affine_difference = float(
        np.max(
            np.abs(
                np.asarray(ct_ras.affine)
                - np.asarray(mask_aligned.affine)
            )
        )
    )

    grid_affine_match = affine_difference < 1e-5

    # Load arrays for basic mask integrity checks.
    ct_array = ct_ras.get_fdata(dtype=np.float32)
    mask_array = mask_aligned.get_fdata(dtype=np.float32)

    mask_binary = mask_array > 0

    mask_voxels = int(np.count_nonzero(mask_binary))

    # Exact Step 6 array transposition.
    ct_final_order = np.transpose(ct_array, (2, 1, 0))
    mask_final_order = np.transpose(mask_binary, (2, 1, 0))

    final_shape_match = (
        ct_final_order.shape == mask_final_order.shape
    )

    # Determine physical directions of final array axes.
    # Final axis 0 corresponds to canonical RAS axis 2.
    # Final axis 1 corresponds to canonical RAS axis 1.
    # Final axis 2 corresponds to canonical RAS axis 0.

    affine = np.asarray(ct_ras.affine, dtype=float)

    final_axis_directions = [
        direction_vector(affine, 2),
        direction_vector(affine, 1),
        direction_vector(affine, 0)
    ]

    direction_labels = [
        nib.aff2axcodes(
            np.column_stack(
                (
                    np.eye(3),
                    np.zeros(3)
                )
            )
        )
    ]

    # Physical spacing in final array-axis order.
    voxel_spacing = np.sqrt(
        np.sum(affine[:3, :3] ** 2, axis=0)
    )

    final_spacing = [
        float(voxel_spacing[2]),
        float(voxel_spacing[1]),
        float(voxel_spacing[0])
    ]

    result.update({
        "ct_original_shape": str(ct_original_shape),
        "mask_original_shape": str(mask_original_shape),
        "ct_original_orientation": orientation_string(
            ct_original_affine
        ),
        "mask_original_orientation": orientation_string(
            mask_original_affine
        ),
        "ct_ras_shape": str(tuple(ct_ras.shape)),
        "ct_ras_orientation": orientation_string(ct_ras.affine),
        "mask_aligned_shape": str(tuple(mask_aligned.shape)),
        "mask_aligned_orientation": orientation_string(
            mask_aligned.affine
        ),
        "final_array_shape": str(ct_final_order.shape),
        "final_spacing_axis0_mm": final_spacing[0],
        "final_spacing_axis1_mm": final_spacing[1],
        "final_spacing_axis2_mm": final_spacing[2],
        "mask_voxels_after_alignment": mask_voxels,
        "grid_shape_match": grid_shape_match,
        "grid_affine_match": grid_affine_match,
        "grid_affine_max_abs_difference": affine_difference,
        "final_shape_match": final_shape_match,
        "ct_mask_same_grid": (
            grid_shape_match
            and grid_affine_match
            and final_shape_match
        ),
        "status": "PASS"
    })

    return result


# ------------------------------------------------------------
# DICOM CT + SEG audit
# ------------------------------------------------------------

def audit_dicom(row):
    result = {
        "patient_id": str(row["patient_id"]),
        "cohort": str(row["cohort"]),
        "source_type": "DICOM",
        "status": "FAIL"
    }

    dicom_directory = Path(str(row["dicom_directory"]))
    seg_path = Path(str(row["pancreas_mask_path"]))

    if not dicom_directory.is_dir():
        raise FileNotFoundError(
            f"DICOM directory missing: {dicom_directory}"
        )

    if not seg_path.is_file():
        raise FileNotFoundError(
            f"DICOM SEG missing: {seg_path}"
        )

    # Read CT headers.
    ct_datasets = []

    for path in dicom_directory.iterdir():
        if not path.is_file():
            continue

        try:
            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True
            )

            if (
                str(getattr(ds, "Modality", "")) == "CT"
                and hasattr(ds, "SOPInstanceUID")
            ):
                ct_datasets.append(ds)

        except Exception:
            continue

    if not ct_datasets:
        raise RuntimeError("No readable CT DICOM headers.")

    series_uids = {
        str(ds.SeriesInstanceUID)
        for ds in ct_datasets
    }

    if len(series_uids) != 1:
        raise RuntimeError(
            f"Expected one CT series, found {len(series_uids)}"
        )

    reference = ct_datasets[0]

    iop = np.asarray(
        reference.ImageOrientationPatient,
        dtype=float
    )

    row_direction = iop[:3]
    column_direction = iop[3:]

    normal = np.cross(
        row_direction,
        column_direction
    )

    normal /= np.linalg.norm(normal)

    pixel_spacing = np.asarray(
        reference.PixelSpacing,
        dtype=float
    )

    rows = int(reference.Rows)
    cols = int(reference.Columns)

    # Build CT SOP UID lookup and physical positions.
    ct_lookup = {}
    ct_positions = {}

    for ds in ct_datasets:
        uid = str(ds.SOPInstanceUID)

        position = np.asarray(
            ds.ImagePositionPatient,
            dtype=float
        )

        ct_lookup[uid] = ds
        ct_positions[uid] = position

    projected_positions = [
        float(np.dot(position, normal))
        for position in ct_positions.values()
    ]

    ordered_positions = np.sort(
        np.asarray(projected_positions)
    )

    if len(ordered_positions) > 1:
        differences = np.diff(ordered_positions)
        median_spacing = float(np.median(differences))
        max_spacing_deviation = float(
            np.max(np.abs(differences - median_spacing))
        )
    else:
        median_spacing = np.nan
        max_spacing_deviation = np.nan

    # Read SEG.
    seg = pydicom.dcmread(str(seg_path))

    if str(getattr(seg, "Modality", "")) != "SEG":
        raise RuntimeError("Annotation is not DICOM SEG.")

    frame_groups = getattr(
        seg,
        "PerFrameFunctionalGroupsSequence",
        []
    )

    shared_groups = getattr(
        seg,
        "SharedFunctionalGroupsSequence",
        []
    )

    shared_group = (
        shared_groups[0]
        if len(shared_groups) > 0
        else None
    )

    frame_count = int(
        getattr(seg, "NumberOfFrames", 1)
    )

    seg_rows = int(seg.Rows)
    seg_cols = int(seg.Columns)

    frame_count_matches = (
        len(frame_groups) == frame_count
    )

    frame_reference_count = 0
    missing_references = 0
    multiple_references = 0
    orientation_missing = 0
    position_missing = 0
    orientation_mismatch = 0
    position_mismatch = 0

    max_position_error = 0.0
    max_orientation_angle = 0.0

    for frame_group in frame_groups:
        references = get_seg_references(frame_group)

        if len(references) == 0:
            missing_references += 1
            continue

        if len(references) != 1:
            multiple_references += 1
            continue

        uid = references[0]

        if uid not in ct_lookup:
            missing_references += 1
            continue

        frame_reference_count += 1

        ct_ds = ct_lookup[uid]

        # Frame orientation.
        orientation_item = get_frame_sequence_item(
            frame_group,
            shared_group,
            "PlaneOrientationSequence"
        )

        if orientation_item is None:
            orientation_missing += 1
        else:
            frame_iop = np.asarray(
                orientation_item.ImageOrientationPatient,
                dtype=float
            )

            angle1 = vector_angle_degrees(
                frame_iop[:3],
                np.asarray(ct_ds.ImageOrientationPatient[:3])
            )

            angle2 = vector_angle_degrees(
                frame_iop[3:],
                np.asarray(ct_ds.ImageOrientationPatient[3:])
            )

            frame_angle = max(angle1, angle2)

            if np.isfinite(frame_angle):
                max_orientation_angle = max(
                    max_orientation_angle,
                    frame_angle
                )

                if frame_angle > 0.1:
                    orientation_mismatch += 1

        # Frame position.
        position_item = get_frame_sequence_item(
            frame_group,
            shared_group,
            "PlanePositionSequence"
        )

        if position_item is None:
            position_missing += 1
        else:
            frame_position = np.asarray(
                position_item.ImagePositionPatient,
                dtype=float
            )

            ct_position = np.asarray(
                ct_ds.ImagePositionPatient,
                dtype=float
            )

            position_error = float(
                np.linalg.norm(
                    frame_position - ct_position
                )
            )

            max_position_error = max(
                max_position_error,
                position_error
            )

            if position_error > 0.1:
                position_mismatch += 1

    # Pixel spacing metadata in SEG, when present.
    measures_item = get_frame_sequence_item(
        frame_groups[0] if frame_groups else None,
        shared_group,
        "PixelMeasuresSequence"
    ) if frame_groups else None

    seg_pixel_spacing = None

    if measures_item is not None:
        if hasattr(measures_item, "PixelSpacing"):
            seg_pixel_spacing = np.asarray(
                measures_item.PixelSpacing,
                dtype=float
            )

    if seg_pixel_spacing is not None:
        seg_pixel_spacing_matches = bool(
            np.allclose(
                seg_pixel_spacing,
                pixel_spacing,
                atol=1e-3
            )
        )
    else:
        seg_pixel_spacing_matches = None

    result.update({
        "ct_slice_count": len(ct_datasets),
        "ct_rows": rows,
        "ct_columns": cols,
        "ct_pixel_spacing_row_mm": float(pixel_spacing[0]),
        "ct_pixel_spacing_column_mm": float(pixel_spacing[1]),
        "ct_slice_spacing_median_mm": median_spacing,
        "ct_slice_spacing_max_deviation_mm": max_spacing_deviation,
        "ct_iop": ",".join(map(str, iop.tolist())),
        "ct_slice_normal": ",".join(map(str, normal.tolist())),
        "seg_rows": seg_rows,
        "seg_columns": seg_cols,
        "seg_frame_count": frame_count,
        "seg_frame_metadata_count": len(frame_groups),
        "seg_frame_count_matches_metadata": frame_count_matches,
        "seg_frames_with_one_valid_ct_reference": frame_reference_count,
        "seg_missing_or_unmatched_references": missing_references,
        "seg_multiple_references": multiple_references,
        "seg_orientation_missing_frames": orientation_missing,
        "seg_position_missing_frames": position_missing,
        "seg_orientation_mismatch_frames": orientation_mismatch,
        "seg_position_mismatch_frames": position_mismatch,
        "seg_max_orientation_angle_degrees": max_orientation_angle,
        "seg_max_position_error_mm": max_position_error,
        "seg_pixel_spacing_matches_ct": seg_pixel_spacing_matches,
        "seg_dimensions_match_ct": (
            seg_rows == rows and seg_cols == cols
        ),
        "status": "PASS"
    })

    return result


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    print("=" * 75)
    print("STEP 22D - ACTUAL CT/MASK GEOMETRY AUDIT")
    print("=" * 75)

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = [
        "patient_id",
        "cohort",
        "ct_path",
        "pancreas_mask_path",
        "dicom_directory"
    ]

    missing = [
        column
        for column in required_columns
        if column not in manifest.columns
    ]

    if missing:
        raise ValueError(
            f"Manifest columns missing: {missing}"
        )

    primary = manifest[
        manifest["cohort"].isin(
            ["CPTAC-PDA", "TCIA-Pancreas-CT"]
        )
    ].copy()

    if len(primary) != 122:
        raise RuntimeError(
            f"Expected 122 patients, found {len(primary)}"
        )

    results = []
    errors = []

    for index, row in primary.iterrows():
        patient_id = str(row["patient_id"])
        cohort = str(row["cohort"])

        print(
            f"[{len(results) + len(errors) + 1}/122] "
            f"{patient_id} | {cohort}"
        )

        try:
            if cohort == "CPTAC-PDA":
                result = audit_nifti(row)
            else:
                result = audit_dicom(row)

            results.append(result)

        except Exception as exc:
            errors.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "error": str(exc),
                "traceback": traceback.format_exc()
            })

            print("  ERROR:", exc)

    result_df = pd.DataFrame(results)

    if len(result_df):
        result_df.to_csv(CSV_PATH, index=False)

    report = []

    report.append("STEP 22D - ACTUAL CT/MASK GEOMETRY AUDIT")
    report.append("=" * 70)
    report.append(f"Patients in manifest: {len(primary)}")
    report.append(f"Completed audits: {len(results)}")
    report.append(f"Audit errors: {len(errors)}")

    report.append("\nCOHORT SUMMARY")

    for cohort in ["CPTAC-PDA", "TCIA-Pancreas-CT"]:
        subset = result_df[
            result_df["cohort"] == cohort
        ] if len(result_df) else pd.DataFrame()

        report.append(
            f"{cohort}: {len(subset)} completed"
        )

    if len(result_df):
        report.append("\nNIFTI SUMMARY")

        nifti_df = result_df[
            result_df["source_type"] == "NIFTI"
        ]

        if len(nifti_df):
            report.append(
                "CT/mask same-grid count: "
                + str(
                    int(
                        nifti_df["ct_mask_same_grid"]
                        .fillna(False).sum()
                    )
                )
                + f"/{len(nifti_df)}"
            )

        report.append("\nDICOM SUMMARY")

        dicom_df = result_df[
            result_df["source_type"] == "DICOM"
        ]

        if len(dicom_df):
            for column in [
                "seg_frames_with_one_valid_ct_reference",
                "seg_missing_or_unmatched_references",
                "seg_multiple_references",
                "seg_orientation_mismatch_frames",
                "seg_position_mismatch_frames"
            ]:
                if column in dicom_df.columns:
                    report.append(
                        f"{column}: "
                        f"{int(dicom_df[column].fillna(0).sum())}"
                    )

            report.append(
                "Patients with SEG/CT dimension match: "
                + str(
                    int(
                        dicom_df["seg_dimensions_match_ct"]
                        .fillna(False).sum()
                    )
                )
                + f"/{len(dicom_df)}"
            )

    report.append("\nIMPORTANT LIMITATIONS")
    report.append(
        "1. Matching geometry metadata does not prove anatomical "
        "segmentation correctness."
    )
    report.append(
        "2. SOP reference matching verifies frame-to-CT identity "
        "where references are available."
    )
    report.append(
        "3. This audit does not establish equivalent physical "
        "field of view across cohorts."
    )
    report.append(
        "4. No image resampling or orientation correction is performed."
    )
    report.append(
        "5. No source data, patient bags or checkpoints are modified."
    )

    report.append("\nERROR DETAILS")

    if errors:
        for item in errors:
            report.append(
                f"{item['patient_id']} | {item['error']}"
            )
    else:
        report.append("No audit errors.")

    report.append("\nFINAL STATUS")
    report.append(
        "STEP 22D COMPLETED"
        if len(results) + len(errors) == 122
        else "STEP 22D INCOMPLETE"
    )

    report.append(
        "Interpretation must be based on patient-level CSV results."
    )

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    summary = {
        "step": "22D",
        "manifest_patients": int(len(primary)),
        "completed_audits": int(len(results)),
        "audit_errors": int(len(errors)),
        "nifti_completed": int(
            sum(
                x.get("source_type") == "NIFTI"
                for x in results
            )
        ),
        "dicom_completed": int(
            sum(
                x.get("source_type") == "DICOM"
                for x in results
            )
        ),
        "source_data_modified": False,
        "patient_bags_modified": False,
        "checkpoints_modified": False,
        "physical_equivalence_established": False,
        "anatomical_correctness_established": False
    }

    JSON_PATH.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("STEP 22D FINISHED")
    print("=" * 75)
    print(f"Completed: {len(results)}")
    print(f"Errors: {len(errors)}")
    print("\nOutputs:")
    print(REPORT_PATH)
    print(CSV_PATH)
    print(JSON_PATH)
    print("\nNo source data or model files were modified.")


if __name__ == "__main__":
    main()
