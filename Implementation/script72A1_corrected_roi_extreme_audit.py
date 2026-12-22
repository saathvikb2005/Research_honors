
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom


# ============================================================
# SCRIPT 72A1
# CORRECTED ANATOMICAL ROI INTENSITY AND EXTREME-VALUE AUDIT
#
# Read-only analysis:
# - NIfTI CT + pancreas masks: CPTAC-PDA and MSD
# - DICOM SEG + referenced CT SOP instances: TCIA
# - Whole-image, pancreas ROI and background distributions
# - Candidate-window clipping comparison
# - Correct full-resolution denominators for values below -1024
#
# No preprocessing, clipping, normalization, resampling,
# mask modification, or patient exclusion.
# ============================================================


BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

TCIA_MAPPING_PATH = (
    BASE_DIR / "results" / "cohort_phase" / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

FRAME_REFERENCE_PATH = (
    BASE_DIR / "results" / "pdac91_audit"
    / "control_cohort_audit"
    / "tcia_seg_frame_reference_report.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "preprocessing"
    / "script72A1_corrected_roi_extreme_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_STEP = 8

WINDOWS = {
    "W1_-1000_400": (-1000.0, 400.0),
    "W2_-200_300": (-200.0, 300.0),
    "W3_-150_250": (-150.0, 250.0),
    "W4_-125_225": (-125.0, 225.0),
    "W5_-100_200": (-100.0, 200.0),
}


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def safe_path(value):
    if pd.isna(value) or not str(value).strip():
        return None
    return Path(str(value).strip().strip('"'))


def is_nifti(path):
    if path is None:
        return False

    value = str(path).lower()
    return value.endswith(".nii") or value.endswith(".nii.gz")


def finite_values(array):
    values = np.asarray(array, dtype=np.float32).ravel()
    return values[np.isfinite(values)]


def distribution(values):
    values = finite_values(values)

    if values.size == 0:
        raise ValueError("No finite values available")

    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def window_metrics(values, prefix):
    values = finite_values(values)
    output = {}

    for name, (low, high) in WINDOWS.items():
        below = values < low
        above = values > high

        output[f"{prefix}_{name}_below_pct"] = (
            float(np.mean(below) * 100)
        )

        output[f"{prefix}_{name}_above_pct"] = (
            float(np.mean(above) * 100)
        )

        output[f"{prefix}_{name}_clipped_pct"] = (
            float(np.mean(below | above) * 100)
        )

        output[f"{prefix}_{name}_within_pct"] = (
            float(np.mean((values >= low) & (values <= high)) * 100)
        )

    return output


def add_region_statistics(record, prefix, values):
    stats = distribution(values)

    for key, value in stats.items():
        record[f"{prefix}_{key}"] = value

    record.update(window_metrics(values, prefix))


def sample_grid(array, step=SAMPLE_STEP):
    return np.asarray(
        array[::step, ::step],
        dtype=np.float32
    ).ravel()


def exact_percentage(numerator, denominator):
    if denominator <= 0:
        return np.nan
    return float(numerator / denominator * 100)


# ------------------------------------------------------------
# NIfTI cohort processing
# ------------------------------------------------------------

def inspect_nifti_case(row):

    ct_path = safe_path(row.get("ct_path"))
    mask_path = safe_path(row.get("pancreas_mask_path"))

    if ct_path is None or not ct_path.exists():
        raise FileNotFoundError(f"CT unavailable: {ct_path}")

    if mask_path is None or not mask_path.exists():
        raise FileNotFoundError(
            f"Pancreas mask unavailable: {mask_path}"
        )

    if not is_nifti(ct_path) or not is_nifti(mask_path):
        raise ValueError("Expected NIfTI CT and pancreas mask")

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    if len(ct_img.shape) != 3 or len(mask_img.shape) != 3:
        raise ValueError("Expected 3D CT and pancreas mask")

    if tuple(ct_img.shape) != tuple(mask_img.shape):
        raise ValueError(
            f"Shape mismatch: CT {ct_img.shape}, mask {mask_img.shape}"
        )

    if not np.allclose(
        ct_img.affine, mask_img.affine,
        atol=1e-4, rtol=0
    ):
        raise ValueError("CT and pancreas mask affine mismatch")

    mask_data = np.asanyarray(mask_img.dataobj)

    if not np.any(mask_data > 0):
        raise ValueError("Pancreas mask is empty")

    pancreas_parts = []
    background_parts = []
    whole_parts = []

    total_voxels = 0
    finite_whole_pixels = 0
    finite_background_pixels = 0
    total_roi_pixels = 0

    extreme_whole = 0
    extreme_roi = 0
    extreme_background = 0

    for z in range(ct_img.shape[2]):

        ct_slice = np.asarray(
            ct_img.dataobj[:, :, z],
            dtype=np.float32
        )

        mask_slice = np.asarray(mask_data[:, :, z]) > 0

        finite = np.isfinite(ct_slice)
        roi_mask = mask_slice & finite
        background_mask = (~mask_slice) & finite

        roi_values = ct_slice[roi_mask]

        if roi_values.size:
            pancreas_parts.append(roi_values)

        # Background sampled on the same slice.
        background_grid = sample_grid(ct_slice)

        grid_mask = mask_slice[
            ::SAMPLE_STEP, ::SAMPLE_STEP
        ]

        grid_finite = np.isfinite(
            ct_slice[::SAMPLE_STEP, ::SAMPLE_STEP]
        )

        background_grid_values = background_grid[
            (~grid_mask.ravel()) & grid_finite.ravel()
        ]

        if background_grid_values.size:
            background_parts.append(background_grid_values)

        # Whole-image sampled values.
        whole_grid = sample_grid(ct_slice)
        whole_parts.append(finite_values(whole_grid))

        # Full-resolution counts.
        total_voxels += int(ct_slice.size)

        finite_whole_pixels += int(
            np.count_nonzero(finite)
        )

        total_roi_pixels += int(
            np.count_nonzero(roi_mask)
        )

        finite_background_pixels += int(
            np.count_nonzero(background_mask)
        )

        extreme_whole += int(
            np.count_nonzero(
                finite & (ct_slice < -1024)
            )
        )

        extreme_roi += int(
            np.count_nonzero(
                roi_mask & (ct_slice < -1024)
            )
        )

        extreme_background += int(
            np.count_nonzero(
                background_mask & (ct_slice < -1024)
            )
        )

    if not pancreas_parts:
        raise ValueError("No pancreas-region voxels collected")

    if not background_parts:
        raise ValueError("No background sample values collected")

    if not whole_parts:
        raise ValueError("No whole-image sample values collected")

    pancreas_values = np.concatenate(pancreas_parts)
    background_values = np.concatenate(background_parts)
    whole_values = np.concatenate(whole_parts)

    record = {
        "input_type": "NIFTI",
        "ct_path": str(ct_path),
        "pancreas_mask_path": str(mask_path),

        "ct_shape": str(tuple(ct_img.shape)),

        "spacing_mm": str(
            tuple(
                float(v)
                for v in ct_img.header.get_zooms()[:3]
            )
        ),

        "orientation": str(
            nib.aff2axcodes(ct_img.affine)
        ),

        "geometry_check": "PASS",

        "total_voxel_count": int(total_voxels),

        "whole_finite_pixel_count": int(
            finite_whole_pixels
        ),

        "pancreas_voxel_count": int(
            total_roi_pixels
        ),

        "background_finite_pixel_count": int(
            finite_background_pixels
        ),

        "whole_sample_count": int(
            whole_values.size
        ),

        "background_sample_count": int(
            background_values.size
        ),

        "pancreas_sample_count": int(
            pancreas_values.size
        ),

        "whole_below_minus_1024_exact_count": int(
            extreme_whole
        ),

        "pancreas_below_minus_1024_exact_count": int(
            extreme_roi
        ),

        "background_below_minus_1024_exact_count": int(
            extreme_background
        ),

        "whole_below_minus_1024_exact_pct": exact_percentage(
            extreme_whole,
            finite_whole_pixels
        ),

        "pancreas_below_minus_1024_exact_pct": exact_percentage(
            extreme_roi,
            total_roi_pixels
        ),

        "background_below_minus_1024_exact_pct": exact_percentage(
            extreme_background,
            finite_background_pixels
        ),

        "sampling_method": (
            "All finite pancreas-mask voxels; background and "
            "whole-image distributions sampled every eighth "
            "in-plane pixel on every axial slice. Extreme-value "
            "percentages use full-resolution finite-pixel counts."
        ),
    }

    add_region_statistics(
        record, "whole_sample", whole_values
    )

    add_region_statistics(
        record, "pancreas", pancreas_values
    )

    add_region_statistics(
        record, "background_sample", background_values
    )

    return record


# ------------------------------------------------------------
# TCIA DICOM SEG and referenced CT processing
# ------------------------------------------------------------

def get_frame_source_uid(frame_group):

    uids = []

    derivation_sequence = getattr(
        frame_group, "DerivationImageSequence", []
    )

    for derivation in derivation_sequence:

        source_sequence = getattr(
            derivation, "SourceImageSequence", []
        )

        for source in source_sequence:

            uid = getattr(
                source, "ReferencedSOPInstanceUID", None
            )

            if uid:
                uids.append(str(uid))

    unique = sorted(set(uids))

    if len(unique) != 1:
        raise ValueError(
            "Expected exactly one unique source CT SOP UID "
            f"per SEG frame; found {len(unique)}"
        )

    return unique[0]


def index_ct_dicom(directory):

    uid_to_path = {}

    for path in directory.rglob("*"):

        if not path.is_file():
            continue

        try:
            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=True
            )

            if str(getattr(ds, "Modality", "")) != "CT":
                continue

            uid = getattr(ds, "SOPInstanceUID", None)

            if uid:
                uid = str(uid)

                if uid in uid_to_path:
                    raise ValueError(
                        f"Duplicate CT SOP Instance UID: {uid}"
                    )

                uid_to_path[uid] = path

        except ValueError:
            raise

        except Exception:
            continue

    return uid_to_path


def inspect_tcia_case(row, mapping_row, frame_report):

    ct_directory = safe_path(
        mapping_row["ct_directory"]
    )

    seg_path = safe_path(
        mapping_row["seg_path"]
    )

    if ct_directory is None or not ct_directory.is_dir():
        raise FileNotFoundError(
            f"TCIA CT directory unavailable: {ct_directory}"
        )

    if seg_path is None or not seg_path.exists():
        raise FileNotFoundError(
            f"TCIA SEG unavailable: {seg_path}"
        )

    seg_name = seg_path.name

    reference_rows = frame_report[
        frame_report["seg_file"].astype(str) == seg_name
    ].copy()

    if reference_rows.empty:
        raise ValueError(
            f"No frame-reference rows found for {seg_name}"
        )

    if not reference_rows["exists_locally"].astype(bool).all():
        raise ValueError(
            "One or more referenced CT SOP instances were not "
            "marked as existing in the prior frame-reference audit"
        )

    if not reference_rows[
        "belongs_to_expected_series"
    ].astype(bool).all():
        raise ValueError(
            "One or more frame references failed expected-series audit"
        )

    reference_rows["frame_number"] = pd.to_numeric(
        reference_rows["frame_number"],
        errors="raise"
    )

    reference_rows = reference_rows.sort_values(
        "frame_number"
    )

    seg_ds = pydicom.dcmread(str(seg_path))
    seg_array = seg_ds.pixel_array

    if str(getattr(seg_ds, "Modality", "")) != "SEG":
        raise ValueError("File is not DICOM SEG")

    if str(getattr(seg_ds, "SegmentationType", "")) != "BINARY":
        raise ValueError("Expected BINARY segmentation")

    if len(seg_array.shape) != 3:
        raise ValueError(
            f"Unexpected SEG pixel array shape: {seg_array.shape}"
        )

    if not hasattr(seg_ds, "SegmentSequence"):
        raise ValueError("SEG has no SegmentSequence")

    pancreas_segments = [
        segment
        for segment in seg_ds.SegmentSequence
        if str(
            getattr(segment, "SegmentLabel", "")
        ).strip().lower() == "pancreas"
    ]

    if len(pancreas_segments) != 1:
        raise ValueError(
            "Could not uniquely identify the Pancreas segment"
        )

    pancreas_segment_number = int(
        pancreas_segments[0].SegmentNumber
    )

    frame_groups = getattr(
        seg_ds,
        "PerFrameFunctionalGroupsSequence",
        []
    )

    if len(frame_groups) != len(seg_array):
        raise ValueError(
            "SEG frame count and PerFrameFunctionalGroupsSequence "
            "length differ"
        )

    if len(reference_rows) != len(seg_array):
        raise ValueError(
            "Prior frame-reference count does not match SEG frame count"
        )

    uid_to_path = index_ct_dicom(ct_directory)

    if not uid_to_path:
        raise ValueError("No CT DICOM instances indexed")

    pancreas_parts = []
    background_parts = []
    whole_parts = []

    matched_frames = 0

    total_roi_pixels = 0
    finite_whole_pixels = 0
    finite_background_pixels = 0

    extreme_roi = 0
    extreme_background = 0
    extreme_whole = 0

    whole_sample_count = 0
    background_sample_count = 0

    observed_rescale_pairs = set()

    for frame_index, frame_group in enumerate(frame_groups):

        frame_number = frame_index + 1

        reference_row = reference_rows[
            reference_rows["frame_number"] == frame_number
        ]

        if len(reference_row) != 1:
            raise ValueError(
                f"Frame {frame_number}: expected one prior reference row"
            )

        uid_from_csv = str(
            reference_row.iloc[0]["referenced_sop_uid"]
        )

        uid_from_seg = get_frame_source_uid(frame_group)

        if uid_from_csv != uid_from_seg:
            raise ValueError(
                f"Frame {frame_number}: SEG source UID differs "
                "from the prior frame-reference report"
            )

        if uid_from_seg not in uid_to_path:
            raise FileNotFoundError(
                "Referenced CT SOP UID not found locally: "
                f"{uid_from_seg}"
            )

        segment_identification = getattr(
            frame_group,
            "SegmentIdentificationSequence",
            []
        )

        segment_numbers = {
            int(item.ReferencedSegmentNumber)
            for item in segment_identification
            if hasattr(item, "ReferencedSegmentNumber")
        }

        if segment_numbers != {pancreas_segment_number}:
            raise ValueError(
                f"Frame {frame_number}: unexpected segment "
                f"identification {segment_numbers}"
            )

        mask = np.asarray(
            seg_array[frame_index]
        ) > 0

        ct_path = uid_to_path[uid_from_seg]

        ct_ds = pydicom.dcmread(
            str(ct_path),
            force=True
        )

        if str(getattr(ct_ds, "Modality", "")) != "CT":
            raise ValueError("Referenced image is not CT")

        if str(ct_ds.SOPInstanceUID) != uid_from_seg:
            raise ValueError(
                "Loaded CT SOP UID does not match reference"
            )

        ct_pixels = ct_ds.pixel_array.astype(np.float32)

        if ct_pixels.shape != mask.shape:
            raise ValueError(
                f"Frame {frame_number}: CT/SEG pixel dimensions differ"
            )

        slope = float(
            getattr(ct_ds, "RescaleSlope", 1.0)
        )

        intercept = float(
            getattr(ct_ds, "RescaleIntercept", 0.0)
        )

        observed_rescale_pairs.add(
            (slope, intercept)
        )

        ct_values = ct_pixels * slope + intercept

        finite = np.isfinite(ct_values)

        roi_mask = mask & finite
        background_mask = (~mask) & finite

        roi_values = ct_values[roi_mask]

        if roi_values.size:
            pancreas_parts.append(roi_values)

        # Sample background and whole image.
        grid = sample_grid(ct_values)

        grid_mask = mask[
            ::SAMPLE_STEP, ::SAMPLE_STEP
        ]

        grid_finite = np.isfinite(
            ct_values[::SAMPLE_STEP, ::SAMPLE_STEP]
        )

        background_grid = grid[
            (~grid_mask.ravel()) & grid_finite.ravel()
        ]

        if background_grid.size:
            background_parts.append(background_grid)

        whole_grid = finite_values(grid)

        if whole_grid.size:
            whole_parts.append(whole_grid)

        # Full-resolution denominators.
        total_roi_pixels += int(
            np.count_nonzero(roi_mask)
        )

        finite_whole_pixels += int(
            np.count_nonzero(finite)
        )

        finite_background_pixels += int(
            np.count_nonzero(background_mask)
        )

        # Full-resolution extreme-value counts.
        extreme_roi += int(
            np.count_nonzero(
                roi_mask & (ct_values < -1024)
            )
        )

        extreme_background += int(
            np.count_nonzero(
                background_mask & (ct_values < -1024)
            )
        )

        extreme_whole += int(
            np.count_nonzero(
                finite & (ct_values < -1024)
            )
        )

        background_sample_count += int(
            background_grid.size
        )

        whole_sample_count += int(
            whole_grid.size
        )

        matched_frames += 1

    if not pancreas_parts:
        raise ValueError("No pancreas ROI pixels collected")

    if not background_parts:
        raise ValueError("No background sample values collected")

    if not whole_parts:
        raise ValueError("No whole-image sample values collected")

    pancreas_values = np.concatenate(pancreas_parts)
    background_values = np.concatenate(background_parts)
    whole_values = np.concatenate(whole_parts)

    record = {
        "input_type": "DICOM_SEG_REFERENCED_CT",

        "ct_path": str(ct_directory),
        "pancreas_mask_path": str(seg_path),

        "geometry_check": "PRIOR_FRAME_REFERENCE_UID_MATCH",

        "segmentation_type": "BINARY",
        "segment_number": pancreas_segment_number,
        "segment_label": "Pancreas",

        "seg_frame_count": int(len(seg_array)),
        "matched_frame_count": int(matched_frames),

        "ct_sop_index_count": int(len(uid_to_path)),

        "dicom_rescale_pairs": str(
            sorted(observed_rescale_pairs)
        ),

        "pancreas_voxel_count": int(
            total_roi_pixels
        ),

        "whole_finite_pixel_count": int(
            finite_whole_pixels
        ),

        "background_finite_pixel_count": int(
            finite_background_pixels
        ),

        "whole_sample_count": int(
            whole_sample_count
        ),

        "background_sample_count": int(
            background_sample_count
        ),

        "pancreas_sample_count": int(
            pancreas_values.size
        ),

        "whole_below_minus_1024_exact_count": int(
            extreme_whole
        ),

        "pancreas_below_minus_1024_exact_count": int(
            extreme_roi
        ),

        "background_below_minus_1024_exact_count": int(
            extreme_background
        ),

        # Correct full-resolution denominators.
        "whole_below_minus_1024_exact_pct": exact_percentage(
            extreme_whole,
            finite_whole_pixels
        ),

        "pancreas_below_minus_1024_exact_pct": exact_percentage(
            extreme_roi,
            total_roi_pixels
        ),

        "background_below_minus_1024_exact_pct": exact_percentage(
            extreme_background,
            finite_background_pixels
        ),

        "sampling_method": (
            "All finite pixels inside pancreas SEG masks; "
            "whole-image and background distributions sampled "
            "every eighth in-plane pixel on every referenced CT "
            "slice. Extreme-value percentages use full-resolution "
            "finite-pixel counts."
        ),
    }

    add_region_statistics(
        record, "whole_sample", whole_values
    )

    add_region_statistics(
        record, "pancreas", pancreas_values
    )

    add_region_statistics(
        record, "background_sample", background_values
    )

    return record


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("=" * 72)
    print("SCRIPT 72A1 - CORRECTED ROI EXTREME-VALUE AUDIT")
    print("=" * 72)

    for path in [
        MANIFEST_PATH,
        TCIA_MAPPING_PATH,
        FRAME_REFERENCE_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = pd.read_csv(MANIFEST_PATH)
    mapping = pd.read_csv(TCIA_MAPPING_PATH)
    frame_report = pd.read_csv(FRAME_REFERENCE_PATH)

    required_manifest = [
        "case_uid",
        "patient_id",
        "cohort",
        "label",
        "ct_path",
        "pancreas_mask_path",
    ]

    missing = [
        column
        for column in required_manifest
        if column not in manifest.columns
    ]

    if missing:
        raise ValueError(
            f"Manifest columns missing: {missing}"
        )

    required_mapping = [
        "patient_id",
        "seg_path",
        "ct_directory",
        "status",
    ]

    missing = [
        column
        for column in required_mapping
        if column not in mapping.columns
    ]

    if missing:
        raise ValueError(
            f"TCIA mapping columns missing: {missing}"
        )

    required_frame = [
        "seg_file",
        "frame_number",
        "referenced_sop_uid",
        "exists_locally",
        "belongs_to_expected_series",
    ]

    missing = [
        column
        for column in required_frame
        if column not in frame_report.columns
    ]

    if missing:
        raise ValueError(
            f"Frame-reference columns missing: {missing}"
        )

    if manifest["patient_id"].astype(str).duplicated().any():
        raise ValueError(
            "Duplicate patient IDs found in integrated manifest"
        )

    if mapping["patient_id"].astype(str).duplicated().any():
        raise ValueError(
            "Duplicate patient IDs found in TCIA mapping"
        )

    tcia_mapping = mapping.copy()
    tcia_mapping["patient_id"] = (
        tcia_mapping["patient_id"].astype(str)
    )
    tcia_mapping = tcia_mapping.set_index(
        "patient_id",
        drop=False
    )

    results = []

    print("Manifest cases:", len(manifest))
    print("TCIA mapping records:", len(mapping))
    print("Frame-reference records:", len(frame_report))
    print()

    for index, row in manifest.iterrows():

        patient_id = str(row["patient_id"])
        cohort = str(row["cohort"])
        case_uid = str(row["case_uid"])

        print(
            f"[{index + 1}/{len(manifest)}] "
            f"{case_uid} | {cohort}"
        )

        try:

            if cohort in ("CPTAC-PDA", "MSD"):

                audit = inspect_nifti_case(row)

            elif cohort == "TCIA-Pancreas-CT":

                if patient_id not in tcia_mapping.index:
                    raise KeyError(
                        f"TCIA mapping not found for {patient_id}"
                    )

                mapping_row = tcia_mapping.loc[patient_id]

                if isinstance(mapping_row, pd.DataFrame):
                    raise ValueError(
                        f"Duplicate TCIA mapping rows for {patient_id}"
                    )

                if str(
                    mapping_row["status"]
                ).upper() != "PASS":

                    raise ValueError(
                        "Prior TCIA mapping status is not PASS: "
                        f"{mapping_row['status']}"
                    )

                audit = inspect_tcia_case(
                    row,
                    mapping_row,
                    frame_report
                )

            else:
                raise ValueError(
                    f"Unknown cohort: {cohort}"
                )

            record = {
                "case_uid": case_uid,
                "patient_id": patient_id,
                "cohort": cohort,
                "label": row["label"],
                "audit_status": "PASS",
                **audit,
                "error": "",
            }

        except Exception as exc:

            record = {
                "case_uid": case_uid,
                "patient_id": patient_id,
                "cohort": cohort,
                "label": row.get("label", ""),
                "audit_status": "ERROR",
                "input_type": "ERROR",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }

            print("  ERROR:", exc)

        results.append(record)

    result_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # Case-level output
    # --------------------------------------------------------

    case_path = (
        OUTPUT_DIR
        / "script72A1_case_roi_intensity.csv"
    )

    result_df.to_csv(case_path, index=False)

    # --------------------------------------------------------
    # Cohort-level summary
    # --------------------------------------------------------

    summary_columns = [
        "whole_sample_p01",
        "whole_sample_p05",
        "whole_sample_p50",
        "whole_sample_p95",
        "whole_sample_p99",

        "pancreas_min",
        "pancreas_p01",
        "pancreas_p05",
        "pancreas_p50",
        "pancreas_p95",
        "pancreas_p99",
        "pancreas_max",

        "background_sample_p01",
        "background_sample_p50",
        "background_sample_p95",

        "whole_finite_pixel_count",
        "background_finite_pixel_count",

        "whole_below_minus_1024_exact_count",
        "whole_below_minus_1024_exact_pct",

        "pancreas_below_minus_1024_exact_count",
        "pancreas_below_minus_1024_exact_pct",

        "background_below_minus_1024_exact_count",
        "background_below_minus_1024_exact_pct",
    ]

    for region in [
        "whole_sample",
        "pancreas",
        "background_sample",
    ]:

        summary_columns.extend([
            f"{region}_{window}_clipped_pct"
            for window in WINDOWS
        ])

    summary_rows = []

    for cohort, group in result_df.groupby("cohort"):

        passed = group[
            group["audit_status"] == "PASS"
        ]

        item = {
            "cohort": cohort,
            "records": int(len(group)),
            "pass": int(
                (group["audit_status"] == "PASS").sum()
            ),
            "errors": int(
                (group["audit_status"] == "ERROR").sum()
            ),
        }

        for column in summary_columns:

            if column in passed.columns:

                item[f"median_{column}"] = pd.to_numeric(
                    passed[column],
                    errors="coerce"
                ).median()

        summary_rows.append(item)

    summary_df = pd.DataFrame(summary_rows)

    summary_path = (
        OUTPUT_DIR
        / "script72A1_cohort_roi_summary.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    # --------------------------------------------------------
    # Validation checks
    # --------------------------------------------------------

    passed_df = result_df[
        result_df["audit_status"] == "PASS"
    ].copy()

    validation_checks = []

    def add_check(name, condition, detail):
        validation_checks.append({
            "check": name,
            "status": "PASS" if condition else "FAIL",
            "detail": detail,
        })

    add_check(
        "Manifest record count preserved",
        len(result_df) == len(manifest),
        f"Manifest={len(manifest)}, results={len(result_df)}"
    )

    add_check(
        "Unique patient records",
        result_df["patient_id"].nunique() == len(result_df),
        f"Unique IDs={result_df['patient_id'].nunique()}"
    )

    add_check(
        "All cases processed successfully",
        len(passed_df) == len(manifest),
        f"PASS={len(passed_df)}, expected={len(manifest)}"
    )

    add_check(
        "No negative extreme-value counts",
        (
            passed_df[
                "whole_below_minus_1024_exact_count"
            ].ge(0).all()
        ),
        "Whole-image extreme counts are non-negative"
    )

    add_check(
        "Whole percentages within valid range",
        passed_df[
            "whole_below_minus_1024_exact_pct"
        ].dropna().between(0, 100).all(),
        "Whole-image percentages are between 0 and 100"
    )

    add_check(
        "Background percentages within valid range",
        passed_df[
            "background_below_minus_1024_exact_pct"
        ].dropna().between(0, 100).all(),
        "Background percentages are between 0 and 100"
    )

    add_check(
        "Pancreas percentages within valid range",
        passed_df[
            "pancreas_below_minus_1024_exact_pct"
        ].dropna().between(0, 100).all(),
        "Pancreas percentages are between 0 and 100"
    )

    add_check(
        "NIfTI whole denominator consistency",
        (
            passed_df[
                passed_df["input_type"] == "NIFTI"
            ]["whole_finite_pixel_count"].gt(0).all()
        ),
        "NIfTI full-resolution finite-pixel denominators exist"
    )

    add_check(
        "TCIA whole denominator consistency",
        (
            passed_df[
                passed_df["input_type"]
                == "DICOM_SEG_REFERENCED_CT"
            ]["whole_finite_pixel_count"].gt(0).all()
        ),
        "TCIA full-resolution finite-pixel denominators exist"
    )

    validation_df = pd.DataFrame(validation_checks)

    validation_path = (
        OUTPUT_DIR
        / "script72A1_validation_checks.csv"
    )

    validation_df.to_csv(
        validation_path,
        index=False
    )

    # --------------------------------------------------------
    # JSON summary
    # --------------------------------------------------------

    status_counts = (
        result_df["audit_status"]
        .value_counts()
        .to_dict()
    )

    summary_json = {
        "script": "72A1",
        "title": (
            "Corrected Anatomical ROI Intensity "
            "and Extreme-Value Audit"
        ),

        "manifest_records": int(len(manifest)),
        "audited_records": int(len(result_df)),

        "status_counts": {
            str(key): int(value)
            for key, value in status_counts.items()
        },

        "validation_checks": {
            "total": int(len(validation_df)),
            "passed": int(
                (validation_df["status"] == "PASS").sum()
            ),
            "failed": int(
                (validation_df["status"] == "FAIL").sum()
            ),
        },

        "candidate_windows": {
            name: {
                "lower": low,
                "upper": high
            }
            for name, (low, high) in WINDOWS.items()
        },

        "nifti_method": (
            "All finite pancreas-mask voxels; background "
            "and whole-image distributions sampled on all "
            "axial slices using every eighth in-plane pixel. "
            "Extreme-value percentages use full-resolution "
            "finite-pixel denominators."
        ),

        "tcia_method": (
            "Binary pancreas SEG frames matched to CT images "
            "using frame-level source SOP Instance UID. "
            "Every frame UID cross-checked against the "
            "previous frame-reference CSV."
        ),

        "dicom_intensity_method": (
            "CT pixel values transformed using RescaleSlope "
            "and RescaleIntercept."
        ),

        "extreme_value_threshold": -1024,

        "extreme_value_denominator_method": (
            "Full-resolution finite pixels for whole image; "
            "full-resolution finite non-pancreas pixels for "
            "background; all finite pancreas-mask pixels "
            "for pancreas ROI."
        ),

        "nifti_hu_assumption": False,
        "images_modified": False,
        "masks_modified": False,
        "patients_excluded": 0,
        "preprocessing_applied": False,
        "final_window_selected": False,

        "limitations": [
            "NIfTI numerical values are not automatically assumed to be HU.",
            "Whole-image and background distributions are sampled.",
            "Pancreas ROI uses all available finite positive mask pixels.",
            "TCIA ROI analysis is restricted to CT slices referenced by SEG.",
            "Extreme-value percentages use full-resolution denominators.",
            "This is an intensity-distribution audit, not clinical validation.",
        ],
    }

    json_path = (
        OUTPUT_DIR
        / "script72A1_summary.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            summary_json,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Text report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR
        / "script72A1_audit_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SCRIPT 72A1 - CORRECTED ROI EXTREME-VALUE AUDIT\n"
        )

        file.write("=" * 72 + "\n\n")

        file.write(
            f"Manifest records: {len(manifest)}\n"
        )

        file.write(
            f"Audited records: {len(result_df)}\n"
        )

        file.write(
            f"Status counts: {status_counts}\n\n"
        )

        file.write("VALIDATION CHECKS\n")
        file.write("-" * 72 + "\n")
        file.write(validation_df.to_string(index=False))

        file.write("\n\nCOHORT SUMMARY\n")
        file.write("-" * 72 + "\n")
        file.write(summary_df.to_string(index=False))

        file.write("\n\nMETHODOLOGY\n")

        file.write(
            "1. NIfTI CT and pancreas masks were checked "
            "for matching shape and affine.\n"
        )

        file.write(
            "2. All finite positive pancreas-mask voxels "
            "were used for pancreas ROI statistics.\n"
        )

        file.write(
            "3. Whole-image and background distributions "
            "were sampled on the same axial slices.\n"
        )

        file.write(
            "4. TCIA SEG frames were associated with CT "
            "images using frame-level source SOP UIDs.\n"
        )

        file.write(
            "5. Each TCIA frame reference was cross-checked "
            "against the previous frame-reference CSV.\n"
        )

        file.write(
            "6. DICOM CT RescaleSlope and RescaleIntercept "
            "were applied.\n"
        )

        file.write(
            "7. Extreme-value counts were calculated at "
            "full resolution.\n"
        )

        file.write(
            "8. Whole-image extreme percentages use all "
            "finite whole-image pixels as denominator.\n"
        )

        file.write(
            "9. Background extreme percentages use all "
            "finite non-pancreas pixels as denominator.\n"
        )

        file.write(
            "10. Pancreas extreme percentages use all "
            "finite pancreas ROI pixels as denominator.\n"
        )

        file.write(
            "11. NIfTI values are not automatically "
            "assumed to be HU.\n"
        )

        file.write(
            "12. No images, masks, or patient records were "
            "modified, and no final window was selected.\n"
        )

    # --------------------------------------------------------
    # Final console output
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("SCRIPT 72A1 COMPLETED")
    print("=" * 72)

    print("\nStatus counts:")
    print(status_counts)

    print("\nValidation checks:")
    print(validation_df.to_string(index=False))

    print("\nCohort summary:")
    print(summary_df.to_string(index=False))

    print("\nCase results:", case_path)
    print("Cohort summary:", summary_path)
    print("Validation checks:", validation_path)
    print("JSON summary:", json_path)
    print("Audit report:", report_path)


if __name__ == "__main__":
    main()
