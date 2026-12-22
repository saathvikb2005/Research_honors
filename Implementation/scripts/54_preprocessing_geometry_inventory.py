from pathlib import Path
import traceback
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom

from pydicom import dcmread
from nibabel.orientations import aff2axcodes


# ============================================================
# SCRIPT 54: PREPROCESSING GEOMETRY INVENTORY
# ============================================================

BASE = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    BASE / "results" / "cohort_phase" /
    "script53_corrected" / "preprocessing_manifest.csv"
)

OUT = (
    BASE / "results" / "preprocessing" /
    "geometry_inventory"
)

OUT.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(MANIFEST_PATH)

records = []
errors = []


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_float_list(values):
    if values is None:
        return None

    try:
        return ";".join(
            f"{float(x):.6f}" for x in values
        )
    except Exception:
        return str(values)


def nifti_geometry(path):
    if pd.isna(path) or not str(path).strip():
        return {
            "exists": False,
            "error": "Missing path"
        }

    path = Path(str(path))

    if not path.is_file():
        return {
            "exists": False,
            "error": "File not found"
        }

    try:
        img = nib.load(str(path))
        shape = img.shape
        affine = img.affine

        zooms = img.header.get_zooms()[:3]

        orientation = aff2axcodes(affine)

        return {
            "exists": True,
            "shape": "x".join(map(str, shape)),
            "spacing": safe_float_list(zooms),
            "orientation": "".join(orientation),
            "affine": affine,
            "ndim": len(shape),
            "error": None,
        }

    except Exception as exc:
        return {
            "exists": False,
            "error": str(exc)
        }


def compare_nifti_geometry(a, b):
    if not a.get("exists") or not b.get("exists"):
        return False, False, False

    shape_match = a["shape"] == b["shape"]

    spacing_match = np.allclose(
        np.array(a["spacing"].split(";"), dtype=float),
        np.array(b["spacing"].split(";"), dtype=float),
        atol=1e-4
    )

    affine_match = np.allclose(
        a["affine"],
        b["affine"],
        atol=1e-4
    )

    return shape_match, spacing_match, affine_match


def dicom_series_geometry(directory):
    directory = Path(str(directory))

    if not directory.is_dir():
        raise FileNotFoundError(
            f"DICOM directory not found: {directory}"
        )

    datasets = []

    for path in directory.rglob("*"):
        if not path.is_file():
            continue

        try:
            ds = dcmread(
                str(path),
                stop_before_pixels=True,
                force=True
            )

            if getattr(ds, "Modality", "") != "CT":
                continue

            if not hasattr(ds, "ImagePositionPatient"):
                continue

            datasets.append(ds)

        except Exception:
            continue

    if not datasets:
        raise ValueError("No readable CT DICOM slices found")

    series_uids = {
        str(getattr(ds, "SeriesInstanceUID", ""))
        for ds in datasets
    }

    if len(series_uids) != 1:
        raise ValueError(
            f"Multiple CT series found: {len(series_uids)}"
        )

    first = datasets[0]

    orientation = np.asarray(
        first.ImageOrientationPatient,
        dtype=float
    )

    row_direction = orientation[:3]
    col_direction = orientation[3:]

    normal = np.cross(
        row_direction,
        col_direction
    )

    datasets.sort(
        key=lambda ds: float(
            np.dot(
                np.asarray(
                    ds.ImagePositionPatient,
                    dtype=float
                ),
                normal
            )
        )
    )

    positions = np.array([
        float(
            np.dot(
                np.asarray(
                    ds.ImagePositionPatient,
                    dtype=float
                ),
                normal
            )
        )
        for ds in datasets
    ])

    differences = np.abs(np.diff(positions))

    positive_differences = differences[
        differences > 1e-5
    ]

    slice_spacing = (
        float(np.median(positive_differences))
        if len(positive_differences)
        else np.nan
    )

    return {
        "slice_count": len(datasets),
        "rows": int(first.Rows),
        "columns": int(first.Columns),
        "shape": (
            f"{first.Rows}x{first.Columns}x{len(datasets)}"
        ),
        "pixel_spacing": safe_float_list(
            first.PixelSpacing
        ),
        "slice_spacing": slice_spacing,
        "orientation": safe_float_list(
            first.ImageOrientationPatient
        ),
        "series_uid": str(first.SeriesInstanceUID),
        "unique_instances": len({
            str(getattr(ds, "SOPInstanceUID", ""))
            for ds in datasets
        }),
        "spacing_variation": (
            float(np.std(positive_differences))
            if len(positive_differences) > 1
            else 0.0
        ),
    }


def dicom_seg_geometry(path):
    if pd.isna(path) or not str(path).strip():
        raise ValueError("Missing SEG path")

    path = Path(str(path))

    if not path.is_file():
        raise FileNotFoundError(str(path))

    ds = dcmread(
        str(path),
        stop_before_pixels=True,
        force=True
    )

    return {
        "rows": int(ds.Rows),
        "columns": int(ds.Columns),
        "frames": int(
            getattr(ds, "NumberOfFrames", 1)
        ),
        "segments": len(
            getattr(ds, "SegmentSequence", [])
        ),
        "modality": str(
            getattr(ds, "Modality", "")
        ),
        "series_uid": str(
            getattr(ds, "SeriesInstanceUID", "")
        ),
        "sop_uid": str(
            getattr(ds, "SOPInstanceUID", "")
        ),
    }


# ============================================================
# PROCESS ALL 171 CASES
# ============================================================

print("=" * 75)
print("SCRIPT 54 - PREPROCESSING GEOMETRY INVENTORY")
print("=" * 75)

print("Cases:", len(manifest))

for index, row in manifest.iterrows():

    patient = str(row["patient_id"])
    cohort = str(row["cohort"])

    print(
        f"[{index + 1}/{len(manifest)}] "
        f"{patient} | {cohort}"
    )

    result = {
        "patient_id": patient,
        "case_uid": row["case_uid"],
        "cohort": cohort,
        "label": row["label"],
        "ct_format": row["ct_format"],
        "pancreas_mask_format": row["pancreas_mask_format"],
    }

    try:

        if cohort in ["CPTAC-PDA", "MSD"]:

            ct = nifti_geometry(row["ct_path"])
            pancreas = nifti_geometry(
                row["pancreas_mask_path"]
            )
            tumor = nifti_geometry(
                row["tumor_mask_path"]
            )

            result.update({
                "ct_exists": ct["exists"],
                "ct_shape": ct.get("shape"),
                "ct_spacing": ct.get("spacing"),
                "ct_orientation": ct.get("orientation"),

                "pancreas_exists": pancreas["exists"],
                "pancreas_shape": pancreas.get("shape"),
                "pancreas_spacing": pancreas.get("spacing"),
                "pancreas_orientation": pancreas.get(
                    "orientation"
                ),

                "tumor_exists": tumor["exists"],
                "tumor_shape": tumor.get("shape"),
                "tumor_spacing": tumor.get("spacing"),
                "tumor_orientation": tumor.get(
                    "orientation"
                ),
            })

            p_shape, p_spacing, p_affine = (
                compare_nifti_geometry(ct, pancreas)
            )

            t_shape, t_spacing, t_affine = (
                compare_nifti_geometry(ct, tumor)
            )

            result.update({
                "ct_pancreas_shape_match": p_shape,
                "ct_pancreas_spacing_match": p_spacing,
                "ct_pancreas_affine_match": p_affine,

                "ct_tumor_shape_match": t_shape,
                "ct_tumor_spacing_match": t_spacing,
                "ct_tumor_affine_match": t_affine,

                "geometry_status": (
                    "PASS"
                    if all([
                        ct["exists"],
                        pancreas["exists"],
                        tumor["exists"],
                        p_shape,
                        p_spacing,
                        p_affine,
                        t_shape,
                        t_spacing,
                        t_affine,
                    ])
                    else "REVIEW"
                ),
            })

            if not ct["exists"]:
                errors.append({
                    "patient_id": patient,
                    "input": "CT",
                    "error": ct["error"],
                })

            if not pancreas["exists"]:
                errors.append({
                    "patient_id": patient,
                    "input": "PANCREAS",
                    "error": pancreas["error"],
                })

            if not tumor["exists"]:
                errors.append({
                    "patient_id": patient,
                    "input": "TUMOUR",
                    "error": tumor["error"],
                })

        elif cohort == "TCIA-Pancreas-CT":

            ct = dicom_series_geometry(
                row["dicom_directory"]
            )

            seg = dicom_seg_geometry(
                row["pancreas_mask_path"]
            )

            result.update({
                "ct_exists": True,
                "ct_shape": ct["shape"],
                "ct_slice_count": ct["slice_count"],
                "ct_rows": ct["rows"],
                "ct_columns": ct["columns"],
                "ct_pixel_spacing": ct["pixel_spacing"],
                "ct_slice_spacing": ct["slice_spacing"],
                "ct_orientation": ct["orientation"],
                "ct_series_uid": ct["series_uid"],
                "ct_unique_instances": ct["unique_instances"],
                "ct_spacing_variation": ct["spacing_variation"],

                "pancreas_exists": True,
                "seg_rows": seg["rows"],
                "seg_columns": seg["columns"],
                "seg_frames": seg["frames"],
                "seg_segments": seg["segments"],
                "seg_modality": seg["modality"],
                "seg_series_uid": seg["series_uid"],

                "tumor_exists": pd.NA,
                "geometry_status": "HEADER_INSPECTED",
            })

            if seg["modality"] != "SEG":
                result["geometry_status"] = "REVIEW"

        else:
            raise ValueError(
                f"Unexpected cohort: {cohort}"
            )

    except Exception as exc:

        result["geometry_status"] = "ERROR"
        result["processing_error"] = str(exc)

        errors.append({
            "patient_id": patient,
            "input": "CASE",
            "error": str(exc),
        })

    records.append(result)


# ============================================================
# SAVE RESULTS
# ============================================================

inventory = pd.DataFrame(records)

inventory.to_csv(
    OUT / "script54_geometry_inventory.csv",
    index=False
)

error_df = pd.DataFrame(
    errors,
    columns=["patient_id", "input", "error"]
)

error_df.to_csv(
    OUT / "script54_errors.csv",
    index=False
)

summary = (
    inventory.groupby(
        ["cohort", "geometry_status"],
        dropna=False
    )
    .size()
    .reset_index(name="cases")
)

summary.to_csv(
    OUT / "script54_geometry_summary.csv",
    index=False
)


# ============================================================
# SPACING DISTRIBUTION
# ============================================================

spacing_rows = []

for cohort in ["CPTAC-PDA", "MSD"]:

    part = inventory[
        inventory["cohort"] == cohort
    ].copy()

    for _, r in part.iterrows():

        if pd.isna(r.get("ct_spacing")):
            continue

        try:
            spacing = [
                float(x)
                for x in str(r["ct_spacing"]).split(";")
            ]

            spacing_rows.append({
                "patient_id": r["patient_id"],
                "cohort": cohort,
                "spacing_x": spacing[0],
                "spacing_y": spacing[1],
                "spacing_z": spacing[2],
            })

        except Exception:
            continue

spacing_df = pd.DataFrame(spacing_rows)

spacing_df.to_csv(
    OUT / "script54_nifti_spacing_distribution.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("GEOMETRY INVENTORY SUMMARY")
print("=" * 75)

print(summary.to_string(index=False))

print("\nTotal cases:", len(inventory))
print("Processing errors:", len(error_df))

print("\nOutput directory:")
print(OUT.resolve())

print("\nNOTE:")
print(
    "This script inspects metadata and geometry. "
    "It does not convert, resample, normalize, or modify images."
)

