from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import pydicom
import nibabel as nib
from pydicom.errors import InvalidDicomError


BASE = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    BASE / "results" / "cohort_phase" /
    "script53_corrected" / "preprocessing_manifest.csv"
)

SCRIPT54 = (
    BASE / "results" / "preprocessing" /
    "geometry_inventory" / "script54_geometry_inventory.csv"
)

OUT = BASE / "results" / "preprocessing" / "script55_standardization_audit"
OUT.mkdir(parents=True, exist_ok=True)


def safe_float(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError):
        return np.nan


def vector_angle_degrees(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 or nb == 0:
        return np.nan

    cosine = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def inspect_dicom_case(row):
    directory = Path(str(row["dicom_directory"]))
    patient_id = str(row["patient_id"])

    result = {
        "patient_id": patient_id,
        "cohort": row["cohort"],
        "dicom_directory": str(directory),
        "dicom_files_found": 0,
        "ct_slices_read": 0,
        "read_errors": 0,
        "unique_series": 0,
        "rows_unique": "",
        "columns_unique": "",
        "pixel_spacing_unique": "",
        "orientation_unique": "",
        "orientation_max_angle_deviation_deg": np.nan,
        "slice_spacing_median_mm": np.nan,
        "slice_spacing_min_mm": np.nan,
        "slice_spacing_max_mm": np.nan,
        "slice_spacing_cv": np.nan,
        "duplicate_slice_positions": 0,
        "irregular_slice_gaps": 0,
        "rescale_slope_unique": "",
        "rescale_intercept_unique": "",
        "rescale_slope_min": np.nan,
        "rescale_slope_max": np.nan,
        "rescale_intercept_min": np.nan,
        "rescale_intercept_max": np.nan,
        "manufacturer": "",
        "model": "",
        "kernel": "",
        "convolution_kernel": "",
        "series_uid": "",
        "status": "NOT_INSPECTED",
        "errors": ""
    }

    if not directory.exists():
        result["status"] = "MISSING_DIRECTORY"
        result["errors"] = "DICOM directory does not exist"
        return result

    files = [
        p for p in directory.rglob("*")
        if p.is_file() and not p.name.startswith("._")
    ]

    result["dicom_files_found"] = len(files)

    records = []
    errors = []

    for file_path in files:
        try:
            ds = pydicom.dcmread(
                str(file_path),
                stop_before_pixels=True,
                force=False
            )

            if str(getattr(ds, "Modality", "")).upper() != "CT":
                continue

            orientation = getattr(ds, "ImageOrientationPatient", None)
            position = getattr(ds, "ImagePositionPatient", None)
            pixel_spacing = getattr(ds, "PixelSpacing", None)

            if orientation is None or position is None:
                errors.append(f"{file_path.name}: missing orientation/position")
                continue

            orientation = np.asarray(orientation, dtype=float)
            position = np.asarray(position, dtype=float)

            if orientation.size != 6 or position.size != 3:
                errors.append(f"{file_path.name}: invalid geometry fields")
                continue

            row_direction = orientation[:3]
            column_direction = orientation[3:]
            normal = np.cross(row_direction, column_direction)

            normal_norm = np.linalg.norm(normal)
            if normal_norm == 0:
                errors.append(f"{file_path.name}: invalid slice normal")
                continue

            normal = normal / normal_norm

            pixel_spacing_values = (
                np.asarray(pixel_spacing, dtype=float)
                if pixel_spacing is not None else np.array([np.nan, np.nan])
            )

            records.append({
                "path": str(file_path),
                "series_uid": str(getattr(ds, "SeriesInstanceUID", "")),
                "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
                "rows": safe_float(getattr(ds, "Rows", np.nan)),
                "columns": safe_float(getattr(ds, "Columns", np.nan)),
                "position": position,
                "orientation": orientation,
                "normal": normal,
                "projected_position": float(np.dot(position, normal)),
                "pixel_spacing_1": pixel_spacing_values[0],
                "pixel_spacing_2": pixel_spacing_values[1],
                "slope": safe_float(getattr(ds, "RescaleSlope", 1.0)),
                "intercept": safe_float(getattr(ds, "RescaleIntercept", 0.0)),
                "manufacturer": str(getattr(ds, "Manufacturer", "")),
                "model": str(getattr(ds, "ManufacturerModelName", "")),
                "kernel": str(getattr(ds, "ConvolutionKernel", "")),
                "series_description": str(getattr(ds, "SeriesDescription", ""))
            })

        except (InvalidDicomError, OSError, ValueError, TypeError) as exc:
            errors.append(f"{file_path.name}: {type(exc).__name__}: {exc}")
        except Exception as exc:
            errors.append(f"{file_path.name}: {type(exc).__name__}: {exc}")

    result["ct_slices_read"] = len(records)
    result["read_errors"] = len(errors)
    result["errors"] = " | ".join(errors[:10])

    if not records:
        result["status"] = "NO_CT_SLICES_READ"
        return result

    df = pd.DataFrame(records)

    series_values = sorted(set(df["series_uid"].dropna()))
    result["unique_series"] = len(series_values)
    result["series_uid"] = ";".join(series_values[:5])

    result["rows_unique"] = ";".join(
        map(str, sorted(df["rows"].dropna().unique()))
    )
    result["columns_unique"] = ";".join(
        map(str, sorted(df["columns"].dropna().unique()))
    )

    pixel_pairs = sorted(set(
        (round(a, 6), round(b, 6))
        for a, b in zip(df["pixel_spacing_1"], df["pixel_spacing_2"])
        if np.isfinite(a) and np.isfinite(b)
    ))
    result["pixel_spacing_unique"] = ";".join(
        f"{a}x{b}" for a, b in pixel_pairs
    )

    orientation_strings = sorted(set(
        ",".join(f"{v:.5f}" for v in x)
        for x in df["orientation"]
    ))
    result["orientation_unique"] = " | ".join(orientation_strings[:10])

    reference_orientation = records[0]["orientation"]
    angles = [
        max(
            vector_angle_degrees(reference_orientation[:3], r["orientation"][:3]),
            vector_angle_degrees(reference_orientation[3:], r["orientation"][3:])
        )
        for r in records
    ]
    angles = [x for x in angles if np.isfinite(x)]

    if angles:
        result["orientation_max_angle_deviation_deg"] = max(angles)

    if len(series_values) == 1:
        # Sort positions along the first slice's normal.
        normal = records[0]["normal"]
        positions = np.array([
            np.dot(r["position"], normal) for r in records
        ])
        positions = np.sort(positions)

        gaps = np.diff(positions)

        if len(gaps):
            rounded_positions = np.round(positions, 4)
            result["duplicate_slice_positions"] = int(
                len(rounded_positions) - len(np.unique(rounded_positions))
            )

            positive_gaps = gaps[gaps > 1e-4]

            if len(positive_gaps):
                median_gap = float(np.median(positive_gaps))
                result["slice_spacing_median_mm"] = median_gap
                result["slice_spacing_min_mm"] = float(np.min(positive_gaps))
                result["slice_spacing_max_mm"] = float(np.max(positive_gaps))

                if median_gap > 0:
                    result["slice_spacing_cv"] = float(
                        np.std(positive_gaps) / np.mean(positive_gaps)
                    )

                    tolerance = max(0.1, median_gap * 0.10)
                    result["irregular_slice_gaps"] = int(
                        np.sum(np.abs(positive_gaps - median_gap) > tolerance)
                    )

    for source_col, output_col in [
        ("slope", "rescale_slope_unique"),
        ("intercept", "rescale_intercept_unique")
    ]:
        values = sorted(set(
            round(float(x), 6)
            for x in df[source_col].dropna()
        ))
        result[output_col] = ";".join(map(str, values[:30]))

    if df["slope"].notna().any():
        result["rescale_slope_min"] = df["slope"].min()
        result["rescale_slope_max"] = df["slope"].max()

    if df["intercept"].notna().any():
        result["rescale_intercept_min"] = df["intercept"].min()
        result["rescale_intercept_max"] = df["intercept"].max()

    for col, output_col in [
        ("manufacturer", "manufacturer"),
        ("model", "model"),
        ("kernel", "kernel")
    ]:
        values = sorted(set(
            str(x) for x in df[col].dropna() if str(x).strip()
        ))
        result[output_col] = " | ".join(values[:10])

    result["convolution_kernel"] = result["kernel"]

    if len(series_values) != 1:
        result["status"] = "REVIEW_MULTIPLE_SERIES"
    elif result["read_errors"] > 0:
        result["status"] = "REVIEW_READ_ERRORS"
    else:
        result["status"] = "INSPECTED"

    return result


def inspect_nifti_spacing(inventory_path):
    inventory = pd.read_csv(inventory_path)

    rows = []

    for _, r in inventory.iterrows():
        if r["cohort"] not in ["CPTAC-PDA", "MSD"]:
            continue

        spacing_values = str(r.get("ct_spacing", "")).split(";")
        try:
            spacing = [float(x) for x in spacing_values]
        except (TypeError, ValueError):
            spacing = []

        rows.append({
            "patient_id": r["patient_id"],
            "cohort": r["cohort"],
            "orientation": r.get("ct_orientation", ""),
            "spacing_x": spacing[0] if len(spacing) > 0 else np.nan,
            "spacing_y": spacing[1] if len(spacing) > 1 else np.nan,
            "spacing_z": spacing[2] if len(spacing) > 2 else np.nan,
            "geometry_status": r.get("geometry_status", "")
        })

    return pd.DataFrame(rows)


def main():
    print("=" * 75)
    print("SCRIPT 55 - STANDARDIZATION PLANNING AUDIT")
    print("=" * 75)

    if not MANIFEST.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    if not SCRIPT54.exists():
        raise FileNotFoundError(f"Script 54 inventory not found: {SCRIPT54}")

    manifest = pd.read_csv(MANIFEST)
    inventory = pd.read_csv(SCRIPT54)

    tcia = manifest[
        manifest["cohort"].astype(str).str.contains("TCIA", case=False)
    ].copy()

    print(f"TCIA cases to inspect: {len(tcia)}")

    dicom_results = []

    for i, (_, row) in enumerate(tcia.iterrows(), start=1):
        patient_id = row["patient_id"]
        print(f"[{i}/{len(tcia)}] Inspecting {patient_id}")
        dicom_results.append(inspect_dicom_case(row))

    dicom_df = pd.DataFrame(dicom_results)
    nifti_df = inspect_nifti_spacing(SCRIPT54)

    dicom_df.to_csv(OUT / "script55_tcia_dicom_acquisition_audit.csv", index=False)
    nifti_df.to_csv(OUT / "script55_nifti_standardization_inventory.csv", index=False)

    # NIfTI cohort-level spacing/orientation summaries.
    nifti_summary = (
        nifti_df.groupby(["cohort", "orientation"])
        .agg(
            cases=("patient_id", "count"),
            spacing_x_min=("spacing_x", "min"),
            spacing_x_median=("spacing_x", "median"),
            spacing_x_max=("spacing_x", "max"),
            spacing_y_min=("spacing_y", "min"),
            spacing_y_median=("spacing_y", "median"),
            spacing_y_max=("spacing_y", "max"),
            spacing_z_min=("spacing_z", "min"),
            spacing_z_median=("spacing_z", "median"),
            spacing_z_max=("spacing_z", "max")
        )
        .reset_index()
    )

    nifti_summary.to_csv(
        OUT / "script55_nifti_spacing_orientation_summary.csv",
        index=False
    )

    # DICOM cohort-level summary.
    dicom_summary = (
        dicom_df.groupby("status")
        .size()
        .reset_index(name="cases")
    )
    dicom_summary.to_csv(
        OUT / "script55_tcia_status_summary.csv",
        index=False
    )

    # Cases requiring attention based on metadata screening.
    review_conditions = (
        (dicom_df["status"] != "INSPECTED")
        | (dicom_df["unique_series"] != 1)
        | (dicom_df["read_errors"] > 0)
        | (dicom_df["duplicate_slice_positions"] > 0)
        | (dicom_df["irregular_slice_gaps"] > 0)
        | (dicom_df["orientation_max_angle_deviation_deg"] > 0.1)
    )

    review_df = dicom_df[review_conditions].copy()
    review_df.to_csv(
        OUT / "script55_tcia_review_flags.csv",
        index=False
    )

    summary = {
        "tcia_cases": int(len(dicom_df)),
        "cases_inspected": int((dicom_df["status"] == "INSPECTED").sum()),
        "cases_with_review_status": int((dicom_df["status"] != "INSPECTED").sum()),
        "total_ct_slices_read": int(dicom_df["ct_slices_read"].sum()),
        "total_read_errors": int(dicom_df["read_errors"].sum()),
        "cases_multiple_series": int((dicom_df["unique_series"] != 1).sum()),
        "cases_duplicate_slice_positions": int(
            (dicom_df["duplicate_slice_positions"] > 0).sum()
        ),
        "cases_irregular_slice_gaps": int(
            (dicom_df["irregular_slice_gaps"] > 0).sum()
        ),
        "cases_flagged_for_review": int(len(review_df)),
        "nifti_cases": int(len(nifti_df)),
        "nifti_orientation_counts": {
            str(k): int(v)
            for k, v in nifti_df["orientation"].value_counts(dropna=False).items()
        }
    }

    with open(OUT / "script55_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    with open(OUT / "script55_summary.txt", "w", encoding="utf-8") as f:
        f.write("SCRIPT 55 - STANDARDIZATION PLANNING AUDIT\n")
        f.write("=" * 60 + "\n")
        for key, value in summary.items():
            f.write(f"{key}: {value}\n")

    print("\n" + "=" * 75)
    print("SCRIPT 55 SUMMARY")
    print("=" * 75)
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nDICOM status:")
    print(dicom_summary.to_string(index=False))

    print("\nNIfTI spacing/orientation summary:")
    print(nifti_summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUT)

    print("\nNOTE:")
    print("This is a metadata audit only.")
    print("No images were converted, resampled, normalized, or modified.")
    print("Review flags are screening indicators, not automatic exclusions.")


if __name__ == "__main__":
    main()
