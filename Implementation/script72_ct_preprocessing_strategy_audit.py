
from pathlib import Path
import json
import traceback
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom


# ============================================================
# SCRIPT 72
# CT INTENSITY AND WINDOWING SENSITIVITY AUDIT
#
# Read-only audit.
# No clipping, normalization, resampling, or source modification.
# ============================================================

BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "preprocessing"
    / "script72_ct_preprocessing_strategy_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Candidate numerical windows.
# These are comparison candidates, NOT approved settings.
WINDOWS = {
    "W1_-1000_400": (-1000.0, 400.0),
    "W2_-200_300": (-200.0, 300.0),
    "W3_-150_250": (-150.0, 250.0),
    "W4_-125_225": (-125.0, 225.0),
    "W5_-100_200": (-100.0, 200.0),
}

# NIfTI sampling:
# Read every axial slice for exact extrema and threshold counts.
# Sample every 8th in-plane pixel for percentile/window estimates.
NIFTI_SAMPLE_STEP = 8

# TCIA: sample five slices distributed through each CT series.
DICOM_SLICES_PER_CASE = 5


def safe_path(value):
    if pd.isna(value) or not str(value).strip():
        return None
    return Path(str(value).strip().strip('"'))


def is_nifti(path):
    if path is None:
        return False
    value = str(path).lower()
    return value.endswith(".nii") or value.endswith(".nii.gz")


def calculate_distribution(values):
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise ValueError("No finite intensity samples available")

    return {
        "sample_count": int(values.size),
        "sample_min": float(np.min(values)),
        "sample_max": float(np.max(values)),
        "sample_mean": float(np.mean(values)),
        "sample_std": float(np.std(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def calculate_window_metrics(values):
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]

    result = {}

    for name, (lower, upper) in WINDOWS.items():
        below = values < lower
        above = values > upper

        result[f"{name}_below_pct"] = float(
            np.mean(below) * 100
        )
        result[f"{name}_above_pct"] = float(
            np.mean(above) * 100
        )
        result[f"{name}_clipped_pct"] = float(
            np.mean(below | above) * 100
        )
        result[f"{name}_within_pct"] = float(
            np.mean((values >= lower) & (values <= upper)) * 100
        )

    return result


def inspect_nifti(row):
    ct_path = safe_path(row.get("ct_path"))

    if ct_path is None or not ct_path.exists():
        raise FileNotFoundError(f"NIfTI CT path unavailable: {ct_path}")

    if not is_nifti(ct_path):
        raise ValueError(f"CT path is not NIfTI: {ct_path}")

    img = nib.load(str(ct_path))

    if len(img.shape) != 3:
        raise ValueError(f"Expected 3D CT, got shape {img.shape}")

    x_size, y_size, z_size = img.shape[:3]

    exact_min = float("inf")
    exact_max = float("-inf")
    total_voxels = 0
    finite_voxels = 0
    below_minus_1024 = 0
    below_minus_1000 = 0
    below_minus_500 = 0
    samples = []

    # Slice-wise scan avoids loading the complete volume into RAM.
    for z in range(z_size):
        slice_data = np.asarray(
            img.dataobj[:, :, z],
            dtype=np.float32
        )

        finite = np.isfinite(slice_data)
        finite_data = slice_data[finite]

        if finite_data.size == 0:
            continue

        total_voxels += int(slice_data.size)
        finite_voxels += int(finite_data.size)

        exact_min = min(exact_min, float(np.min(finite_data)))
        exact_max = max(exact_max, float(np.max(finite_data)))

        below_minus_1024 += int(np.count_nonzero(finite_data < -1024))
        below_minus_1000 += int(np.count_nonzero(finite_data < -1000))
        below_minus_500 += int(np.count_nonzero(finite_data < -500))

        sampled = slice_data[
            ::NIFTI_SAMPLE_STEP,
            ::NIFTI_SAMPLE_STEP
        ].ravel()

        sampled = sampled[np.isfinite(sampled)]

        if sampled.size:
            samples.append(sampled)

    if not samples or finite_voxels == 0:
        raise ValueError("No finite CT voxels found")

    sample_values = np.concatenate(samples)
    distribution = calculate_distribution(sample_values)
    window_metrics = calculate_window_metrics(sample_values)

    zooms = tuple(float(v) for v in img.header.get_zooms()[:3])

    result = {
        "input_type": "NIFTI",
        "ct_path": str(ct_path),
        "shape": str(tuple(int(v) for v in img.shape)),
        "spacing_mm": str(zooms),
        "orientation": str(nib.aff2axcodes(img.affine)),
        "total_voxels": int(total_voxels),
        "finite_voxels": int(finite_voxels),
        "exact_volume_min": exact_min,
        "exact_volume_max": exact_max,
        "voxels_below_minus_1024": below_minus_1024,
        "voxels_below_minus_1000": below_minus_1000,
        "voxels_below_minus_500": below_minus_500,
        "below_minus_1024_pct_exact": (
            below_minus_1024 / finite_voxels * 100
        ),
        "below_minus_1000_pct_exact": (
            below_minus_1000 / finite_voxels * 100
        ),
        "below_minus_500_pct_exact": (
            below_minus_500 / finite_voxels * 100
        ),
        "intensity_sample_method": (
            f"All axial slices; every {NIFTI_SAMPLE_STEP}th "
            "pixel in both in-plane dimensions"
        ),
        **distribution,
        **window_metrics,
    }

    return result


def read_tcia_ct_headers(dicom_dir):
    records = []

    for path in dicom_dir.rglob("*"):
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

            # Exclude explicitly identified localizer images.
            image_type = getattr(ds, "ImageType", [])
            image_type_text = " ".join(
                str(v).upper() for v in image_type
            )

            if "LOCALIZER" in image_type_text:
                continue

            position = getattr(ds, "ImagePositionPatient", None)

            if position is not None and len(position) >= 3:
                sort_position = float(position[2])
            else:
                sort_position = float(
                    getattr(ds, "InstanceNumber", len(records))
                )

            records.append({
                "path": path,
                "series_uid": str(
                    getattr(ds, "SeriesInstanceUID", "")
                ),
                "sop_uid": str(
                    getattr(ds, "SOPInstanceUID", "")
                ),
                "position": sort_position,
                "instance_number": str(
                    getattr(ds, "InstanceNumber", "")
                ),
            })

        except Exception:
            continue

    return records


def inspect_tcia(row):
    dicom_dir = safe_path(row.get("dicom_directory"))

    if dicom_dir is None or not dicom_dir.exists():
        raise FileNotFoundError(
            f"TCIA DICOM directory unavailable: {dicom_dir}"
        )

    if not dicom_dir.is_dir():
        raise NotADirectoryError(str(dicom_dir))

    records = read_tcia_ct_headers(dicom_dir)

    if not records:
        raise ValueError("No readable non-localizer CT images found")

    series_uids = sorted({
        r["series_uid"] for r in records if r["series_uid"]
    })

    if len(series_uids) != 1:
        raise ValueError(
            f"Expected one CT series, found {len(series_uids)}"
        )

    records.sort(key=lambda r: r["position"])

    n = len(records)
    sample_count = min(DICOM_SLICES_PER_CASE, n)

    selected_indices = np.unique(
        np.linspace(
            0, n - 1, num=sample_count, dtype=int
        )
    )

    selected = [records[int(i)] for i in selected_indices]

    samples = []
    exact_min = float("inf")
    exact_max = float("-inf")
    total_sample_pixels = 0
    padding_pixels = 0
    rescale_pairs = set()
    selected_instances = []

    for record in selected:
        ds = pydicom.dcmread(
            str(record["path"]),
            force=True
        )

        pixel_array = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))

        rescale_pairs.add((slope, intercept))

        transformed = pixel_array * slope + intercept

        finite = np.isfinite(transformed)
        values = transformed[finite]

        if values.size == 0:
            continue

        exact_min = min(exact_min, float(np.min(values)))
        exact_max = max(exact_max, float(np.max(values)))

        total_sample_pixels += int(values.size)

        padding_value = getattr(ds, "PixelPaddingValue", None)
        if padding_value is not None:
            padding_pixels += int(
                np.count_nonzero(pixel_array == float(padding_value))
            )

        samples.append(values.ravel())

        selected_instances.append(
            str(getattr(ds, "InstanceNumber", ""))
        )

    if not samples:
        raise ValueError("No usable DICOM pixel samples found")

    sample_values = np.concatenate(samples)
    distribution = calculate_distribution(sample_values)
    window_metrics = calculate_window_metrics(sample_values)

    return {
        "input_type": "DICOM",
        "ct_path": str(dicom_dir),
        "shape": "",
        "spacing_mm": "",
        "orientation": "",
        "dicom_series_count": len(series_uids),
        "dicom_instance_count": n,
        "dicom_sampled_slice_count": len(selected_instances),
        "dicom_sampled_instances": ";".join(selected_instances),
        "dicom_rescale_pairs": str(sorted(rescale_pairs)),
        "dicom_pixel_padding_value_present": any(
            getattr(
                pydicom.dcmread(
                    str(r["path"]),
                    stop_before_pixels=True,
                    force=True
                ),
                "PixelPaddingValue",
                None
            ) is not None
            for r in selected
        ),
        "dicom_padding_pixel_count_sampled": padding_pixels,
        "total_voxels": total_sample_pixels,
        "finite_voxels": total_sample_pixels,
        "exact_volume_min": exact_min,
        "exact_volume_max": exact_max,
        "intensity_sample_method": (
            f"{len(selected_instances)} evenly distributed "
            "non-localizer CT slices"
        ),
        **distribution,
        **window_metrics,
    }


def main():
    print("=" * 72)
    print("SCRIPT 72 - CT INTENSITY AND WINDOWING SENSITIVITY AUDIT")
    print("=" * 72)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(MANIFEST_PATH)

    required = [
        "case_uid",
        "patient_id",
        "cohort",
        "label",
        "ct_path",
        "dicom_directory",
    ]

    missing = [c for c in required if c not in manifest.columns]
    if missing:
        raise ValueError(f"Manifest columns missing: {missing}")

    print("Manifest records:", len(manifest))
    print("Candidate windows:")
    for name, bounds in WINDOWS.items():
        print(f"  {name}: {bounds}")

    results = []

    for index, row in manifest.iterrows():
        case_uid = str(row["case_uid"])
        cohort = str(row["cohort"])

        print(
            f"[{index + 1}/{len(manifest)}] "
            f"{case_uid} | {cohort}"
        )

        try:
            if cohort in ("CPTAC-PDA", "MSD"):
                audit = inspect_nifti(row)
            elif cohort == "TCIA-Pancreas-CT":
                audit = inspect_tcia(row)
            else:
                raise ValueError(f"Unknown cohort: {cohort}")

            record = {
                "case_uid": case_uid,
                "patient_id": row["patient_id"],
                "cohort": cohort,
                "label": row["label"],
                "audit_status": "PASS",
                **audit,
                "error": "",
            }

        except Exception as exc:
            record = {
                "case_uid": case_uid,
                "patient_id": row.get("patient_id", ""),
                "cohort": cohort,
                "label": row.get("label", ""),
                "input_type": "ERROR",
                "audit_status": "ERROR",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }

        results.append(record)

    result_df = pd.DataFrame(results)

    case_path = OUTPUT_DIR / "script72_case_intensity_audit.csv"
    result_df.to_csv(case_path, index=False)

    # Cohort-level summaries.
    numeric_columns = [
        "sample_min",
        "sample_max",
        "sample_mean",
        "sample_std",
        "p01",
        "p05",
        "p25",
        "p50",
        "p75",
        "p95",
        "p99",
        "below_minus_1024_pct_exact",
        "below_minus_1000_pct_exact",
        "below_minus_500_pct_exact",
    ]

    numeric_columns += [
        f"{window}_{metric}"
        for window in WINDOWS
        for metric in (
            "below_pct",
            "above_pct",
            "clipped_pct",
            "within_pct",
        )
    ]

    available_numeric = [
        c for c in numeric_columns if c in result_df.columns
    ]

    summary_rows = []

    for cohort, group in result_df.groupby("cohort"):
        row_summary = {
            "cohort": cohort,
            "records": len(group),
            "pass": int((group["audit_status"] == "PASS").sum()),
            "errors": int((group["audit_status"] == "ERROR").sum()),
        }

        for column in available_numeric:
            row_summary[f"median_{column}"] = pd.to_numeric(
                group[column], errors="coerce"
            ).median()

        summary_rows.append(row_summary)

    summary_df = pd.DataFrame(summary_rows)

    summary_path = OUTPUT_DIR / "script72_cohort_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Overall audit summary.
    status_counts = result_df["audit_status"].value_counts().to_dict()

    json_summary = {
        "script": "72",
        "title": "CT Intensity and Windowing Sensitivity Audit",
        "manifest_records": int(len(manifest)),
        "audited_records": int(len(result_df)),
        "status_counts": {
            str(k): int(v) for k, v in status_counts.items()
        },
        "candidate_windows": {
            name: {"lower": low, "upper": high}
            for name, (low, high) in WINDOWS.items()
        },
        "nifti_sampling": (
            "All axial slices scanned for exact extrema and threshold "
            "counts; every eighth in-plane pixel sampled for distribution "
            "and window sensitivity estimates."
        ),
        "dicom_sampling": (
            "Five evenly distributed non-localizer CT slices per case, "
            "or fewer when the series has fewer slices."
        ),
        "interpretation_warning": (
            "NIfTI numerical values are not automatically assumed to be HU. "
            "Window clipping percentages are estimated from samples. "
            "DICOM values are transformed using RescaleSlope and "
            "RescaleIntercept. No images were modified."
        ),
        "source_images_modified": False,
        "masks_modified": False,
        "patients_excluded": 0,
        "preprocessing_applied": False,
        "final_window_selected": False,
    }

    json_path = OUTPUT_DIR / "script72_summary.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_summary, f, indent=4)

    report_path = OUTPUT_DIR / "script72_audit_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(
            "SCRIPT 72 - CT INTENSITY AND WINDOWING SENSITIVITY AUDIT\n"
        )
        f.write("=" * 72 + "\n\n")
        f.write(f"Manifest records: {len(manifest)}\n")
        f.write(f"Audited records: {len(result_df)}\n")
        f.write(f"Status counts: {status_counts}\n\n")

        f.write("CANDIDATE WINDOWS\n")
        for name, bounds in WINDOWS.items():
            f.write(f"{name}: {bounds}\n")

        f.write("\nCOHORT SUMMARY\n")
        f.write(summary_df.to_string(index=False))

        f.write("\n\nMETHODOLOGY AND LIMITATIONS\n")
        f.write(
            "1. NIfTI volumes were scanned slice by slice. Exact extrema "
            "and counts below selected thresholds were calculated across "
            "all finite voxels.\n"
        )
        f.write(
            "2. NIfTI percentile and window sensitivity estimates use "
            "every eighth in-plane pixel from every axial slice.\n"
        )
        f.write(
            "3. TCIA DICOM analysis uses five evenly distributed "
            "non-localizer CT slices per case.\n"
        )
        f.write(
            "4. DICOM RescaleSlope and RescaleIntercept are applied "
            "before intensity analysis.\n"
        )
        f.write(
            "5. NIfTI values are not automatically assumed to be HU.\n"
        )
        f.write(
            "6. Candidate windowing percentages are sample-based "
            "estimates, not evidence that a window is clinically optimal.\n"
        )
        f.write(
            "7. No clipping, normalization, resampling, image modification, "
            "mask modification, or patient exclusion was performed.\n"
        )
        f.write(
            "8. No final preprocessing window was selected.\n"
        )

    print("\n" + "=" * 72)
    print("SCRIPT 72 COMPLETED")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print("\nCase audit:", case_path)
    print("Cohort summary:", summary_path)
    print("JSON summary:", json_path)
    print("Audit report:", report_path)


if __name__ == "__main__":
    main()
