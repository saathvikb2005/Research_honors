from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
import pydicom

# ============================================================
# SCRIPT 44: MULTI-COHORT CT IMAGE-PROPERTIES AUDIT
# CPTAC-PDA + MSD + TCIA-Pancreas-CT
# Metadata-first audit; does not modify images or masks.
# ============================================================

print("=" * 76)
print("SCRIPT 44: MULTI-COHORT IMAGE-PROPERTIES AUDIT")
print("=" * 76)

PROJECT = Path(r"D:\RESEARCH HONORS\Implementation")
MANIFEST_PATH = (
    PROJECT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)
OUTPUT_DIR = PROJECT / "results" / "cohort_phase" / "script44"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CASE_REPORT = OUTPUT_DIR / "image_properties_case_report.csv"
SUMMARY_REPORT = OUTPUT_DIR / "image_properties_summary.csv"
ERROR_REPORT = OUTPUT_DIR / "image_properties_errors.csv"

# Read the frozen cohort manifest.
if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(MANIFEST_PATH)

manifest = pd.read_csv(MANIFEST_PATH, dtype=str).fillna("")

required = {
    "patient_id", "cohort", "label", "ct_path",
    "dicom_directory", "pancreas_mask_path", "tumor_mask_path"
}
missing = required - set(manifest.columns)
if missing:
    raise ValueError(f"Manifest missing columns: {sorted(missing)}")

if len(manifest) != 171:
    raise ValueError(f"Expected 171 rows; found {len(manifest)}")

print(f"Manifest records: {len(manifest)}")
print("Cohorts:")
print(manifest.groupby(["cohort", "label"]).size().to_string())

def safe_float(value):
    try:
        return float(value)
    except Exception:
        return np.nan

def sample_nifti(path):
    """Read NIfTI header and sparse voxel samples without loading full volume."""
    img = nib.load(str(path))
    shape = tuple(int(x) for x in img.shape)
    zooms = tuple(float(x) for x in img.header.get_zooms()[:len(shape)])
    affine = np.asarray(img.affine, dtype=float)
    axcodes = "".join(nib.aff2axcodes(affine))
    dtype = str(img.get_data_dtype())

    # Sample up to five positions along the final axis.
    proxy = img.dataobj
    samples = []
    if len(shape) >= 3:
        positions = np.unique(
            np.linspace(0, shape[2] - 1, min(5, shape[2])).astype(int)
        )
        for z in positions:
            plane = np.asarray(proxy[:, :, int(z)], dtype=np.float32)
            finite = plane[np.isfinite(plane)]
            if finite.size:
                # Limit memory and avoid a large percentile computation.
                if finite.size > 100000:
                    finite = finite[::max(1, finite.size // 100000)]
                samples.append(finite)
    else:
        arr = np.asarray(proxy, dtype=np.float32).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size > 100000:
            arr = arr[::max(1, arr.size // 100000)]
        if arr.size:
            samples.append(arr)

    if samples:
        values = np.concatenate(samples)
        vmin = float(np.min(values))
        vmax = float(np.max(values))
        p01, p50, p99 = [float(x) for x in np.percentile(values, [1, 50, 99])]
    else:
        vmin = vmax = p01 = p50 = p99 = np.nan

    return {
        "image_format": "NIFTI",
        "image_shape": "x".join(map(str, shape)),
        "voxel_spacing_mm": ";".join(f"{x:.5g}" for x in zooms),
        "orientation": axcodes,
        "pixel_dtype": dtype,
        "sampled_min": vmin,
        "sampled_max": vmax,
        "sampled_p01": p01,
        "sampled_median": p50,
        "sampled_p99": p99,
        "dicom_series_uid": "",
        "dicom_slice_count": 0,
        "dicom_orientation_consistent": ""
    }

def audit_dicom_directory(directory):
    """Inspect DICOM headers, identify dominant CT series and sample pixel values."""
    files = [
        p for p in Path(directory).rglob("*")
        if p.is_file() and not p.name.startswith("._")
    ]
    headers = []
    read_errors = []

    for path in files:
        try:
            ds = pydicom.dcmread(
                str(path), stop_before_pixels=True, force=True,
                specific_tags=[
                    "Modality", "SeriesInstanceUID", "SOPInstanceUID",
                    "Rows", "Columns", "PixelSpacing", "SliceThickness",
                    "SpacingBetweenSlices", "ImagePositionPatient",
                    "ImageOrientationPatient", "InstanceNumber",
                    "RescaleSlope", "RescaleIntercept"
                ]
            )
            if str(getattr(ds, "Modality", "")) == "CT":
                headers.append((path, ds))
        except Exception as exc:
            read_errors.append(f"{path.name}: {exc}")

    if not headers:
        raise RuntimeError(
            f"No readable CT DICOM instances in {directory}; "
            f"files_seen={len(files)}, read_errors={len(read_errors)}"
        )

    # Use the most frequent SeriesInstanceUID as the principal series.
    series_counts = {}
    for _, ds in headers:
        uid = str(getattr(ds, "SeriesInstanceUID", ""))
        series_counts[uid] = series_counts.get(uid, 0) + 1
    dominant_uid = max(series_counts, key=series_counts.get)
    selected = [(p, ds) for p, ds in headers
                if str(getattr(ds, "SeriesInstanceUID", "")) == dominant_uid]

    first = selected[0][1]
    rows = int(getattr(first, "Rows", 0))
    cols = int(getattr(first, "Columns", 0))
    pixel_spacing = getattr(first, "PixelSpacing", [])
    ps = tuple(float(x) for x in pixel_spacing) if len(pixel_spacing) >= 2 else ()

    orientations = []
    positions = []
    for _, ds in selected:
        ori = getattr(ds, "ImageOrientationPatient", None)
        pos = getattr(ds, "ImagePositionPatient", None)
        if ori is not None:
            orientations.append(tuple(round(float(x), 5) for x in ori))
        if pos is not None:
            positions.append(tuple(float(x) for x in pos))

    orientation_consistent = (
        len(set(orientations)) <= 1 and len(orientations) == len(selected)
    )

    # Estimate slice interval from physical positions where possible.
    slice_spacing = np.nan
    if len(positions) >= 2 and hasattr(first, "ImageOrientationPatient"):
        ori = np.asarray(first.ImageOrientationPatient, dtype=float)
        normal = np.cross(ori[:3], ori[3:])
        normal = normal / (np.linalg.norm(normal) + 1e-12)
        projections = sorted(float(np.dot(np.asarray(p), normal)) for p in positions)
        diffs = np.diff(projections)
        diffs = np.abs(diffs[np.abs(diffs) > 1e-5])
        if diffs.size:
            slice_spacing = float(np.median(diffs))
    if not np.isfinite(slice_spacing):
        slice_spacing = safe_float(
            getattr(first, "SpacingBetweenSlices",
                    getattr(first, "SliceThickness", np.nan))
        )

    # Decode a small number of actual slices for approximate HU statistics.
    ordered = sorted(
        selected,
        key=lambda item: (
            float(np.dot(
                np.asarray(getattr(item[1], "ImagePositionPatient", [0, 0, 0]), dtype=float),
                np.cross(
                    np.asarray(getattr(item[1], "ImageOrientationPatient", [1,0,0,0,1,0]), dtype=float)[:3],
                    np.asarray(getattr(item[1], "ImageOrientationPatient", [1,0,0,0,1,0]), dtype=float)[3:]
                )
            )) if hasattr(item[1], "ImagePositionPatient") else
            float(getattr(item[1], "InstanceNumber", 0))
        )
    )

    sample_indices = np.unique(
        np.linspace(0, len(ordered)-1, min(5, len(ordered))).astype(int)
    )
    pixel_samples = []
    slopes, intercepts = [], []
    pixel_errors = []

    for idx in sample_indices:
        path = ordered[int(idx)][0]
        try:
            ds = pydicom.dcmread(str(path), force=True)
            arr = ds.pixel_array.astype(np.float32)
            slope = safe_float(getattr(ds, "RescaleSlope", 1.0))
            intercept = safe_float(getattr(ds, "RescaleIntercept", 0.0))
            if not np.isfinite(slope):
                slope = 1.0
            if not np.isfinite(intercept):
                intercept = 0.0
            arr = arr * slope + intercept
            finite = arr[np.isfinite(arr)]
            if finite.size:
                pixel_samples.append(finite.ravel())
            slopes.append(slope)
            intercepts.append(intercept)
        except Exception as exc:
            pixel_errors.append(f"{path.name}: {exc}")

    if pixel_samples:
        values = np.concatenate(pixel_samples)
        if values.size > 500000:
            values = values[::max(1, values.size // 500000)]
        vmin = float(np.min(values))
        vmax = float(np.max(values))
        p01, p50, p99 = [float(x) for x in np.percentile(values, [1, 50, 99])]
    else:
        vmin = vmax = p01 = p50 = p99 = np.nan

    return {
        "image_format": "DICOM",
        "image_shape": f"{rows}x{cols}x{len(selected)}",
        "voxel_spacing_mm": (
            f"{ps[0]:.5g};{ps[1]:.5g};{slice_spacing:.5g}"
            if ps else f"NA;NA;{slice_spacing:.5g}"
        ),
        "orientation": (
            ";".join(f"{x:.5g}" for x in orientations[0])
            if orientations else ""
        ),
        "pixel_dtype": str(getattr(first, "BitsAllocated", "")),
        "sampled_min": vmin,
        "sampled_max": vmax,
        "sampled_p01": p01,
        "sampled_median": p50,
        "sampled_p99": p99,
        "dicom_series_uid": dominant_uid,
        "dicom_slice_count": len(selected),
        "dicom_orientation_consistent": orientation_consistent,
        "dicom_series_count": len(series_counts),
        "dicom_non_ct_files_or_other_series": len(files) - len(selected),
        "dicom_header_read_errors": len(read_errors),
        "dicom_pixel_sample_errors": len(pixel_errors),
        "rescale_slope_sampled": ";".join(map(str, slopes)),
        "rescale_intercept_sampled": ";".join(map(str, intercepts))
    }

case_rows = []
error_rows = []

for index, row in manifest.iterrows():
    patient_id = row["patient_id"]
    cohort = row["cohort"]
    print(f"[{index + 1}/{len(manifest)}] {cohort} | {patient_id}")

    result = {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": row["label"],
        "ct_path": row["ct_path"],
        "dicom_directory": row["dicom_directory"],
        "pancreas_mask_path": row["pancreas_mask_path"],
        "tumor_mask_path": row["tumor_mask_path"],
        "status": "PENDING",
        "error": ""
    }

    try:
        if row["ct_path"].strip():
            ct_path = Path(row["ct_path"])
            if not ct_path.is_file():
                raise FileNotFoundError(f"CT NIfTI not found: {ct_path}")
            result.update(sample_nifti(ct_path))

        elif row["dicom_directory"].strip():
            dicom_dir = Path(row["dicom_directory"])
            if not dicom_dir.is_dir():
                raise FileNotFoundError(f"DICOM directory not found: {dicom_dir}")
            result.update(audit_dicom_directory(dicom_dir))

        else:
            raise ValueError("Neither ct_path nor dicom_directory is populated")

        # Audit NIfTI masks' existence and geometry without changing them.
        for field, prefix in [
            ("pancreas_mask_path", "pancreas_mask"),
            ("tumor_mask_path", "tumor_mask")
        ]:
            mask_value = row[field].strip()
            result[f"{prefix}_exists"] = bool(mask_value and Path(mask_value).is_file())
            result[f"{prefix}_format"] = (
                "DICOM_SEG" if mask_value.lower().endswith(".dcm")
                else "NIFTI" if mask_value.lower().endswith((".nii", ".nii.gz"))
                else "NA"
            )

            if mask_value and not Path(mask_value).is_file():
                raise FileNotFoundError(f"{field} missing: {mask_value}")

        result["status"] = "PASS"

    except Exception as exc:
        result["status"] = "ERROR"
        result["error"] = str(exc)
        error_rows.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc)
        })
        print(f"  ERROR: {exc}")

    case_rows.append(result)

case_df = pd.DataFrame(case_rows)
case_df.to_csv(CASE_REPORT, index=False)

if error_rows:
    pd.DataFrame(error_rows).to_csv(ERROR_REPORT, index=False)
elif ERROR_REPORT.exists():
    ERROR_REPORT.unlink()

# Cohort-level summary
summary_rows = []
for cohort, group in case_df.groupby("cohort"):
    summary_rows.append({
        "cohort": cohort,
        "cases": len(group),
        "passed": int((group["status"] == "PASS").sum()),
        "errors": int((group["status"] == "ERROR").sum()),
        "image_formats": ";".join(sorted(
            group["image_format"].dropna().astype(str).unique()
        )),
        "unique_shapes": group["image_shape"].nunique(),
        "unique_spacing_patterns": group["voxel_spacing_mm"].nunique()
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(SUMMARY_REPORT, index=False)

print("\n" + "=" * 76)
print("SCRIPT 44 SUMMARY")
print("=" * 76)
print(f"Cases audited: {len(case_df)}")
print(f"Successful: {(case_df['status'] == 'PASS').sum()}")
print(f"Errors: {(case_df['status'] == 'ERROR').sum()}")
print("\nCOHORT SUMMARY:")
print(summary_df.to_string(index=False))
print("\nOUTPUTS:")
print(CASE_REPORT)
print(SUMMARY_REPORT)
if error_rows:
    print(ERROR_REPORT)

print("\nSCRIPT 44 COMPLETED")
print("Note: sampled intensity statistics are diagnostic summaries,")
print("not a replacement for full-volume intensity validation.")
