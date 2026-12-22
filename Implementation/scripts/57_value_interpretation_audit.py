from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
import warnings

BASE = Path(r"D:\RESEARCH HONORS\Implementation")
MANIFEST = BASE / "results" / "cohort_phase" / "script53_corrected" / "preprocessing_manifest.csv"

OUT = BASE / "results" / "preprocessing" / "script57_value_interpretation"
OUT.mkdir(parents=True, exist_ok=True)

SUSPICIOUS_VALUES = [-3024, -2048, -1024, -1000, 0, 3071]


def stats(values, prefix):
    x = np.asarray(values).ravel()
    x = x[np.isfinite(x)]

    if x.size == 0:
        return {f"{prefix}_{k}": np.nan for k in [
            "min", "max", "mean", "median", "p01", "p05", "p95", "p99"
        ]}

    p = np.percentile(x, [1, 5, 95, 99])

    return {
        f"{prefix}_min": float(np.min(x)),
        f"{prefix}_max": float(np.max(x)),
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_median": float(np.median(x)),
        f"{prefix}_p01": float(p[0]),
        f"{prefix}_p05": float(p[1]),
        f"{prefix}_p95": float(p[2]),
        f"{prefix}_p99": float(p[3])
    }


def value_frequencies(values, prefix):
    x = np.asarray(values).ravel()
    result = {}

    for value in SUSPICIOUS_VALUES:
        result[f"{prefix}_fraction_eq_{value}"] = float(
            np.mean(x == value)
        )

    return result


def inspect_nifti(row):
    path = Path(str(row["ct_path"]))

    result = {
        "patient_id": row["patient_id"],
        "cohort": row["cohort"],
        "format": "NIFTI",
        "path": str(path),
        "status": "ERROR",
        "error": ""
    }

    try:
        img = nib.load(str(path))
        proxy = img.dataobj

        # Values exactly as stored in the NIfTI data block.
        raw = np.asanyarray(proxy.get_unscaled())

        # Values after NiBabel proxy scaling.
        scaled = img.get_fdata(dtype=np.float32)

        slope = getattr(proxy, "slope", None)
        inter = getattr(proxy, "inter", None)

        result.update({
            "stored_dtype": str(raw.dtype),
            "scaled_dtype": str(scaled.dtype),
            "proxy_slope": slope,
            "proxy_intercept": inter,
            "header_scl_slope": img.header["scl_slope"].item(),
            "header_scl_inter": img.header["scl_inter"].item(),
            "shape": str(tuple(img.shape)),
            "stored_voxels": int(raw.size),
            "scaled_voxels": int(scaled.size)
        })

        result.update(stats(raw, "stored"))
        result.update(stats(scaled, "scaled"))
        result.update(value_frequencies(raw, "stored"))
        result.update(value_frequencies(scaled, "scaled"))

        # Compare the proxy-scaled values with the explicit NIfTI scaling.
        result["scaled_equals_stored_exactly"] = bool(
            np.array_equal(raw, scaled)
        )

        result["status"] = "PASS"

        del raw, scaled

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def inspect_dicom(row):
    directory = Path(str(row["dicom_directory"]))

    result = {
        "patient_id": row["patient_id"],
        "cohort": row["cohort"],
        "format": "DICOM",
        "path": str(directory),
        "selected_slices": 0,
        "decoded_slices": 0,
        "failed_slices": 0,
        "status": "ERROR",
        "error": ""
    }

    try:
        candidates = []

        for file_path in directory.rglob("*"):
            if not file_path.is_file() or file_path.name.startswith("._"):
                continue

            try:
                ds = pydicom.dcmread(
                    str(file_path),
                    stop_before_pixels=True,
                    force=False
                )

                if str(getattr(ds, "Modality", "")).upper() != "CT":
                    continue

                pos = np.asarray(
                    getattr(ds, "ImagePositionPatient", [0, 0, 0]),
                    dtype=float
                )
                ori = np.asarray(
                    getattr(ds, "ImageOrientationPatient", []),
                    dtype=float
                )

                if ori.size == 6:
                    normal = np.cross(ori[:3], ori[3:])
                    normal /= np.linalg.norm(normal)
                    position = float(np.dot(pos, normal))
                else:
                    position = float(len(candidates))

                candidates.append((position, file_path))

            except Exception:
                continue

        candidates.sort(key=lambda x: x[0])

        if not candidates:
            result["error"] = "No readable CT slices found"
            return result

        indices = np.unique(
            np.linspace(0, len(candidates) - 1, min(5, len(candidates)))
            .round().astype(int)
        )

        selected = [candidates[i][1] for i in indices]
        result["selected_slices"] = len(selected)

        raw_arrays = []
        transformed_arrays = []
        header_records = []

        for file_path in selected:
            try:
                ds = pydicom.dcmread(str(file_path))
                raw = ds.pixel_array

                has_slope = "RescaleSlope" in ds
                has_intercept = "RescaleIntercept" in ds
                has_lut = "ModalityLUTSequence" in ds

                record = {
                    "file": file_path.name,
                    "pixel_representation": getattr(ds, "PixelRepresentation", None),
                    "bits_allocated": getattr(ds, "BitsAllocated", None),
                    "bits_stored": getattr(ds, "BitsStored", None),
                    "high_bit": getattr(ds, "HighBit", None),
                    "rescale_slope_present": has_slope,
                    "rescale_intercept_present": has_intercept,
                    "rescale_slope": getattr(ds, "RescaleSlope", None),
                    "rescale_intercept": getattr(ds, "RescaleIntercept", None),
                    "rescale_type": getattr(ds, "RescaleType", None),
                    "modality_lut_present": has_lut,
                    "pixel_padding_present": "PixelPaddingValue" in ds,
                    "pixel_padding_value": getattr(ds, "PixelPaddingValue", None),
                    "pixel_padding_range_limit": getattr(ds, "PixelPaddingRangeLimit", None),
                    "photometric_interpretation": getattr(ds, "PhotometricInterpretation", None),
                    "transfer_syntax": str(ds.file_meta.TransferSyntaxUID)
                    if getattr(ds, "file_meta", None) else ""
                }

                header_records.append(record)
                raw_arrays.append(np.asarray(raw))

                # Apply only an explicitly present modality transform.
                if has_lut:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        transformed = pydicom.pixels.apply_modality_lut(raw, ds)
                    transformed_arrays.append(np.asarray(transformed))
                elif has_slope or has_intercept:
                    slope = float(getattr(ds, "RescaleSlope", 1.0))
                    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
                    transformed_arrays.append(raw.astype(np.float32) * slope + intercept)
                else:
                    # No modality transform present: preserve raw values.
                    transformed_arrays.append(raw.astype(np.float32))

                result["decoded_slices"] += 1

            except Exception as exc:
                result["failed_slices"] += 1
                result["error"] += (
                    f"{file_path.name}: {type(exc).__name__}: {exc} | "
                )

        if not raw_arrays:
            result["status"] = "NO_PIXEL_DATA"
            return result

        raw_all = np.concatenate([x.ravel() for x in raw_arrays])
        transformed_all = np.concatenate(
            [x.ravel() for x in transformed_arrays]
        )

        result.update(stats(raw_all, "raw"))
        result.update(stats(transformed_all, "modality"))
        result.update(value_frequencies(raw_all, "raw"))

        headers = pd.DataFrame(header_records)

        for col in headers.columns:
            if col == "file":
                continue
            values = headers[col].astype(str).unique()
            result[f"header_{col}_values"] = " | ".join(map(str, values[:10]))

        result["status"] = (
            "PASS" if result["failed_slices"] == 0
            else "REVIEW_PARTIAL_DECODE"
        )

        del raw_arrays, transformed_arrays, raw_all, transformed_all

    except Exception as exc:
        result["error"] += f"{type(exc).__name__}: {exc}"

    return result


def main():
    print("=" * 75)
    print("SCRIPT 57 - STORED VALUE AND INTENSITY INTERPRETATION AUDIT")
    print("=" * 75)

    manifest = pd.read_csv(MANIFEST)

    results = []

    nifti = manifest[
        manifest["cohort"].isin(["CPTAC-PDA", "MSD"])
    ]

    dicom = manifest[
        manifest["cohort"].astype(str).str.contains("TCIA", case=False)
    ]

    print(f"\nNIfTI cases: {len(nifti)}")

    for i, (_, row) in enumerate(nifti.iterrows(), 1):
        print(f"[NIfTI {i}/{len(nifti)}] {row['patient_id']}")
        results.append(inspect_nifti(row))

    print(f"\nDICOM cases: {len(dicom)}")

    for i, (_, row) in enumerate(dicom.iterrows(), 1):
        print(f"[DICOM {i}/{len(dicom)}] {row['patient_id']}")
        results.append(inspect_dicom(row))

    df = pd.DataFrame(results)

    df.to_csv(
        OUT / "script57_value_interpretation_by_case.csv",
        index=False
    )

    status = (
        df.groupby(["cohort", "format", "status"])
        .size().reset_index(name="cases")
    )

    status.to_csv(
        OUT / "script57_status_summary.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("SCRIPT 57 SUMMARY")
    print("=" * 75)

    print("Total cases:", len(df))
    print("\nStatus:")
    print(status.to_string(index=False))

    print("\nNIfTI proxy scaling:")
    print(
        df[df["format"] == "NIFTI"][
            ["cohort", "proxy_slope", "proxy_intercept"]
        ].groupby("cohort").agg(["count", "nunique"]).to_string()
    )

    print("\nDICOM metadata presence:")
    dicom_df = df[df["format"] == "DICOM"]

    for col in [
        "header_rescale_slope_present_values",
        "header_rescale_intercept_present_values",
        "header_modality_lut_present_values",
        "header_pixel_padding_present_values",
        "header_pixel_representation_values",
        "header_bits_stored_values"
    ]:
        if col in dicom_df:
            print(f"\n{col}:")
            print(dicom_df[col].value_counts(dropna=False).to_string())

    print("\nOutput directory:")
    print(OUT)

    print("\nNOTE:")
    print("This audit does not assert that values are HU.")
    print("DICOM statistics use five sampled slices per patient.")
    print("No source images were modified.")


if __name__ == "__main__":
    main()
