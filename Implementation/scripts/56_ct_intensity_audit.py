from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
from pydicom.pixels import apply_modality_lut
import warnings

BASE = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    BASE / "results" / "cohort_phase" /
    "script53_corrected" / "preprocessing_manifest.csv"
)

OUT = (
    BASE / "results" / "preprocessing" /
    "script56_intensity_audit"
)
OUT.mkdir(parents=True, exist_ok=True)


def intensity_stats(array):
    values = np.asarray(array, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]

    if values.size == 0:
        return {
            "voxel_count": 0,
            "minimum": np.nan,
            "maximum": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "p01": np.nan,
            "p05": np.nan,
            "p25": np.nan,
            "median": np.nan,
            "p75": np.nan,
            "p95": np.nan,
            "p99": np.nan,
            "fraction_below_minus_1000": np.nan,
            "fraction_minus_1000_to_3071": np.nan,
            "fraction_above_3071": np.nan
        }

    percentiles = np.percentile(
        values, [1, 5, 25, 50, 75, 95, 99]
    )

    return {
        "voxel_count": int(values.size),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p01": float(percentiles[0]),
        "p05": float(percentiles[1]),
        "p25": float(percentiles[2]),
        "median": float(percentiles[3]),
        "p75": float(percentiles[4]),
        "p95": float(percentiles[5]),
        "p99": float(percentiles[6]),
        "fraction_below_minus_1000": float(np.mean(values < -1000)),
        "fraction_minus_1000_to_3071": float(
            np.mean((values >= -1000) & (values <= 3071))
        ),
        "fraction_above_3071": float(np.mean(values > 3071))
    }


def inspect_nifti(row):
    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])
    ct_path = Path(str(row["ct_path"]))

    result = {
        "patient_id": patient_id,
        "cohort": cohort,
        "source_format": "NIFTI",
        "source_path": str(ct_path),
        "status": "ERROR",
        "error": ""
    }

    try:
        image = nib.load(str(ct_path))
        data = image.get_fdata(dtype=np.float32)

        stats = intensity_stats(data)

        result.update(stats)
        result["shape"] = str(tuple(data.shape))
        result["header_slope"] = image.header.get_slope_inter()
        result["header_dtype"] = str(image.get_data_dtype())
        result["status"] = "PASS"

        del data

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def inspect_dicom(row):
    patient_id = str(row["patient_id"])
    directory = Path(str(row["dicom_directory"]))

    result = {
        "patient_id": patient_id,
        "cohort": str(row["cohort"]),
        "source_format": "DICOM",
        "source_path": str(directory),
        "selected_slices": 0,
        "decoded_slices": 0,
        "failed_slices": 0,
        "status": "ERROR",
        "error": ""
    }

    try:
        files = [
            p for p in directory.rglob("*")
            if p.is_file() and not p.name.startswith("._")
        ]

        slices = []

        for file_path in files:
            try:
                ds = pydicom.dcmread(
                    str(file_path),
                    stop_before_pixels=True,
                    force=False
                )

                if str(getattr(ds, "Modality", "")).upper() != "CT":
                    continue

                position = getattr(ds, "ImagePositionPatient", None)
                orientation = getattr(ds, "ImageOrientationPatient", None)

                if position is None or orientation is None:
                    continue

                orientation = np.asarray(orientation, dtype=float)
                normal = np.cross(orientation[:3], orientation[3:])
                normal = normal / np.linalg.norm(normal)

                projected = float(
                    np.dot(np.asarray(position, dtype=float), normal)
                )

                slices.append((projected, file_path))

            except Exception:
                continue

        slices.sort(key=lambda x: x[0])

        if not slices:
            result["error"] = "No readable CT slices found"
            return result

        # Select five evenly distributed slices from the series.
        indices = np.unique(
            np.linspace(
                0, len(slices) - 1,
                min(5, len(slices))
            ).round().astype(int)
        )

        selected = [slices[i][1] for i in indices]
        result["selected_slices"] = len(selected)

        arrays = []

        for file_path in selected:
            try:
                ds = pydicom.dcmread(str(file_path))
                pixels = ds.pixel_array

                # Apply modality LUT/rescale to obtain modality values.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    transformed = apply_modality_lut(pixels, ds)

                arrays.append(np.asarray(transformed, dtype=np.float32))
                result["decoded_slices"] += 1

            except Exception as exc:
                result["failed_slices"] += 1
                result["error"] += (
                    f"{file_path.name}: {type(exc).__name__}: {exc} | "
                )

        if not arrays:
            result["status"] = "NO_PIXEL_DATA"
            return result

        combined = np.concatenate(
            [a.ravel() for a in arrays]
        )

        stats = intensity_stats(combined)
        result.update(stats)
        result["status"] = (
            "PASS" if result["failed_slices"] == 0
            else "REVIEW_PARTIAL_DECODE"
        )

        del arrays, combined

    except Exception as exc:
        result["error"] += f"{type(exc).__name__}: {exc}"

    return result


def main():
    print("=" * 75)
    print("SCRIPT 56 - CT INTENSITY AUDIT")
    print("=" * 75)

    manifest = pd.read_csv(MANIFEST)

    nifti_cases = manifest[
        manifest["cohort"].isin(["CPTAC-PDA", "MSD"])
    ].copy()

    dicom_cases = manifest[
        manifest["cohort"].astype(str).str.contains(
            "TCIA", case=False
        )
    ].copy()

    results = []

    print(f"\nNIfTI cases: {len(nifti_cases)}")

    for i, (_, row) in enumerate(nifti_cases.iterrows(), 1):
        print(
            f"[NIfTI {i}/{len(nifti_cases)}] "
            f"{row['patient_id']} | {row['cohort']}"
        )
        results.append(inspect_nifti(row))

    print(f"\nDICOM cases: {len(dicom_cases)}")

    for i, (_, row) in enumerate(dicom_cases.iterrows(), 1):
        print(
            f"[DICOM {i}/{len(dicom_cases)}] "
            f"{row['patient_id']}"
        )
        results.append(inspect_dicom(row))

    df = pd.DataFrame(results)

    df.to_csv(
        OUT / "script56_case_intensity_statistics.csv",
        index=False
    )

    successful = df[df["status"].isin(["PASS", "REVIEW_PARTIAL_DECODE"])]

    numeric_cols = [
        "minimum", "maximum", "mean", "std",
        "p01", "p05", "median", "p95", "p99",
        "fraction_below_minus_1000",
        "fraction_minus_1000_to_3071",
        "fraction_above_3071"
    ]

    summary = (
        successful.groupby(["cohort", "source_format"])[numeric_cols]
        .agg(["count", "median", "min", "max"])
    )

    summary.to_csv(
        OUT / "script56_cohort_intensity_summary.csv"
    )

    status_summary = (
        df.groupby(["cohort", "status"])
        .size()
        .reset_index(name="cases")
    )

    status_summary.to_csv(
        OUT / "script56_status_summary.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("SCRIPT 56 SUMMARY")
    print("=" * 75)

    print("Total cases:", len(df))
    print("Successful:", int(df["status"].eq("PASS").sum()))
    print(
        "Partial decode:",
        int(df["status"].eq("REVIEW_PARTIAL_DECODE").sum())
    )
    print(
        "Errors:",
        int(df["status"].isin(["ERROR", "NO_PIXEL_DATA"]).sum())
    )

    print("\nStatus by cohort:")
    print(status_summary.to_string(index=False))

    print("\nCohort intensity summary:")
    print(summary.to_string())

    print("\nOutput directory:")
    print(OUT)

    print("\nNOTE:")
    print("NIfTI statistics use the scaled values returned by NiBabel.")
    print("DICOM statistics use the modality LUT/rescale operation.")
    print("DICOM statistics are based on five sampled slices per case.")
    print("No images were modified.")
    print("HU interpretation must be verified before windowing.")


if __name__ == "__main__":
    main()
