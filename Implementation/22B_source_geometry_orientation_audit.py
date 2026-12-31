
from pathlib import Path
import json
import csv
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom


ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "preprocessing"
    / "step22b_source_geometry_orientation_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "step22b_patient_geometry.csv"
JSON_PATH = OUTPUT_DIR / "step22b_summary.json"
TXT_PATH = OUTPUT_DIR / "step22b_audit_report.txt"


def vector_text(v):
    return ",".join(f"{float(x):.6f}" for x in v)


def classify_axis(vector):
    """
    Identify the dominant patient-coordinate direction.
    DICOM patient coordinates:
      +X = Left, +Y = Posterior, +Z = Superior.
    """
    v = np.asarray(vector, dtype=float)
    axis = int(np.argmax(np.abs(v)))
    sign = "+" if v[axis] >= 0 else "-"

    names = ["L/R", "P/A", "S/I"]
    return f"{sign}{names[axis]}"


def nifti_audit(row):
    path = Path(str(row["ct_path"]))

    if not path.is_file():
        raise FileNotFoundError(f"NIfTI CT missing: {path}")

    img = nib.load(str(path))
    affine = np.asarray(img.affine, dtype=float)

    if len(img.shape) < 3:
        raise ValueError(f"Expected 3D NIfTI, got {img.shape}")

    zooms = img.header.get_zooms()[:3]
    axis_codes = nib.aff2axcodes(affine)

    directions = []
    for axis in range(3):
        vec = affine[:3, axis]
        norm = np.linalg.norm(vec)
        if norm == 0:
            raise ValueError("Invalid zero-length affine axis")
        directions.append(vec / norm)

    return {
        "source_type": "NIFTI",
        "source_path": str(path),
        "shape": str(tuple(img.shape[:3])),
        "axis_codes": "".join(axis_codes),
        "axis0_direction": vector_text(directions[0]),
        "axis1_direction": vector_text(directions[1]),
        "axis2_direction": vector_text(directions[2]),
        "axis0_patient_direction": classify_axis(directions[0]),
        "axis1_patient_direction": classify_axis(directions[1]),
        "axis2_patient_direction": classify_axis(directions[2]),
        "spacing_x": float(zooms[0]),
        "spacing_y": float(zooms[1]),
        "spacing_z": float(zooms[2]),
        "affine": json.dumps(affine.tolist()),
        "status": "PASS",
        "error": "",
    }


def dicom_audit(row):
    directory = Path(str(row["dicom_directory"]))

    if not directory.is_dir():
        raise FileNotFoundError(
            f"DICOM directory missing: {directory}"
        )

    datasets = []
    errors = 0

    for path in directory.iterdir():
        if not path.is_file():
            continue

        try:
            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=False
            )

            if (
                str(getattr(ds, "Modality", "")) == "CT"
                and hasattr(ds, "ImageOrientationPatient")
                and hasattr(ds, "ImagePositionPatient")
                and hasattr(ds, "PixelSpacing")
            ):
                datasets.append(ds)

        except Exception:
            errors += 1

    if not datasets:
        raise RuntimeError("No usable CT DICOM headers found")

    series = {
        str(ds.SeriesInstanceUID)
        for ds in datasets
    }

    if len(series) != 1:
        raise RuntimeError(
            f"Expected one CT series, found {len(series)}"
        )

    reference = datasets[0]

    orientation = np.asarray(
        reference.ImageOrientationPatient,
        dtype=float
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    normal = np.cross(row_direction, column_direction)
    normal /= np.linalg.norm(normal)

    positions = []

    for ds in datasets:
        current_orientation = np.asarray(
            ds.ImageOrientationPatient,
            dtype=float
        )

        if not np.allclose(
            current_orientation, orientation, atol=1e-4
        ):
            raise RuntimeError("Inconsistent DICOM orientations")

        if not np.allclose(
            np.asarray(ds.PixelSpacing, dtype=float),
            np.asarray(reference.PixelSpacing, dtype=float),
            atol=1e-4
        ):
            raise RuntimeError("Inconsistent DICOM pixel spacing")

        position = np.asarray(
            ds.ImagePositionPatient,
            dtype=float
        )

        positions.append(float(np.dot(position, normal)))

    positions = np.sort(np.asarray(positions))

    differences = np.diff(positions)

    if len(differences):
        if np.any(differences <= 0):
            raise RuntimeError("Duplicate projected slice positions")

        slice_spacing = float(np.median(differences))
        spacing_variation = float(
            np.max(np.abs(differences - slice_spacing))
        )
    else:
        slice_spacing = None
        spacing_variation = None

    pixel_spacing = np.asarray(
        reference.PixelSpacing,
        dtype=float
    )

    return {
        "source_type": "DICOM",
        "source_path": str(directory),
        "shape": (
            f"{len(datasets)},"
            f"{int(reference.Rows)},"
            f"{int(reference.Columns)}"
        ),
        "axis_codes": "DICOM patient coordinates",
        "axis0_direction": vector_text(normal),
        "axis1_direction": vector_text(column_direction),
        "axis2_direction": vector_text(row_direction),
        "axis0_patient_direction": classify_axis(normal),
        "axis1_patient_direction": classify_axis(column_direction),
        "axis2_patient_direction": classify_axis(row_direction),
        "spacing_x": float(pixel_spacing[1]),
        "spacing_y": float(pixel_spacing[0]),
        "spacing_z": slice_spacing,
        "affine": "",
        "orientation_patient": vector_text(orientation),
        "slice_normal": vector_text(normal),
        "slice_count": len(datasets),
        "header_read_errors": errors,
        "spacing_max_deviation_mm": spacing_variation,
        "status": "PASS",
        "error": "",
    }


def main():
    print("=" * 75)
    print("STEP 22B - SOURCE GEOMETRY AND ORIENTATION AUDIT")
    print("=" * 75)

    manifest = pd.read_csv(MANIFEST_PATH)

    primary = manifest[
        manifest["cohort"].isin(
            ["CPTAC-PDA", "TCIA-Pancreas-CT"]
        )
    ].copy()

    primary = primary.sort_values(
        ["cohort", "patient_id"]
    ).reset_index(drop=True)

    if len(primary) != 122:
        raise RuntimeError(
            f"Expected 122 primary patients, found {len(primary)}"
        )

    records = []

    for index, row in primary.iterrows():
        patient_id = str(row["patient_id"])
        cohort = str(row["cohort"])

        print(
            f"[{index + 1}/122] {patient_id} | {cohort}"
        )

        try:
            if cohort == "CPTAC-PDA":
                record = nifti_audit(row)

            elif cohort == "TCIA-Pancreas-CT":
                record = dicom_audit(row)

            else:
                raise ValueError(f"Unsupported cohort: {cohort}")

            record["patient_id"] = patient_id
            record["cohort"] = cohort
            record["label"] = int(row["label"])

        except Exception as exc:
            record = {
                "patient_id": patient_id,
                "cohort": cohort,
                "label": int(row["label"]),
                "status": "FAIL",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }

        records.append(record)

    df = pd.DataFrame(records)
    df.to_csv(CSV_PATH, index=False)

    passed = int((df["status"] == "PASS").sum())
    failed = int((df["status"] == "FAIL").sum())

    summary = {
        "step": "22B",
        "title": "Source Geometry and Orientation Audit",
        "total_patients": len(df),
        "passed": passed,
        "failed": failed,
        "cohort_counts": (
            df.groupby(["cohort", "status"])
            .size()
            .unstack(fill_value=0)
            .to_dict()
        ),
        "csv_path": str(CSV_PATH),
        "read_only": True,
        "interpretation_limitations": [
            "Header geometry does not prove image registration.",
            "DICOM and NIfTI axis conventions must be interpreted separately.",
            "This audit does not modify source images or patient bags.",
            "Matching orientation labels do not establish equivalent physical resolution.",
        ],
    }

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    with open(TXT_PATH, "w", encoding="utf-8") as f:
        f.write("STEP 22B - SOURCE GEOMETRY AUDIT\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total patients: {len(df)}\n")
        f.write(f"Passed: {passed}\n")
        f.write(f"Failed: {failed}\n\n")

        for cohort, group in df.groupby("cohort"):
            f.write(f"\n{cohort}\n")
            f.write("-" * 60 + "\n")
            f.write(
                f"Patients: {len(group)}; "
                f"PASS: {(group['status'] == 'PASS').sum()}; "
                f"FAIL: {(group['status'] == 'FAIL').sum()}\n"
            )

            if "axis_codes" in group.columns:
                f.write(
                    "Axis code distribution:\n"
                    + group["axis_codes"].value_counts().to_string()
                    + "\n"
                )

            for col in [
                "spacing_x", "spacing_y", "spacing_z"
            ]:
                if col in group.columns:
                    values = pd.to_numeric(
                        group[col], errors="coerce"
                    ).dropna()

                    if len(values):
                        f.write(
                            f"{col}: median={values.median():.5f}, "
                            f"min={values.min():.5f}, "
                            f"max={values.max():.5f}\n"
                        )

        f.write("\nNo source images or patient bags were modified.\n")

    print("\n" + "=" * 75)
    print("STEP 22B COMPLETED")
    print("=" * 75)
    print("Total:", len(df))
    print("Passed:", passed)
    print("Failed:", failed)
    print("\nOutputs:")
    print(TXT_PATH)
    print(JSON_PATH)
    print(CSV_PATH)


if __name__ == "__main__":
    main()
