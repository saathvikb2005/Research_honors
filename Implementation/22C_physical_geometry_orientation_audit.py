
from pathlib import Path
import ast
import json
import re
import hashlib
import numpy as np
import pandas as pd

# ============================================================
# STEP 22C: PHYSICAL GEOMETRY AND ORIENTATION AUDIT
# READ-ONLY AUDIT - NO DATA OR CHECKPOINT MODIFICATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

GEOMETRY_CSV = (
    ROOT
    / "results"
    / "preprocessing"
    / "step22b_source_geometry_orientation_audit"
    / "step22b_patient_geometry.csv"
)

STEP6_SOURCE = ROOT / "06_prepare_primary_cohort.py"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "preprocessing"
    / "step22c_physical_geometry_orientation_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUTPUT_DIR / "step22c_audit_report.txt"
CSV_PATH = OUTPUT_DIR / "step22c_patient_physical_geometry.csv"
JSON_PATH = OUTPUT_DIR / "step22c_summary.json"

TARGET_SIZE = 224


def section(title):
    return "\n" + "=" * 75 + "\n" + title + "\n" + "=" * 75


def parse_shape(value):
    if pd.isna(value):
        return None

    nums = re.findall(r"\d+", str(value))
    if len(nums) < 3:
        return None

    return tuple(int(x) for x in nums[:3])


def parse_vector(value):
    if pd.isna(value):
        return None

    nums = re.findall(
        r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?",
        str(value)
    )

    if len(nums) != 3:
        return None

    return np.array([float(x) for x in nums], dtype=float)


def normalized(vector):
    if vector is None:
        return None

    norm = np.linalg.norm(vector)
    if norm == 0:
        return None

    return vector / norm


def direction_label(vector):
    if vector is None:
        return "UNKNOWN"

    axes = [
        ("R", "L"),
        ("A", "P"),
        ("S", "I")
    ]

    vector = normalized(vector)
    index = int(np.argmax(np.abs(vector)))

    return axes[index][0 if vector[index] > 0 else 1]


def source_fov(row):
    shape = parse_shape(row["shape"])

    if shape is None:
        return None, None

    sx = float(row["spacing_x"])
    sy = float(row["spacing_y"])

    if row["source_type"] == "NIFTI":
        # Original NIfTI array order: X, Y, Z
        nx = shape[0]
        ny = shape[1]

    elif row["source_type"] == "DICOM":
        # Stacked DICOM array order: Z, Y, X
        nx = shape[2]
        ny = shape[1]

    else:
        return None, None

    return nx * sx, ny * sy


def read_source_code():
    if not STEP6_SOURCE.exists():
        return None, None

    source = STEP6_SOURCE.read_text(
        encoding="utf-8",
        errors="replace"
    )

    digest = hashlib.sha256(
        STEP6_SOURCE.read_bytes()
    ).hexdigest()

    return source, digest


def find_context(source, patterns, radius=2):
    lines = source.splitlines()
    matches = []

    for i, line in enumerate(lines):
        if any(re.search(p, line, re.IGNORECASE) for p in patterns):
            start = max(0, i - radius)
            end = min(len(lines), i + radius + 1)

            matches.append({
                "line": i + 1,
                "text": "\n".join(
                    f"{j + 1}: {lines[j]}"
                    for j in range(start, end)
                )
            })

    return matches


def main():
    report = []

    report.append("STEP 22C - PHYSICAL GEOMETRY AND ORIENTATION AUDIT")
    report.append("READ-ONLY AUDIT")
    report.append("No source images, patient bags or checkpoints modified.")

    # --------------------------------------------------------
    # 1. Load Step 22B geometry data
    # --------------------------------------------------------

    report.append(section("1. STEP 22B GEOMETRY INPUT"))

    if not GEOMETRY_CSV.exists():
        raise FileNotFoundError(
            f"Step 22B CSV not found: {GEOMETRY_CSV}"
        )

    df = pd.read_csv(GEOMETRY_CSV)

    required = [
        "patient_id",
        "cohort",
        "source_type",
        "shape",
        "spacing_x",
        "spacing_y",
        "spacing_z",
        "axis0_direction",
        "axis1_direction",
        "axis2_direction",
        "status"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["patient_id"] = df["patient_id"].astype(str)

    report.append(f"Records loaded: {len(df)}")
    report.append(
        f"Unique patients: {df['patient_id'].nunique()}"
    )
    report.append(
        f"Source types: {df['source_type'].value_counts().to_dict()}"
    )

    # --------------------------------------------------------
    # 2. Calculate physical field of view
    # --------------------------------------------------------

    report.append(section("2. ORIGINAL PHYSICAL FIELD OF VIEW"))

    fov_x = []
    fov_y = []

    for _, row in df.iterrows():
        x, y = source_fov(row)
        fov_x.append(x)
        fov_y.append(y)

    df["original_fov_x_mm"] = fov_x
    df["original_fov_y_mm"] = fov_y

    df["effective_pixel_spacing_x_after_resize_mm"] = (
        df["original_fov_x_mm"] / TARGET_SIZE
    )

    df["effective_pixel_spacing_y_after_resize_mm"] = (
        df["original_fov_y_mm"] / TARGET_SIZE
    )

    for source_type, group in df.groupby("source_type"):
        report.append(f"\n{source_type}")
        report.append(f"Patients: {len(group)}")

        for col in ["original_fov_x_mm", "original_fov_y_mm"]:
            values = group[col].dropna()

            if len(values):
                report.append(
                    f"{col}: "
                    f"median={values.median():.3f} mm, "
                    f"min={values.min():.3f} mm, "
                    f"max={values.max():.3f} mm"
                )

        for col in [
            "effective_pixel_spacing_x_after_resize_mm",
            "effective_pixel_spacing_y_after_resize_mm"
        ]:
            values = group[col].dropna()

            if len(values):
                report.append(
                    f"{col}: "
                    f"median={values.median():.4f} mm"
                )

    # --------------------------------------------------------
    # 3. Compare source axis directions
    # --------------------------------------------------------

    report.append(section("3. SOURCE ARRAY AXIS DIRECTIONS"))

    for axis in range(3):
        col = f"axis{axis}_direction"

        df[f"axis{axis}_direction_label"] = df[col].apply(
            lambda x: direction_label(parse_vector(x))
        )

    for source_type, group in df.groupby("source_type"):
        report.append(f"\n{source_type}")

        for axis in range(3):
            col = f"axis{axis}_direction_label"
            report.append(
                f"Axis {axis}: {group[col].value_counts().to_dict()}"
            )

    # Expected array directions after the NIfTI pathway:
    # nib.as_closest_canonical() -> RAS
    # transpose(2,1,0) -> Z,Y,X
    #
    # Expected: +S, +A, +R
    #
    # DICOM pathway is inspected separately. The DICOM
    # orientation is not assumed to have been transformed.

    expected_nifti = ["S", "A", "R"]

    nifti = df[df["source_type"] == "NIFTI"].copy()
    dicom = df[df["source_type"] == "DICOM"].copy()

    nifti_mismatch = 0

    for _, row in nifti.iterrows():
        actual = [
            row["axis0_direction_label"],
            row["axis1_direction_label"],
            row["axis2_direction_label"]
        ]

        if actual != expected_nifti:
            nifti_mismatch += 1

    report.append(
        "\nNIfTI source arrays not matching expected post-RAS "
        f"Z,Y,X direction labels: {nifti_mismatch}"
    )

    report.append(
        "NOTE: These are ORIGINAL source directions, not "
        "measured post-preprocessing directions."
    )

    # --------------------------------------------------------
    # 4. Inspect Step 6 implementation
    # --------------------------------------------------------

    report.append(section("4. STEP 6 IMPLEMENTATION INSPECTION"))

    source, source_hash = read_source_code()

    if source is None:
        report.append("STEP 6 SOURCE NOT FOUND.")
        source = ""

    else:
        report.append(f"Source: {STEP6_SOURCE}")
        report.append(f"SHA256: {source_hash}")

    checks = {
        "NIfTI canonical RAS":
            r"as_closest_canonical",

        "NIfTI mask spatial resampling":
            r"resample_from_to",

        "DICOM orientation reading":
            r"ImageOrientationPatient",

        "DICOM position reading":
            r"ImagePositionPatient",

        "DICOM slice normal calculation":
            r"cross",

        "DICOM projected slice sorting":
            r"dot|projected",

        "DICOM RescaleSlope":
            r"RescaleSlope",

        "DICOM RescaleIntercept":
            r"RescaleIntercept",

        "Intensity clipping":
            r"np\.clip",

        "Target image resizing":
            r"TARGET_SIZE",

        "Pancreas-mask-guided selection":
            r"pancreas.*mask|mask.*pancreas"
    }

    for name, pattern in checks.items():
        found = bool(re.search(pattern, source, re.IGNORECASE))
        report.append(
            f"{name}: {'FOUND' if found else 'NOT FOUND'}"
        )

    # Look for explicit DICOM axis flipping or reorientation.
    reorientation_patterns = [
        r"flipud",
        r"fliplr",
        r"np\.flip",
        r"transpose",
        r"rot90",
        r"reorient",
        r"orientation.*transform"
    ]

    reorientation_matches = find_context(
        source,
        reorientation_patterns,
        radius=1
    )

    report.append(
        "\nPotential DICOM flip/reorientation code references:"
    )

    if reorientation_matches:
        for item in reorientation_matches:
            report.append(
                f"\nLine {item['line']}:\n{item['text']}"
            )
    else:
        report.append("No matching code patterns found.")

    # --------------------------------------------------------
    # 5. Audit existing patient bags
    # --------------------------------------------------------

    report.append(section("5. EXISTING PATIENT BAG AUDIT"))

    BAG_DIR = (
        ROOT
        / "results"
        / "model_development"
        / "step06_primary_cohort_v2"
        / "patient_bags"
    )

    bag_records = []
    bag_errors = []

    if not BAG_DIR.exists():
        report.append(f"Bag directory not found: {BAG_DIR}")

    else:
        files = list(BAG_DIR.glob("*.npz"))

        report.append(f"NPZ files found: {len(files)}")

        for path in files:
            try:
                with np.load(path, allow_pickle=True) as data:
                    images = data["images"]

                    patient_id = str(
                        data["patient_id"].item()
                        if data["patient_id"].shape == ()
                        else data["patient_id"]
                    )

                    bag_records.append({
                        "file": path.name,
                        "patient_id": patient_id,
                        "images_shape": str(images.shape),
                        "slice_count": int(images.shape[0]),
                        "height": int(images.shape[-2]),
                        "width": int(images.shape[-1]),
                        "dtype": str(images.dtype)
                    })

            except Exception as exc:
                bag_errors.append({
                    "file": path.name,
                    "error": str(exc)
                })

    bag_df = pd.DataFrame(bag_records)

    report.append(f"Readable bags: {len(bag_records)}")
    report.append(f"Bag errors: {len(bag_errors)}")

    if len(bag_df):
        report.append(
            f"Spatial dimensions: "
            f"{bag_df['height'].value_counts().to_dict()} x "
            f"{bag_df['width'].value_counts().to_dict()}"
        )

        report.append(
            f"Unique bag patient IDs: "
            f"{bag_df['patient_id'].nunique()}"
        )

    # --------------------------------------------------------
    # 6. Geometry interpretation
    # --------------------------------------------------------

    report.append(section("6. INTERPRETATION"))

    report.append(
        "A. Resizing to 224x224 does not guarantee equal "
        "physical field of view."
    )

    report.append(
        "B. Different source pixel spacing and image dimensions "
        "can produce different physical fields of view."
    )

    report.append(
        "C. NIfTI RAS canonicalization and DICOM native "
        "orientation must be compared at the actual array level."
    )

    report.append(
        "D. Source header directions alone do not prove that "
        "the final model inputs are misoriented."
    )

    report.append(
        "E. This script does not inspect pixel-level anatomical "
        "landmarks or validate CT-mask alignment."
    )

    report.append(
        "F. No geometry correction or model retraining is "
        "performed in this step."
    )

    # --------------------------------------------------------
    # 7. Final status
    # --------------------------------------------------------

    report.append(section("7. FINAL STATUS"))

    report.append(
        "STEP 22C STATUS: IMPLEMENTATION AND GEOMETRY "
        "CHARACTERIZATION COMPLETED"
    )

    report.append(
        "Physical equivalence of the two cohorts: "
        "NOT ESTABLISHED BY THIS AUDIT"
    )

    report.append(
        "Post-preprocessing anatomical orientation equivalence: "
        "NOT ESTABLISHED BY THIS AUDIT"
    )

    report.append(
        "Source images modified: NO"
    )

    report.append(
        "Patient bags modified: NO"
    )

    report.append(
        "Model checkpoints modified: NO"
    )

    # --------------------------------------------------------
    # 8. Save outputs
    # --------------------------------------------------------

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    df.to_csv(CSV_PATH, index=False)

    summary = {
        "step": "22C",
        "total_geometry_records": int(len(df)),
        "unique_patients": int(df["patient_id"].nunique()),
        "nifti_patients": int(len(nifti)),
        "dicom_patients": int(len(dicom)),
        "nifti_original_direction_mismatch_count": int(
            nifti_mismatch
        ),
        "bag_count": int(len(bag_records)),
        "bag_error_count": int(len(bag_errors)),
        "source_code_sha256": source_hash,
        "target_size": TARGET_SIZE,
        "physical_equivalence_established": False,
        "post_preprocessing_orientation_equivalence_established": False,
        "data_modified": False
    }

    JSON_PATH.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("STEP 22C COMPLETED")
    print("=" * 70)

    print(f"Geometry records: {len(df)}")
    print(f"Unique patients: {df['patient_id'].nunique()}")
    print(f"NIfTI patients: {len(nifti)}")
    print(f"DICOM patients: {len(dicom)}")
    print(f"NIfTI direction mismatches: {nifti_mismatch}")
    print(f"Readable patient bags: {len(bag_records)}")
    print(f"Bag errors: {len(bag_errors)}")

    print("\nOUTPUTS:")
    print(REPORT_PATH)
    print(CSV_PATH)
    print(JSON_PATH)

    print("\nNo source images, bags or checkpoints were modified.")


if __name__ == "__main__":
    main()
