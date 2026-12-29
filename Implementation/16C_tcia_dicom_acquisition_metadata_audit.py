
from pathlib import Path
from collections import Counter
import json
import warnings

import pandas as pd
import pydicom


# ============================================================
# STEP 16C: TCIA DICOM ACQUISITION METADATA AUDIT
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "results" / "cohort_phase" / "script44"
    / "image_properties_case_report.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "cohort_phase"
    / "step16c_tcia_dicom_metadata_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COHORT = "TCIA-Pancreas-CT"

# DICOM fields to inspect.
TAGS = {
    "Modality": "Modality",
    "Manufacturer": "Manufacturer",
    "ManufacturerModelName": "ManufacturerModelName",
    "StationName": "StationName",
    "KVP": "KVP",
    "SliceThickness": "SliceThickness",
    "SpacingBetweenSlices": "SpacingBetweenSlices",
    "ConvolutionKernel": "ConvolutionKernel",
    "PixelSpacing": "PixelSpacing",
    "ImageOrientationPatient": "ImageOrientationPatient",
    "ImagePositionPatient": "ImagePositionPatient",
    "RescaleSlope": "RescaleSlope",
    "RescaleIntercept": "RescaleIntercept",
    "ContrastBolusAgent": "ContrastBolusAgent",
    "ContrastBolusVolume": "ContrastBolusVolume",
    "ContrastBolusStartTime": "ContrastBolusStartTime",
    "Rows": "Rows",
    "Columns": "Columns",
    "ImageType": "ImageType",
    "SeriesDescription": "SeriesDescription",
    "ProtocolName": "ProtocolName",
    "SeriesInstanceUID": "SeriesInstanceUID",
    "AcquisitionNumber": "AcquisitionNumber",
    "ImageType": "ImageType",
    "SOPClassUID": "SOPClassUID",
    "TransferSyntaxUID": "TransferSyntaxUID",
}

# Exclude ImagePositionPatient from the case-level
# unique-value string summary because it changes per slice.
POSITION_FIELD = "ImagePositionPatient"


def normalize_value(value):
    """Convert a DICOM value to a stable text representation."""

    if value is None:
        return ""

    if isinstance(value, (list, tuple)):
        return "\\".join(str(x) for x in value)

    return str(value).strip()


def get_value(dataset, keyword):
    try:
        return normalize_value(
            getattr(dataset, keyword, None)
        )
    except Exception:
        return ""


def shorten(values, limit=500):
    """Keep unique metadata values readable in CSV."""

    text = " | ".join(sorted(values))

    if len(text) > limit:
        return text[:limit] + " ... [TRUNCATED]"

    return text


# ============================================================
# 1. LOAD TCIA CASES
# ============================================================

print("\n" + "=" * 75)
print("STEP 16C: TCIA DICOM ACQUISITION METADATA AUDIT")
print("=" * 75)

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

cases = pd.read_csv(INPUT_FILE)

cases = cases[
    (cases["cohort"] == TARGET_COHORT)
    & (cases["status"] == "PASS")
].copy()

cases = cases.drop_duplicates(
    subset=["patient_id"]
)

print("TCIA cases:", len(cases))

if len(cases) != 80:
    warnings.warn(
        f"Expected 80 TCIA cases; found {len(cases)}."
    )


# ============================================================
# 2. VALIDATE DICOM DIRECTORIES
# ============================================================

valid_cases = []
directory_errors = []

for _, case in cases.iterrows():

    directory_value = case.get("dicom_directory", "")

    if pd.isna(directory_value) or not str(directory_value).strip():
        directory_errors.append({
            "patient_id": case["patient_id"],
            "error": "Missing dicom_directory"
        })
        continue

    directory = Path(str(directory_value))

    if not directory.exists():
        directory_errors.append({
            "patient_id": case["patient_id"],
            "error": f"Directory does not exist: {directory}"
        })
        continue

    valid_cases.append((case, directory))


print("Valid DICOM directories:", len(valid_cases))
print("Directory errors:", len(directory_errors))


# ============================================================
# 3. READ DICOM HEADERS
# ============================================================

raw_records = []
case_summaries = []
read_errors = []

total_files = 0
ct_files = 0
non_ct_files = 0

for case_index, (case, directory) in enumerate(
    valid_cases, start=1
):

    patient_id = str(case["patient_id"])

    print(
        f"\n[{case_index}/{len(valid_cases)}] "
        f"Inspecting {patient_id}"
    )

    patient_values = {
        field: set()
        for field in TAGS
    }

    patient_file_count = 0
    patient_ct_count = 0
    patient_non_ct_count = 0
    patient_errors = 0

    files = [
        p for p in directory.rglob("*")
        if p.is_file()
    ]

    for file_path in files:

        total_files += 1

        try:

            ds = pydicom.dcmread(
                str(file_path),
                stop_before_pixels=True,
                force=False
            )

            modality = get_value(ds, "Modality")

            if modality != "CT":
                non_ct_files += 1
                patient_non_ct_count += 1
                continue

            patient_file_count += 1
            patient_ct_count += 1
            ct_files += 1

            record = {
                "patient_id": patient_id,
                "file_name": file_path.name,
                "relative_path": str(
                    file_path.relative_to(directory)
                ),
            }

            for field, keyword in TAGS.items():

                value = get_value(ds, keyword)

                record[field] = value

                if value:
                    patient_values[field].add(value)

            raw_records.append(record)

        except Exception as exc:

            patient_errors += 1

            read_errors.append({

                "patient_id": patient_id,
                "file_name": file_path.name,
                "error_type": type(exc).__name__,
                "error": str(exc)[:300],

            })

    # --------------------------------------------------------
    # Patient-level metadata summary
    # --------------------------------------------------------

    summary = {

        "patient_id": patient_id,

        "dicom_directory": str(directory),

        "total_files_found": len(files),

        "ct_header_count": patient_ct_count,

        "non_ct_count": patient_non_ct_count,

        "header_read_errors": patient_errors,

    }

    for field in TAGS:

        values = patient_values[field]

        summary[f"{field}_unique_count"] = len(values)

        summary[f"{field}_values"] = shorten(values)

        summary[f"{field}_available"] = bool(values)

    # Count position variation separately.
    summary["ImagePositionPatient_unique_count"] = len(
        patient_values[POSITION_FIELD]
    )

    case_summaries.append(summary)

    print(
        f"CT headers: {patient_ct_count} | "
        f"Non-CT: {patient_non_ct_count} | "
        f"Errors: {patient_errors}"
    )


# ============================================================
# 4. BUILD DATAFRAMES
# ============================================================

raw_df = pd.DataFrame(raw_records)

summary_df = pd.DataFrame(case_summaries)

errors_df = pd.DataFrame(read_errors)

directory_errors_df = pd.DataFrame(directory_errors)


# ============================================================
# 5. SAVE RAW HEADER RECORDS
# ============================================================

raw_path = OUTPUT_DIR / "tcia_dicom_raw_header_metadata.csv"

raw_df.to_csv(
    raw_path,
    index=False
)


# ============================================================
# 6. SAVE PATIENT-LEVEL SUMMARY
# ============================================================

summary_path = (
    OUTPUT_DIR / "tcia_patient_metadata_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# 7. METADATA AVAILABILITY REPORT
# ============================================================

availability_rows = []

for field in TAGS:

    available_cases = int(
        summary_df[
            f"{field}_available"
        ].sum()
    ) if len(summary_df) else 0

    availability_rows.append({

        "metadata_field": field,

        "patients_with_metadata": available_cases,

        "total_patients": len(summary_df),

        "availability_percent": (
            100 * available_cases / len(summary_df)
            if len(summary_df) else 0
        ),

    })


availability_df = pd.DataFrame(availability_rows)

availability_df.to_csv(
    OUTPUT_DIR / "metadata_availability.csv",
    index=False
)


# ============================================================
# 8. FIELD VARIATION REPORT
# ============================================================

variation_rows = []

for field in TAGS:

    column = f"{field}_unique_count"

    if column not in summary_df.columns:
        continue

    variation_rows.append({

        "metadata_field": field,

        "patients_with_values": int(
            summary_df[f"{field}_available"].sum()
        ),

        "patients_with_multiple_values": int(
            (summary_df[column] > 1).sum()
        ),

        "maximum_unique_values_per_patient": int(
            summary_df[column].max()
        ) if len(summary_df) else 0,

    })


variation_df = pd.DataFrame(variation_rows)

variation_df.to_csv(
    OUTPUT_DIR / "metadata_within_patient_variation.csv",
    index=False
)


# ============================================================
# 9. ERROR REPORTS
# ============================================================

errors_df.to_csv(
    OUTPUT_DIR / "dicom_header_read_errors.csv",
    index=False
)

directory_errors_df.to_csv(
    OUTPUT_DIR / "directory_validation_errors.csv",
    index=False
)


# ============================================================
# 10. SUMMARY
# ============================================================

summary = {

    "step": "16C",

    "cohort": TARGET_COHORT,

    "patients_expected": int(len(cases)),

    "patients_with_valid_directories": int(
        len(valid_cases)
    ),

    "total_files_found": int(total_files),

    "ct_headers_read": int(ct_files),

    "non_ct_files_skipped": int(non_ct_files),

    "header_read_errors": int(len(read_errors)),

    "directory_errors": int(len(directory_errors)),

    "metadata_fields": list(TAGS.keys()),

    "output_directory": str(OUTPUT_DIR),

    "important_limitations": [

        "Header presence does not prove acquisition equivalence.",

        "Missing DICOM attributes must not be interpreted "
        "as absence of a scanner or acquisition property.",

        "Contrast phase cannot always be inferred from "
        "ContrastBolusAgent alone.",

        "DICOM metadata describe TCIA only in this step.",

        "No model predictions or checkpoints are modified.",

    ],

}

with open(
    OUTPUT_DIR / "step16c_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# 11. PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)
print("STEP 16C COMPLETED")
print("=" * 75)

print("\nOverall counts:")

print(json.dumps(summary, indent=4))

print("\nMetadata availability:")

print(
    availability_df.to_string(index=False)
)

print("\nWithin-patient variation:")

print(
    variation_df.to_string(index=False)
)

print("\nOutput files:")

for file in sorted(OUTPUT_DIR.iterdir()):

    print(
        f"{file.name:45s} "
        f"{file.stat().st_size:,} bytes"
    )

print("\nSTEP 16C: PASS")
