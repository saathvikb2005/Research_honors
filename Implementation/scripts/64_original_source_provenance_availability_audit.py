
"""
SCRIPT 64 - ORIGINAL-SOURCE AVAILABILITY AND PROVENANCE AUDIT

Purpose
-------
Establish the availability of original source data for the
91-case PDAC segmentation resource:

    42 CPTAC-PDA
    49 MSD

This script:
1. Reads the preprocessing manifest.
2. Identifies CT NIfTI paths.
3. Checks for original DICOM directory fields.
4. Checks whether recorded DICOM directories exist.
5. Counts DICOM files in available source directories.
6. Inspects the 91-case metadata workbook.
7. Produces a case-level provenance availability report.
8. Records limitations where original DICOM data are unavailable.

No images or masks are modified.
No patient is excluded.
No image values are changed.
No conversion or normalization is performed.

Run from:
D:\\RESEARCH HONORS\\Implementation

Command:
python .\\scripts\\64_original_source_provenance_availability_audit.py
"""

from pathlib import Path
import re
import json
import warnings

import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR
    / "results"
    / "cohort_phase"
    / "script53_corrected"
    / "preprocessing_manifest.csv"
)

METADATA_PATH = (
    Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")
    / "Metadata.xlsx"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "preprocessing"
    / "script64_original_source_provenance_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# DICOM extensions to count.
DICOM_EXTENSIONS = {
    ".dcm",
    ".dicom"
}

# Additional filenames sometimes used for DICOM objects.
ALLOW_EXTENSIONLESS_DICOM = True


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def normalize_name(value):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def find_column(df, aliases, required=True):

    lookup = {
        normalize_name(col): col
        for col in df.columns
    }

    for alias in aliases:

        key = normalize_name(alias)

        if key in lookup:
            return lookup[key]

    if required:
        raise ValueError(
            f"Required column not found.\n"
            f"Aliases: {aliases}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def safe_path(value):

    if value is None or pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() in {
        "nan",
        "none",
        "null"
    }:
        return None

    return Path(value)


def is_nifti(path):

    if path is None:
        return False

    name = path.name.lower()

    return (
        name.endswith(".nii")
        or name.endswith(".nii.gz")
    )


def is_dicom_candidate(path):

    if not path.is_file():
        return False

    suffix = path.suffix.lower()

    if suffix in DICOM_EXTENSIONS:
        return True

    if (
        ALLOW_EXTENSIONLESS_DICOM
        and suffix == ""
    ):
        return True

    return False


def count_dicom_files(directory):

    """
    Count files with DICOM-like filenames.

    This is a filename-based inventory, not validation
    of DICOM contents.
    """

    if directory is None:
        return 0

    if not directory.exists():
        return 0

    if not directory.is_dir():
        return 0

    count = 0

    try:

        for path in directory.rglob("*"):

            if is_dicom_candidate(path):
                count += 1

    except (PermissionError, OSError) as exc:

        warnings.warn(
            f"Could not completely scan {directory}: {exc}"
        )

    return count


# ============================================================
# 3. METADATA WORKBOOK INSPECTION
# ============================================================

def inspect_metadata_workbook():

    records = []

    if not METADATA_PATH.exists():

        return {
            "exists": False,
            "sheet_records": records,
            "error": "Metadata workbook not found."
        }

    try:

        workbook = pd.ExcelFile(
            METADATA_PATH
        )

        for sheet_name in workbook.sheet_names:

            df = pd.read_excel(
                METADATA_PATH,
                sheet_name=sheet_name
            )

            records.append({
                "sheet_name": sheet_name,
                "row_count": len(df),
                "column_count": len(df.columns),
                "columns": json.dumps(
                    [str(col) for col in df.columns]
                ),
                "missing_cells": int(
                    df.isna().sum().sum()
                ),
                "duplicate_rows": int(
                    df.duplicated().sum()
                )
            })

        return {
            "exists": True,
            "sheet_records": records,
            "error": None
        }

    except Exception as exc:

        return {
            "exists": True,
            "sheet_records": records,
            "error": (
                f"{type(exc).__name__}: {exc}"
            )
        }


# ============================================================
# 4. PROCESS ONE CASE
# ============================================================

def process_case(row, columns):

    case_id = str(
        row[columns["case_id"]]
    ).strip()

    cohort = str(
        row[columns["cohort"]]
    ).strip()

    ct_path = safe_path(
        row[columns["ct_path"]]
    )

    dicom_path = None

    if columns["dicom_path"] is not None:

        dicom_path = safe_path(
            row[columns["dicom_path"]]
        )

    # --------------------------------------------------------
    # NIfTI availability
    # --------------------------------------------------------

    nifti_exists = (
        ct_path is not None
        and ct_path.exists()
        and ct_path.is_file()
    )

    nifti_valid_extension = (
        is_nifti(ct_path)
    )

    # --------------------------------------------------------
    # DICOM source availability
    # --------------------------------------------------------

    dicom_directory_recorded = (
        dicom_path is not None
    )

    dicom_directory_exists = (
        dicom_path is not None
        and dicom_path.exists()
        and dicom_path.is_dir()
    )

    dicom_file_count = 0

    if dicom_directory_exists:

        dicom_file_count = count_dicom_files(
            dicom_path
        )

    if not dicom_directory_recorded:

        dicom_status = "NOT_RECORDED"

    elif not dicom_directory_exists:

        dicom_status = "RECORDED_PATH_NOT_FOUND"

    elif dicom_file_count == 0:

        dicom_status = "DIRECTORY_EXISTS_NO_DICOM_CANDIDATES"

    else:

        dicom_status = "DICOM_CANDIDATES_FOUND"

    # --------------------------------------------------------
    # Overall availability classification
    # --------------------------------------------------------

    if not nifti_exists:

        availability_status = "NIFTI_MISSING"

    elif not nifti_valid_extension:

        availability_status = "NIFTI_PATH_EXTENSION_UNEXPECTED"

    elif dicom_status == "DICOM_CANDIDATES_FOUND":

        availability_status = (
            "NIFTI_AND_DICOM_SOURCE_AVAILABLE"
        )

    else:

        availability_status = (
            "NIFTI_AVAILABLE_DICOM_NOT_VERIFIED"
        )

    return {
        "case_id": case_id,
        "cohort": cohort,

        "ct_nifti_path": (
            str(ct_path)
            if ct_path is not None
            else None
        ),

        "nifti_exists": bool(nifti_exists),
        "nifti_extension_valid": bool(
            nifti_valid_extension
        ),

        "dicom_directory_recorded": bool(
            dicom_directory_recorded
        ),

        "dicom_directory": (
            str(dicom_path)
            if dicom_path is not None
            else None
        ),

        "dicom_directory_exists": bool(
            dicom_directory_exists
        ),

        "dicom_candidate_file_count": int(
            dicom_file_count
        ),

        "dicom_status": dicom_status,

        "availability_status": availability_status
    }


# ============================================================
# 5. MAIN
# ============================================================

def main():

    print("=" * 76)
    print(
        "SCRIPT 64 - ORIGINAL-SOURCE PROVENANCE AVAILABILITY AUDIT"
    )
    print("=" * 76)

    if not MANIFEST_PATH.exists():

        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    print(
        f"\nManifest rows: {len(manifest)}"
    )

    # --------------------------------------------------------
    # Resolve columns
    # --------------------------------------------------------

    columns = {

        "case_id": find_column(
            manifest,
            [
                "patient_id",
                "case_id",
                "subject_id",
                "PatientID"
            ]
        ),

        "cohort": find_column(
            manifest,
            [
                "cohort",
                "dataset",
                "source"
            ]
        ),

        "ct_path": find_column(
            manifest,
            [
                "ct_path",
                "image_path",
                "ct_nifti_path",
                "volume_path"
            ]
        ),

        "dicom_path": find_column(
            manifest,
            [
                "dicom_directory",
                "dicom_path",
                "source_dicom_directory",
                "original_dicom_path"
            ],
            required=False
        )
    }

    print("\nResolved columns:")

    for key, value in columns.items():

        print(
            f"  {key}: {value}"
        )

    if columns["dicom_path"] is None:

        print(
            "\nWARNING: No DICOM directory column "
            "was found in the manifest."
        )

    # --------------------------------------------------------
    # Select the 91-case NIfTI cohort
    # --------------------------------------------------------

    selected_rows = []

    for _, row in manifest.iterrows():

        path = safe_path(
            row[columns["ct_path"]]
        )

        cohort = str(
            row[columns["cohort"]]
        ).strip().upper()

        if (
            is_nifti(path)
            and cohort in {
                "CPTAC-PDA",
                "CPTAC_PDA",
                "MSD"
            }
        ):

            selected_rows.append(row)

    print(
        "\n91-case cohort records selected: "
        f"{len(selected_rows)}"
    )

    # --------------------------------------------------------
    # Process cases
    # --------------------------------------------------------

    case_records = []

    for index, row in enumerate(
        selected_rows,
        start=1
    ):

        case_id = str(
            row[columns["case_id"]]
        ).strip()

        print(
            f"[{index}/{len(selected_rows)}] "
            f"Checking {case_id}"
        )

        record = process_case(
            row,
            columns
        )

        case_records.append(record)

    case_df = pd.DataFrame(
        case_records
    )

    # --------------------------------------------------------
    # Save case-level report
    # --------------------------------------------------------

    case_output = (
        OUTPUT_DIR
        / "script64_case_provenance_availability.csv"
    )

    case_df.to_csv(
        case_output,
        index=False
    )

    # --------------------------------------------------------
    # Cohort-level summary
    # --------------------------------------------------------

    if not case_df.empty:

        cohort_summary = (
            case_df
            .groupby(
                "cohort",
                dropna=False
            )
            .agg(
                cases=("case_id", "count"),

                nifti_available=(
                    "nifti_exists",
                    "sum"
                ),

                dicom_directories_recorded=(
                    "dicom_directory_recorded",
                    "sum"
                ),

                dicom_directories_existing=(
                    "dicom_directory_exists",
                    "sum"
                ),

                cases_with_dicom_candidates=(
                    "dicom_candidate_file_count",
                    lambda x: int((x > 0).sum())
                ),

                total_dicom_candidates=(
                    "dicom_candidate_file_count",
                    "sum"
                )
            )
            .reset_index()
        )

    else:

        cohort_summary = pd.DataFrame()

    cohort_summary.to_csv(
        OUTPUT_DIR
        / "script64_cohort_availability_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Status summary
    # --------------------------------------------------------

    status_summary = (
        case_df
        .groupby(
            [
                "cohort",
                "availability_status"
            ],
            dropna=False
        )
        .size()
        .reset_index(
            name="case_count"
        )
    )

    status_summary.to_csv(
        OUTPUT_DIR
        / "script64_availability_status_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Metadata workbook inspection
    # --------------------------------------------------------

    metadata_result = (
        inspect_metadata_workbook()
    )

    metadata_df = pd.DataFrame(
        metadata_result["sheet_records"]
    )

    metadata_df.to_csv(
        OUTPUT_DIR
        / "script64_metadata_workbook_inventory.csv",
        index=False
    )

    with open(
        OUTPUT_DIR
        / "script64_metadata_workbook_status.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "metadata_path": str(METADATA_PATH),
                "exists": metadata_result["exists"],
                "error": metadata_result["error"],
                "sheets": metadata_result["sheet_records"]
            },
            file,
            indent=2
        )

    # --------------------------------------------------------
    # Audit report
    # --------------------------------------------------------

    total_cases = len(case_df)

    nifti_available = int(
        case_df["nifti_exists"].sum()
    )

    dicom_recorded = int(
        case_df["dicom_directory_recorded"].sum()
    )

    dicom_existing = int(
        case_df["dicom_directory_exists"].sum()
    )

    dicom_candidates_found = int(
        (
            case_df["dicom_candidate_file_count"] > 0
        ).sum()
    )

    report_path = (
        OUTPUT_DIR
        / "script64_audit_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SCRIPT 64 - ORIGINAL-SOURCE PROVENANCE "
            "AVAILABILITY AUDIT\n"
        )

        file.write("=" * 76 + "\n\n")

        file.write(
            f"Manifest: {MANIFEST_PATH}\n"
        )

        file.write(
            f"Metadata workbook: {METADATA_PATH}\n"
        )

        file.write(
            f"Output directory: {OUTPUT_DIR}\n\n"
        )

        file.write(
            f"91-case records selected: {total_cases}\n"
        )

        file.write(
            f"NIfTI files available: {nifti_available}\n"
        )

        file.write(
            f"DICOM directories recorded: {dicom_recorded}\n"
        )

        file.write(
            f"DICOM directories existing: {dicom_existing}\n"
        )

        file.write(
            f"Cases with DICOM filename candidates: "
            f"{dicom_candidates_found}\n\n"
        )

        file.write(
            "COHORT SUMMARY\n"
        )

        file.write("-" * 76 + "\n")

        if not cohort_summary.empty:

            file.write(
                cohort_summary.to_string(
                    index=False
                )
            )

        file.write(
            "\n\nMETADATA WORKBOOK\n"
        )

        file.write("-" * 76 + "\n")

        file.write(
            f"Exists: {metadata_result['exists']}\n"
        )

        file.write(
            f"Error: {metadata_result['error']}\n"
        )

        for sheet in metadata_result["sheet_records"]:

            file.write(
                f"\nSheet: {sheet['sheet_name']}\n"
            )

            file.write(
                f"Rows: {sheet['row_count']}\n"
            )

            file.write(
                f"Columns: {sheet['column_count']}\n"
            )

            file.write(
                f"Missing cells: {sheet['missing_cells']}\n"
            )

        file.write(
            "\n\nMETHOD AND LIMITATIONS\n"
        )

        file.write("-" * 76 + "\n")

        file.write(
            "1. DICOM availability is evaluated using paths "
            "explicitly recorded in the manifest.\n"
        )

        file.write(
            "2. DICOM candidate counts are filename-based "
            "and do not validate DICOM contents.\n"
        )

        file.write(
            "3. A missing DICOM path in the manifest does not "
            "prove that original DICOM data do not exist elsewhere.\n"
        )

        file.write(
            "4. Metadata workbook inspection establishes "
            "workbook structure, not clinical image provenance.\n"
        )

        file.write(
            "5. This script does not compare original DICOM "
            "pixel values with NIfTI values.\n"
        )

        file.write(
            "6. This script does not establish that NIfTI "
            "intensities are calibrated HU.\n"
        )

        file.write(
            "7. No images or masks were modified.\n"
        )

        file.write(
            "8. No patients were excluded.\n"
        )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("SCRIPT 64 COMPLETED")
    print("=" * 76)

    print(
        f"Cases inspected: {total_cases}"
    )

    print(
        f"NIfTI files available: {nifti_available}"
    )

    print(
        f"DICOM directories recorded: {dicom_recorded}"
    )

    print(
        f"DICOM directories existing: {dicom_existing}"
    )

    print(
        f"Cases with DICOM candidates: "
        f"{dicom_candidates_found}"
    )

    print(
        "\nCohort summary:"
    )

    print(
        cohort_summary.to_string(
            index=False
        )
    )

    print(
        "\nMetadata workbook:"
    )

    print(
        f"  Exists: {metadata_result['exists']}"
    )

    print(
        f"  Error: {metadata_result['error']}"
    )

    print(
        "\nOutput directory:"
    )

    print(OUTPUT_DIR)

    print("\nMain files:")
    print(
        "  script64_case_provenance_availability.csv"
    )
    print(
        "  script64_cohort_availability_summary.csv"
    )
    print(
        "  script64_availability_status_summary.csv"
    )
    print(
        "  script64_metadata_workbook_inventory.csv"
    )
    print(
        "  script64_metadata_workbook_status.json"
    )
    print(
        "  script64_audit_report.txt"
    )


if __name__ == "__main__":
    main()
