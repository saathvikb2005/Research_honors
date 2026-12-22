
"""
SCRIPT 65 - METADATA AND PATIENT-ID PROVENANCE RECONCILIATION

Purpose
-------
Inspect the PDAC-91 metadata workbook and reconcile its records
with the 91-case preprocessing manifest.

No source images or masks are modified.
No patient is excluded.
No metadata is overwritten.
"""

from pathlib import Path
import re
import json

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
    / "script65_metadata_patient_provenance_reconciliation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPERS
# ============================================================

def normalize_name(value):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def normalize_id(value):

    if pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() in {
        "nan", "none", "null"
    }:
        return None

    return value.upper()


def find_column(df, aliases):

    lookup = {
        normalize_name(col): col
        for col in df.columns
    }

    for alias in aliases:

        key = normalize_name(alias)

        if key in lookup:
            return lookup[key]

    return None


# ============================================================
# 3. LOAD INPUTS
# ============================================================

def main():

    print("=" * 76)
    print("SCRIPT 65 - METADATA AND PATIENT-ID RECONCILIATION")
    print("=" * 76)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata workbook not found: {METADATA_PATH}"
        )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype=str
    )

    metadata = pd.read_excel(
        METADATA_PATH,
        sheet_name=0,
        dtype=str
    )

    print(f"\nManifest records: {len(manifest)}")
    print(f"Metadata records: {len(metadata)}")

    print("\nMetadata columns:")

    for column in metadata.columns:
        print(f"  - {column}")

    # ========================================================
    # 4. IDENTIFY PATIENT-ID COLUMNS
    # ========================================================

    manifest_id_col = find_column(
        manifest,
        [
            "patient_id",
            "case_id",
            "subject_id",
            "PatientID"
        ]
    )

    metadata_id_col = find_column(
        metadata,
        [
            "patient_id",
            "case_id",
            "subject_id",
            "patient",
            "case",
            "participant_id",
            "PatientID",
            "id"
        ]
    )

    if manifest_id_col is None:
        raise ValueError(
            "Could not identify patient ID in manifest."
        )

    if metadata_id_col is None:

        # Fall back to columns with ID-like names.
        candidates = [
            col for col in metadata.columns
            if "id" in normalize_name(col)
            or "patient" in normalize_name(col)
            or "case" in normalize_name(col)
        ]

        if len(candidates) == 1:
            metadata_id_col = candidates[0]

        else:
            raise ValueError(
                "Could not confidently identify the metadata "
                "patient-ID column. Inspect the printed columns."
            )

    print("\nResolved ID columns:")
    print(f"  Manifest: {manifest_id_col}")
    print(f"  Metadata: {metadata_id_col}")

    # ========================================================
    # 5. NORMALIZE AND COMPARE IDS
    # ========================================================

    manifest_ids = (
        manifest[manifest_id_col]
        .map(normalize_id)
    )

    metadata_ids = (
        metadata[metadata_id_col]
        .map(normalize_id)
    )

    manifest_id_set = set(
        manifest_ids.dropna()
    )

    metadata_id_set = set(
        metadata_ids.dropna()
    )

    matched_ids = (
        manifest_id_set
        & metadata_id_set
    )

    manifest_only = (
        manifest_id_set
        - metadata_id_set
    )

    metadata_only = (
        metadata_id_set
        - manifest_id_set
    )

    manifest_duplicates = (
        manifest_ids[
            manifest_ids.duplicated(keep=False)
        ]
        .dropna()
        .unique()
        .tolist()
    )

    metadata_duplicates = (
        metadata_ids[
            metadata_ids.duplicated(keep=False)
        ]
        .dropna()
        .unique()
        .tolist()
    )

    print("\nID reconciliation:")
    print(f"  Unique manifest IDs: {len(manifest_id_set)}")
    print(f"  Unique metadata IDs: {len(metadata_id_set)}")
    print(f"  Matched IDs: {len(matched_ids)}")
    print(f"  Manifest-only IDs: {len(manifest_only)}")
    print(f"  Metadata-only IDs: {len(metadata_only)}")
    print(f"  Manifest duplicate IDs: {len(manifest_duplicates)}")
    print(f"  Metadata duplicate IDs: {len(metadata_duplicates)}")

    # ========================================================
    # 6. BUILD RECORD-LEVEL RECONCILIATION
    # ========================================================

    manifest_lookup = {}

    for _, row in manifest.iterrows():

        case_id = normalize_id(
            row[manifest_id_col]
        )

        if case_id is not None:
            manifest_lookup.setdefault(
                case_id, []
            ).append(row.to_dict())

    reconciliation_records = []

    for _, row in metadata.iterrows():

        case_id = normalize_id(
            row[metadata_id_col]
        )

        matching_manifest = (
            manifest_lookup.get(case_id, [])
            if case_id is not None
            else []
        )

        if case_id is None:
            status = "MISSING_METADATA_ID"
        elif len(matching_manifest) == 0:
            status = "METADATA_ONLY"
        elif len(matching_manifest) > 1:
            status = "MULTIPLE_MANIFEST_MATCHES"
        else:
            status = "MATCHED"

        reconciliation_records.append({
            "metadata_patient_id": case_id,
            "reconciliation_status": status,
            "manifest_match_count": len(matching_manifest)
        })

    reconciliation_df = pd.DataFrame(
        reconciliation_records
    )

    reconciliation_df.to_csv(
        OUTPUT_DIR
        / "script65_metadata_id_reconciliation.csv",
        index=False
    )

    # ========================================================
    # 7. IDENTIFY PROVENANCE-RELATED COLUMNS
    # ========================================================

    provenance_keywords = [
        "source",
        "dataset",
        "collection",
        "study",
        "series",
        "scanner",
        "manufacturer",
        "model",
        "modality",
        "dicom",
        "acquisition",
        "contrast",
        "phase",
        "institution",
        "site",
        "protocol",
        "accession",
        "doi",
        "url",
        "image",
        "volume"
    ]

    provenance_columns = []

    for column in metadata.columns:

        normalized = normalize_name(column)

        if any(
            keyword in normalized
            for keyword in provenance_keywords
        ):
            provenance_columns.append(column)

    print("\nPotential provenance-related columns:")

    if provenance_columns:

        for column in provenance_columns:
            print(f"  - {column}")

    else:
        print("  No obvious provenance-related columns found.")

    # ========================================================
    # 8. COLUMN INVENTORY AND SAMPLE VALUES
    # ========================================================

    column_records = []

    for column in metadata.columns:

        series = metadata[column]

        non_missing = series.dropna()

        column_records.append({
            "column": str(column),
            "data_type": str(series.dtype),
            "total_rows": len(series),
            "non_missing": len(non_missing),
            "missing": int(series.isna().sum()),
            "unique_values": int(
                series.nunique(dropna=True)
            ),
            "sample_values": json.dumps(
                non_missing.head(5).tolist(),
                default=str
            ),
            "potential_provenance_field": (
                column in provenance_columns
            )
        })

    pd.DataFrame(
        column_records
    ).to_csv(
        OUTPUT_DIR
        / "script65_metadata_column_inventory.csv",
        index=False
    )

    # ========================================================
    # 9. EXPORT UNMATCHED IDS
    # ========================================================

    pd.DataFrame({
        "manifest_only_id": sorted(
            manifest_only
        )
    }).to_csv(
        OUTPUT_DIR
        / "script65_manifest_only_ids.csv",
        index=False
    )

    pd.DataFrame({
        "metadata_only_id": sorted(
            metadata_only
        )
    }).to_csv(
        OUTPUT_DIR
        / "script65_metadata_only_ids.csv",
        index=False
    )

    # ========================================================
    # 10. EXPORT METADATA SNAPSHOT
    # ========================================================

    metadata.to_csv(
        OUTPUT_DIR
        / "script65_metadata_snapshot.csv",
        index=False
    )

    # ========================================================
    # 11. SUMMARY REPORT
    # ========================================================

    summary = {
        "manifest_records": len(manifest),
        "metadata_records": len(metadata),
        "manifest_unique_ids": len(manifest_id_set),
        "metadata_unique_ids": len(metadata_id_set),
        "matched_ids": len(matched_ids),
        "manifest_only_ids": len(manifest_only),
        "metadata_only_ids": len(metadata_only),
        "manifest_duplicate_ids": manifest_duplicates,
        "metadata_duplicate_ids": metadata_duplicates,
        "manifest_id_column": manifest_id_col,
        "metadata_id_column": metadata_id_col,
        "provenance_columns": provenance_columns,
        "metadata_columns": [
            str(col) for col in metadata.columns
        ]
    }

    with open(
        OUTPUT_DIR / "script65_reconciliation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            default=str
        )

    with open(
        OUTPUT_DIR / "script65_audit_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SCRIPT 65 - METADATA AND PATIENT-ID "
            "PROVENANCE RECONCILIATION\n"
        )

        file.write("=" * 76 + "\n\n")

        file.write(
            f"Manifest records: {len(manifest)}\n"
        )

        file.write(
            f"Metadata records: {len(metadata)}\n"
        )

        file.write(
            f"Manifest unique IDs: {len(manifest_id_set)}\n"
        )

        file.write(
            f"Metadata unique IDs: {len(metadata_id_set)}\n"
        )

        file.write(
            f"Matched IDs: {len(matched_ids)}\n"
        )

        file.write(
            f"Manifest-only IDs: {len(manifest_only)}\n"
        )

        file.write(
            f"Metadata-only IDs: {len(metadata_only)}\n"
        )

        file.write(
            f"Manifest duplicate IDs: "
            f"{len(manifest_duplicates)}\n"
        )

        file.write(
            f"Metadata duplicate IDs: "
            f"{len(metadata_duplicates)}\n\n"
        )

        file.write("METADATA COLUMNS\n")
        file.write("-" * 76 + "\n")

        for column in metadata.columns:
            file.write(f"{column}\n")

        file.write("\nPROVENANCE-RELATED COLUMNS\n")
        file.write("-" * 76 + "\n")

        for column in provenance_columns:
            file.write(f"{column}\n")

        file.write("\nLIMITATIONS\n")
        file.write("-" * 76 + "\n")

        file.write(
            "1. Matching patient identifiers establish record "
            "correspondence, not original image provenance.\n"
        )

        file.write(
            "2. Metadata fields must be interpreted according "
            "to their definitions and source documentation.\n"
        )

        file.write(
            "3. No original DICOM-to-NIfTI pixel comparison "
            "is performed by this script.\n"
        )

        file.write(
            "4. No images, masks, or metadata source files "
            "are modified.\n"
        )

    # ========================================================
    # 12. CONSOLE SUMMARY
    # ========================================================

    print("\n" + "=" * 76)
    print("SCRIPT 65 COMPLETED")
    print("=" * 76)

    print(f"Matched IDs: {len(matched_ids)}")
    print(f"Manifest-only IDs: {len(manifest_only)}")
    print(f"Metadata-only IDs: {len(metadata_only)}")

    print("\nMetadata column inventory:")

    print(
        pd.DataFrame(column_records)[
            [
                "column",
                "non_missing",
                "unique_values",
                "potential_provenance_field"
            ]
        ].to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
