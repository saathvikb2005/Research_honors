from pathlib import Path
import json
import os
from datetime import datetime

import pandas as pd


# ============================================================
# SCRIPT 53 - CORRECTED PREPROCESSING READINESS AUDIT
# ============================================================

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results" / "cohort_phase"

INPUT_MANIFEST = (
    RESULTS / "script43" / "integrated_cohort_manifest_v2.csv"
)

TCIA_MAPPING = (
    RESULTS / "script43" / "tcia_annotation_mapping_audit.csv"
)

FOLD_ASSIGNMENTS = (
    RESULTS / "primary_5fold_assignments.csv"
)

QC_REGISTER = (
    RESULTS / "script50" / "script50_final_91_case_qc.csv"
)

REVIEW_SHORTLIST = (
    RESULTS / "script51" / "script51_manual_review_shortlist.csv"
)

OUT = RESULTS / "script53_corrected"
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_COHORTS = {
    "CPTAC-PDA": 42,
    "MSD": 49,
    "TCIA-Pancreas-CT": 80,
}

PRIMARY_COHORTS = ["CPTAC-PDA", "TCIA-Pancreas-CT"]
EXTERNAL_COHORTS = ["MSD"]


# ============================================================
# HELPERS
# ============================================================

checks = []
missing_records = []


def add_check(name, observed, expected, passed, details=""):
    checks.append({
        "check": name,
        "observed": observed,
        "expected": expected,
        "status": "PASS" if passed else "FAIL",
        "details": details,
    })


def normalized_path(value):
    if pd.isna(value) or not str(value).strip():
        return ""

    return os.path.normcase(
        os.path.normpath(str(value).strip())
    )


def file_exists(value):
    if pd.isna(value) or not str(value).strip():
        return False

    return Path(str(value)).is_file()


def directory_exists(value):
    if pd.isna(value) or not str(value).strip():
        return False

    return Path(str(value)).is_dir()


def parse_dicom_files(value):
    if pd.isna(value) or not str(value).strip():
        return []

    return [
        item.strip()
        for item in str(value).split(";")
        if item.strip()
    ]


def record_missing(patient, cohort, input_type, path):
    missing_records.append({
        "patient_id": patient,
        "cohort": cohort,
        "input_type": input_type,
        "path": path,
    })


def require_columns(df, columns, name):
    missing = sorted(set(columns) - set(df.columns))

    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}"
        )


# ============================================================
# LOAD INPUTS
# ============================================================

required_files = [
    INPUT_MANIFEST,
    TCIA_MAPPING,
    FOLD_ASSIGNMENTS,
    QC_REGISTER,
    REVIEW_SHORTLIST,
]

for path in required_files:
    if not path.is_file():
        raise FileNotFoundError(f"Required input not found: {path}")

manifest = pd.read_csv(INPUT_MANIFEST)
mapping = pd.read_csv(TCIA_MAPPING)
folds = pd.read_csv(FOLD_ASSIGNMENTS)
qc = pd.read_csv(QC_REGISTER)
review = pd.read_csv(REVIEW_SHORTLIST)

require_columns(
    manifest,
    [
        "case_uid",
        "patient_id",
        "cohort",
        "label",
        "ct_path",
        "pancreas_mask_path",
        "tumor_mask_path",
        "dicom_directory",
        "dicom_file_count",
        "dicom_files",
        "ct_format",
        "pancreas_mask_format",
        "ct_series_uid",
        "seg_series_uid",
        "seg_file_name",
    ],
    "Integrated manifest",
)

require_columns(
    mapping,
    [
        "patient_id",
        "seg_path",
        "ct_directory",
        "ct_series_uid",
        "status",
        "seg_file_exists",
        "ct_directory_exists",
    ],
    "TCIA mapping audit",
)

require_columns(
    folds,
    ["patient_id", "cohort", "fold", "role"],
    "Five-fold assignments",
)

require_columns(
    qc,
    [
        "patient_id",
        "review_required",
        "script50_qc_disposition",
        "geometry_integrity_pass",
    ],
    "Script 50 QC register",
)

require_columns(
    review,
    [
        "patient_id",
        "visual_screening_status",
        "manual_adjudication_decision",
        "final_inclusion_status",
        "adjudication_completed",
        "manual_review_priority",
    ],
    "Script 51 review shortlist",
)


# ============================================================
# MANIFEST STRUCTURE
# ============================================================

manifest["patient_id"] = manifest["patient_id"].astype(str)
mapping["patient_id"] = mapping["patient_id"].astype(str)
folds["patient_id"] = folds["patient_id"].astype(str)
qc["patient_id"] = qc["patient_id"].astype(str)
review["patient_id"] = review["patient_id"].astype(str)

add_check(
    "Manifest record count",
    len(manifest),
    171,
    len(manifest) == 171,
)

add_check(
    "Unique manifest patients",
    manifest["patient_id"].nunique(),
    171,
    manifest["patient_id"].nunique() == 171,
)

cohort_counts = (
    manifest.groupby("cohort")
    .size()
    .rename("case_count")
    .reset_index()
)

for cohort, expected in EXPECTED_COHORTS.items():
    observed = int(
        (manifest["cohort"] == cohort).sum()
    )

    add_check(
        f"Cohort count: {cohort}",
        observed,
        expected,
        observed == expected,
    )

unexpected_cohorts = sorted(
    set(manifest["cohort"].dropna())
    - set(EXPECTED_COHORTS)
)

add_check(
    "No unexpected cohorts",
    len(unexpected_cohorts),
    0,
    len(unexpected_cohorts) == 0,
    str(unexpected_cohorts),
)


# ============================================================
# CASE-LEVEL INPUT INVENTORY
# ============================================================

inventory = []

for _, row in manifest.iterrows():

    patient = row["patient_id"]
    cohort = row["cohort"]

    ct_exists = False
    pancreas_exists = False
    tumor_exists = False
    dicom_directory_ok = False
    dicom_files_ok = False
    dicom_file_count_matches = False

    expected_ct_format = ""
    expected_pancreas_format = ""
    tumor_annotation_status = ""

    if cohort in ["CPTAC-PDA", "MSD"]:

        expected_ct_format = "NIFTI"
        expected_pancreas_format = "NIFTI"
        tumor_annotation_status = "EXPECTED"

        ct_exists = file_exists(row["ct_path"])
        pancreas_exists = file_exists(row["pancreas_mask_path"])
        tumor_exists = file_exists(row["tumor_mask_path"])

        if not ct_exists:
            record_missing(
                patient, cohort, "NIFTI_CT", row["ct_path"]
            )

        if not pancreas_exists:
            record_missing(
                patient, cohort, "NIFTI_PANCREAS_MASK",
                row["pancreas_mask_path"]
            )

        if not tumor_exists:
            record_missing(
                patient, cohort, "NIFTI_TUMOUR_MASK",
                row["tumor_mask_path"]
            )

    elif cohort == "TCIA-Pancreas-CT":

        expected_ct_format = "DICOM"
        expected_pancreas_format = "DICOM_SEG"
        tumor_annotation_status = "NOT_AVAILABLE_IN_COLLECTION"

        dicom_directory_ok = directory_exists(
            row["dicom_directory"]
        )

        pancreas_exists = file_exists(
            row["pancreas_mask_path"]
        )

        dicom_paths = parse_dicom_files(row["dicom_files"])

        dicom_file_count_matches = (
            len(dicom_paths) == int(row["dicom_file_count"])
        )

        dicom_existing_count = sum(
            Path(path).is_file()
            for path in dicom_paths
        )

        dicom_files_ok = (
            len(dicom_paths) > 0
            and dicom_existing_count == len(dicom_paths)
        )

        ct_exists = (
            dicom_directory_ok
            and dicom_files_ok
            and dicom_file_count_matches
        )

        if not dicom_directory_ok:
            record_missing(
                patient, cohort, "DICOM_CT_DIRECTORY",
                row["dicom_directory"]
            )

        if not dicom_files_ok:
            record_missing(
                patient, cohort, "DICOM_CT_FILES",
                row["dicom_directory"]
            )

        if not dicom_file_count_matches:
            record_missing(
                patient, cohort, "DICOM_FILE_COUNT_MISMATCH",
                row["dicom_directory"]
            )

        if not pancreas_exists:
            record_missing(
                patient, cohort, "DICOM_SEG_PANCREAS",
                row["pancreas_mask_path"]
            )

    else:
        raise ValueError(f"Unexpected cohort: {cohort}")

    inventory.append({
        "case_uid": row["case_uid"],
        "patient_id": patient,
        "cohort": cohort,
        "label": row["label"],
        "expected_ct_format": expected_ct_format,
        "expected_pancreas_format": expected_pancreas_format,
        "ct_input_exists": ct_exists,
        "pancreas_annotation_exists": pancreas_exists,
        "tumor_annotation_exists": (
            tumor_exists if cohort != "TCIA-Pancreas-CT"
            else pd.NA
        ),
        "tumor_annotation_status": tumor_annotation_status,
        "dicom_directory_exists": (
            dicom_directory_ok
            if cohort == "TCIA-Pancreas-CT"
            else pd.NA
        ),
        "dicom_files_exist": (
            dicom_files_ok
            if cohort == "TCIA-Pancreas-CT"
            else pd.NA
        ),
        "dicom_file_count_matches": (
            dicom_file_count_matches
            if cohort == "TCIA-Pancreas-CT"
            else pd.NA
        ),
    })


inventory_df = pd.DataFrame(inventory)

inventory_df.to_csv(
    OUT / "preprocessing_input_inventory.csv",
    index=False
)

missing_df = pd.DataFrame(
    missing_records,
    columns=[
        "patient_id",
        "cohort",
        "input_type",
        "path",
    ],
)

missing_df.to_csv(
    OUT / "missing_file_report.csv",
    index=False
)


# ============================================================
# INPUT VALIDATION COUNTS
# ============================================================

for cohort in EXPECTED_COHORTS:

    part = inventory_df[
        inventory_df["cohort"] == cohort
    ]

    ct_count = int(part["ct_input_exists"].sum())

    pancreas_count = int(
        part["pancreas_annotation_exists"].sum()
    )

    add_check(
        f"CT inputs available: {cohort}",
        ct_count,
        len(part),
        ct_count == len(part),
    )

    add_check(
        f"Pancreas annotations available: {cohort}",
        pancreas_count,
        len(part),
        pancreas_count == len(part),
    )

    if cohort in ["CPTAC-PDA", "MSD"]:

        tumor_count = int(
            part["tumor_annotation_exists"].sum()
        )

        add_check(
            f"Tumour annotations available: {cohort}",
            tumor_count,
            len(part),
            tumor_count == len(part),
        )

    else:

        add_check(
            "TCIA tumour masks correctly marked unavailable",
            int(
                (
                    part["tumor_annotation_status"]
                    == "NOT_AVAILABLE_IN_COLLECTION"
                ).sum()
            ),
            len(part),
            (
                part["tumor_annotation_status"]
                == "NOT_AVAILABLE_IN_COLLECTION"
            ).all(),
        )


add_check(
    "No missing required input files",
    len(missing_df),
    0,
    len(missing_df) == 0,
)


# ============================================================
# TCIA SEG MAPPING VALIDATION
# ============================================================

tcia = manifest[
    manifest["cohort"] == "TCIA-Pancreas-CT"
].copy()

add_check(
    "TCIA mapping record count",
    len(mapping),
    80,
    len(mapping) == 80,
)

add_check(
    "TCIA mapping unique patients",
    mapping["patient_id"].nunique(),
    80,
    mapping["patient_id"].nunique() == 80,
)

mapping_pass = mapping["status"].eq("PASS").all()

add_check(
    "All TCIA mapping statuses PASS",
    int(mapping["status"].eq("PASS").sum()),
    80,
    mapping_pass,
)

mapping_paths_exist = mapping["seg_path"].map(
    file_exists
).all()

add_check(
    "All TCIA SEG files exist",
    int(mapping["seg_path"].map(file_exists).sum()),
    80,
    mapping_paths_exist,
)

mapping_dirs_exist = mapping["ct_directory"].map(
    directory_exists
).all()

add_check(
    "All TCIA CT directories exist",
    int(mapping["ct_directory"].map(directory_exists).sum()),
    80,
    mapping_dirs_exist,
)

tcia_merged = tcia.merge(
    mapping[
        [
            "patient_id",
            "seg_path",
            "ct_directory",
            "ct_series_uid",
            "status",
        ]
    ],
    on="patient_id",
    how="left",
    suffixes=("_manifest", "_mapping"),
    indicator=True,
    validate="one_to_one",
)

add_check(
    "TCIA manifest-to-mapping patient matches",
    int((tcia_merged["_merge"] == "both").sum()),
    80,
    (tcia_merged["_merge"] == "both").all(),
)

seg_path_matches = (
    tcia_merged["pancreas_mask_path"].map(normalized_path)
    ==
    tcia_merged["seg_path"].map(normalized_path)
)

add_check(
    "TCIA SEG path consistency",
    int(seg_path_matches.sum()),
    80,
    seg_path_matches.all(),
)

ct_dir_matches = (
    tcia_merged["dicom_directory"].map(normalized_path)
    ==
    tcia_merged["ct_directory"].map(normalized_path)
)

add_check(
    "TCIA CT directory consistency",
    int(ct_dir_matches.sum()),
    80,
    ct_dir_matches.all(),
)

uid_matches = (
    tcia_merged["ct_series_uid_manifest"].fillna("")
    ==
    tcia_merged["ct_series_uid_mapping"].fillna("")
)

add_check(
    "TCIA CT Series UID consistency",
    int(uid_matches.sum()),
    80,
    uid_matches.all(),
)


# ============================================================
# FIVE-FOLD VALIDATION
# ============================================================

add_check(
    "Five-fold assignment record count",
    len(folds),
    610,
    len(folds) == 610,
)

add_check(
    "Five-fold unique patients",
    folds["patient_id"].nunique(),
    122,
    folds["patient_id"].nunique() == 122,
)

fold_counts = folds.groupby("patient_id").size()

add_check(
    "Every primary patient has five assignments",
    int((fold_counts == 5).sum()),
    122,
    (fold_counts == 5).all(),
)

test_counts = (
    folds[folds["role"].astype(str).str.lower() == "test"]
    .groupby("patient_id")
    .size()
)

add_check(
    "Every primary patient tested exactly once",
    int((test_counts == 1).sum()),
    122,
    (
        len(test_counts) == 122
        and (test_counts == 1).all()
    ),
)

fold_values = sorted(
    pd.to_numeric(folds["fold"], errors="coerce")
    .dropna()
    .unique()
    .tolist()
)

add_check(
    "Five fold identifiers",
    str(fold_values),
    "[1, 2, 3, 4, 5]",
    fold_values == [1, 2, 3, 4, 5],
)

role_values = set(
    folds["role"].astype(str).str.lower()
)

add_check(
    "Only train and test split roles",
    str(sorted(role_values)),
    "['test', 'train']",
    role_values == {"train", "test"},
)

primary = manifest[
    manifest["cohort"].isin(PRIMARY_COHORTS)
].copy()

primary_ids = set(primary["patient_id"])
fold_ids = set(folds["patient_id"])

add_check(
    "Fold patients match primary cohort",
    len(primary_ids.symmetric_difference(fold_ids)),
    0,
    primary_ids == fold_ids,
)

fold_assignments_integrated = folds.copy()

fold_assignments_integrated.to_csv(
    OUT / "primary_5fold_assignments_preserved.csv",
    index=False
)

# Attach fold summary to each primary patient.
fold_summary = (
    folds.groupby("patient_id")
    .agg(
        assigned_folds=("fold", "nunique"),
        test_assignments=(
            "role",
            lambda x: (
                x.astype(str).str.lower() == "test"
            ).sum()
        ),
    )
    .reset_index()
)

manifest = manifest.merge(
    fold_summary,
    on="patient_id",
    how="left",
    validate="one_to_one",
)

manifest["split_group"] = manifest["cohort"].map(
    lambda x: (
        "PRIMARY_5FOLD"
        if x in PRIMARY_COHORTS
        else "EXTERNAL_POSITIVE_ONLY"
    )
)


# ============================================================
# SCRIPT 50 QC REGISTER
# ============================================================

add_check(
    "Script 50 QC record count",
    len(qc),
    91,
    len(qc) == 91,
)

add_check(
    "Script 50 unique QC patients",
    qc["patient_id"].nunique(),
    91,
    qc["patient_id"].nunique() == 91,
)

positive_ids = set(
    manifest.loc[
        manifest["cohort"].isin(["CPTAC-PDA", "MSD"]),
        "patient_id"
    ]
)

qc_ids = set(qc["patient_id"])

add_check(
    "Script 50 covers all NIfTI positive cases",
    len(positive_ids.symmetric_difference(qc_ids)),
    0,
    positive_ids == qc_ids,
)

qc_columns = [
    "patient_id",
    "review_required",
    "script50_qc_disposition",
    "geometry_integrity_pass",
    "low_3d_containment_flag",
    "zero_containment_slice_flag",
    "tumor_slices_without_pancreas_flag",
    "review_reasons_script50",
]

qc_selected = qc[
    [c for c in qc_columns if c in qc.columns]
].copy()

manifest = manifest.merge(
    qc_selected,
    on="patient_id",
    how="left",
    validate="one_to_one",
)

manifest["script50_qc_available"] = (
    manifest["script50_qc_disposition"].notna()
)


# ============================================================
# SCRIPT 51 MANUAL REVIEW SHORTLIST
# ============================================================

add_check(
    "Script 51 shortlist record count",
    len(review),
    18,
    len(review) == 18,
)

add_check(
    "Script 51 unique review patients",
    review["patient_id"].nunique(),
    18,
    review["patient_id"].nunique() == 18,
)

review_columns = [
    "patient_id",
    "visual_screening_status",
    "manual_adjudication_decision",
    "final_inclusion_status",
    "adjudication_completed",
    "manual_review_priority",
    "expert_review_required",
    "reviewer_comments",
]

review_selected = review[
    [c for c in review_columns if c in review.columns]
].copy()

review_selected["manual_review_shortlist_member"] = True

manifest = manifest.merge(
    review_selected,
    on="patient_id",
    how="left",
    validate="one_to_one",
)

manifest["manual_review_shortlist_member"] = (
    manifest["manual_review_shortlist_member"]
    .fillna(False)
    .astype(bool)
)

manifest["manual_review_status"] = (
    manifest["visual_screening_status"]
    .fillna("NOT_IN_SHORTLIST")
)

manifest["manual_adjudication_status"] = (
    manifest["manual_adjudication_decision"]
    .fillna("NOT_IN_SHORTLIST")
)

# No automatic exclusion is made based on a pending review.
manifest["preprocessing_exclusion_applied"] = False


# ============================================================
# FINAL DERIVED PREPROCESSING MANIFEST
# ============================================================

manifest.to_csv(
    OUT / "preprocessing_manifest.csv",
    index=False
)


# ============================================================
# SUMMARY TABLES
# ============================================================

qc_inventory = (
    manifest.groupby(
        ["cohort", "script50_qc_disposition"],
        dropna=False
    )
    .size()
    .reset_index(name="case_count")
)

qc_inventory.to_csv(
    OUT / "qc_status_inventory.csv",
    index=False
)

cohort_summary = (
    inventory_df.groupby("cohort")
    .agg(
        cases=("patient_id", "count"),
        ct_inputs_available=("ct_input_exists", "sum"),
        pancreas_annotations_available=(
            "pancreas_annotation_exists", "sum"
        ),
    )
    .reset_index()
)

cohort_summary.to_csv(
    OUT / "cohort_counts.csv",
    index=False
)

fold_test_counts = (
    folds[
        folds["role"].astype(str).str.lower() == "test"
    ]
    .groupby("fold")
    .size()
    .reset_index(name="test_cases")
)

fold_test_counts.to_csv(
    OUT / "five_fold_test_counts.csv",
    index=False
)


# ============================================================
# VALIDATION REPORT
# ============================================================

checks_df = pd.DataFrame(checks)

checks_df.to_csv(
    OUT / "manifest_validation.csv",
    index=False
)

failed = checks_df[
    checks_df["status"] == "FAIL"
]

summary = {
    "run_timestamp": datetime.now().isoformat(timespec="seconds"),
    "input_manifest": str(INPUT_MANIFEST),
    "manifest_records": int(len(manifest)),
    "unique_patients": int(manifest["patient_id"].nunique()),
    "cohort_counts": {
        str(k): int(v)
        for k, v in manifest["cohort"].value_counts().items()
    },
    "primary_cohort_cases": int(
        manifest["cohort"].isin(PRIMARY_COHORTS).sum()
    ),
    "external_positive_only_cases": int(
        manifest["cohort"].isin(EXTERNAL_COHORTS).sum()
    ),
    "missing_required_inputs": int(len(missing_df)),
    "tcia_mapping_records": int(len(mapping)),
    "tcia_mapping_pass": int(
        mapping["status"].eq("PASS").sum()
    ),
    "five_fold_assignment_records": int(len(folds)),
    "five_fold_unique_patients": int(
        folds["patient_id"].nunique()
    ),
    "qc_records": int(len(qc)),
    "manual_review_shortlist_records": int(len(review)),
    "validation_checks": int(len(checks_df)),
    "failed_validation_checks": int(len(failed)),
    "tumour_masks_not_applicable_tcia": 80,
    "automatic_exclusions": 0,
    "status": (
        "PASS" if len(failed) == 0 else "REVIEW_REQUIRED"
    ),
}

with open(
    OUT / "script53_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

with open(
    OUT / "script53_summary.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("SCRIPT 53 - CORRECTED PREPROCESSING READINESS AUDIT\n")
    f.write("=" * 65 + "\n\n")

    for key, value in summary.items():
        f.write(f"{key}: {value}\n")

    f.write("\nVALIDATION CHECKS\n")
    f.write("-" * 65 + "\n")

    for _, row in checks_df.iterrows():
        f.write(
            f"{row['status']} | {row['check']} | "
            f"observed={row['observed']} | "
            f"expected={row['expected']}\n"
        )

    if len(failed):
        f.write("\nFAILED CHECK DETAILS\n")
        f.write(failed.to_string(index=False))
        f.write("\n")

print("\n" + "=" * 70)
print("SCRIPT 53 - CORRECTED PREPROCESSING READINESS AUDIT")
print("=" * 70)

print("\nCOHORT COUNTS")
print(cohort_summary.to_string(index=False))

print("\nFIVE-FOLD TEST COUNTS")
print(fold_test_counts.to_string(index=False))

print("\nVALIDATION SUMMARY")
print(checks_df["status"].value_counts().to_string())

print("\nFAILED CHECKS")
if len(failed):
    print(failed.to_string(index=False))
else:
    print("None")

print("\nFINAL STATUS:", summary["status"])
print("OUTPUT DIRECTORY:", OUT.resolve())
print("SUMMARY FILE:", (OUT / "script53_summary.txt").resolve())

