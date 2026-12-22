
from pathlib import Path
from datetime import datetime
import json
import hashlib
import pandas as pd


# ============================================================
# SCRIPT 73
# PREPROCESSING STAGE CLOSURE AND CONFIGURATION FREEZE
#
# Read-only verification and documentation.
#
# No CT images or masks modified.
# No patients excluded.
# No folds regenerated.
# No preprocessing applied.
# ============================================================


BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

FOLD_PATH = (
    BASE_DIR / "results" / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

SCRIPT71A_REPORT = (
    BASE_DIR / "results" / "preprocessing"
    / "script71A_model_input_readiness_corrected"
    / "script71A_audit_report.txt"
)

SCRIPT72A1_SUMMARY = (
    BASE_DIR / "results" / "preprocessing"
    / "script72A1_corrected_roi_extreme_audit"
    / "script72A1_summary.json"
)

SCRIPT72A3_SUMMARY = (
    BASE_DIR / "results" / "preprocessing"
    / "script72A3_tcia_reconstruction_field_audit"
    / "script72A3_summary.json"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def require_file(path, description):

    if not path.exists():

        raise FileNotFoundError(
            f"Missing {description}: {path}"
        )


def find_column(df, candidates, description):

    for candidate in candidates:

        if candidate in df.columns:

            return candidate

    raise ValueError(
        f"Cannot identify {description} column.\n"
        f"Available columns: {list(df.columns)}"
    )


def normalize_text(series):

    return (
        series.astype("string")
        .str.strip()
        .str.lower()
    )


def check(condition, name, detail):

    return {
        "check": name,
        "status": "PASS" if condition else "FAIL",
        "detail": str(detail)
    }


# ------------------------------------------------------------
# 1. Verify required files
# ------------------------------------------------------------

print("=" * 72)
print("SCRIPT 73 - PREPROCESSING STAGE CLOSURE")
print("=" * 72)

required_files = {

    "Integrated cohort manifest": MANIFEST_PATH,

    "Preserved five-fold assignments": FOLD_PATH,

    "Script 71A report": SCRIPT71A_REPORT,

    "Script 72A1 summary": SCRIPT72A1_SUMMARY,

    "Script 72A3 summary": SCRIPT72A3_SUMMARY

}

for name, path in required_files.items():

    require_file(path, name)

    print(f"[FOUND] {name}")


# ------------------------------------------------------------
# 2. Load input files
# ------------------------------------------------------------

manifest = pd.read_csv(MANIFEST_PATH)

folds = pd.read_csv(FOLD_PATH)

print("\nManifest columns:")
print(manifest.columns.tolist())

print("\nFold columns:")
print(folds.columns.tolist())


# ------------------------------------------------------------
# 3. Identify columns from actual file structure
# ------------------------------------------------------------

patient_col = find_column(
    manifest,
    ["patient_id", "PatientID", "case_id"],
    "manifest patient ID"
)

cohort_col = find_column(
    manifest,
    ["cohort", "dataset", "source_cohort"],
    "manifest cohort"
)

label_col = find_column(
    manifest,
    ["label", "patient_label", "target"],
    "manifest label"
)

fold_patient_col = find_column(
    folds,
    ["patient_id", "PatientID", "case_id"],
    "fold patient ID"
)

fold_col = find_column(
    folds,
    ["fold", "fold_id"],
    "fold number"
)

# Actual preserved fold CSV uses 'role'.
split_col = find_column(
    folds,
    ["role", "split", "partition", "set"],
    "fold role"
)


# ------------------------------------------------------------
# 4. Normalize identifiers and inspect cohort
# ------------------------------------------------------------

manifest[patient_col] = (
    manifest[patient_col]
    .astype("string")
    .str.strip()
)

folds[fold_patient_col] = (
    folds[fold_patient_col]
    .astype("string")
    .str.strip()
)

folds[fold_col] = pd.to_numeric(
    folds[fold_col],
    errors="coerce"
)

folds[split_col] = normalize_text(
    folds[split_col]
)

manifest[cohort_col] = (
    manifest[cohort_col]
    .astype("string")
    .str.strip()
)

manifest[label_col] = pd.to_numeric(
    manifest[label_col],
    errors="coerce"
)


# ------------------------------------------------------------
# 5. Cohort integrity
# ------------------------------------------------------------

unique_patients = int(
    manifest[patient_col].nunique()
)

duplicate_manifest_ids = int(
    manifest[patient_col].duplicated().sum()
)

missing_patient_ids = int(
    manifest[patient_col].isna().sum()
)

missing_labels = int(
    manifest[label_col].isna().sum()
)

cohort_counts = (
    manifest.groupby(cohort_col)[patient_col]
    .nunique()
    .to_dict()
)

expected_cohorts = {

    "CPTAC-PDA": 42,

    "MSD": 49,

    "TCIA-Pancreas-CT": 80

}

cohort_count_pass = all(

    cohort_counts.get(name, 0) == expected

    for name, expected in expected_cohorts.items()

)

cohort_pass = (

    unique_patients == 171

    and duplicate_manifest_ids == 0

    and missing_patient_ids == 0

    and missing_labels == 0

    and cohort_count_pass

)


# ------------------------------------------------------------
# 6. Primary cohort and preserved fold verification
# ------------------------------------------------------------

primary = manifest[
    manifest[cohort_col].isin(
        ["CPTAC-PDA", "TCIA-Pancreas-CT"]
    )
].copy()

primary_ids = set(
    primary[patient_col].dropna().astype(str)
)

fold_ids = set(
    folds[fold_patient_col].dropna().astype(str)
)

fold_numbers = sorted(
    folds[fold_col].dropna().unique().tolist()
)

fold_patient_counts = (
    folds.groupby(fold_patient_col)[fold_col]
    .nunique()
)

# Each patient should occur in five rows:
# four training appearances and one test appearance.

five_fold_assignment_pass = (

    len(fold_numbers) == 5

    and len(primary_ids) == 122

    and primary_ids == fold_ids

    and len(fold_patient_counts) == 122

    and (fold_patient_counts == 5).all()

)


# ------------------------------------------------------------
# 7. Verify exactly one test appearance per patient
# ------------------------------------------------------------

test_roles = [
    "test",
    "testing",
    "val_test"
]

test_rows = folds[
    folds[split_col].isin(test_roles)
].copy()

test_counts = (
    test_rows.groupby(fold_patient_col)
    .size()
)

each_patient_test_once = (

    len(test_rows) == 122

    and len(test_counts) == 122

    and set(test_counts.index.astype(str)) == primary_ids

    and (test_counts == 1).all()

)

fold_pass = (

    five_fold_assignment_pass

    and each_patient_test_once

)


# ------------------------------------------------------------
# 8. Validate train/test roles
# ------------------------------------------------------------

train_roles = [
    "train",
    "training"
]

observed_roles = set(
    folds[split_col].dropna().unique()
)

roles_valid = (

    observed_roles.issubset(
        set(train_roles + test_roles)
    )

    and set(train_roles).intersection(observed_roles)

    and set(test_roles).intersection(observed_roles)

)

train_rows = folds[
    folds[split_col].isin(train_roles)
]

train_test_disjoint = (

    set(
        train_rows[fold_patient_col].astype(str)
    ).isdisjoint(
        set(
            test_rows[fold_patient_col].astype(str)
        )
    )
    if len(folds) == 0
    else all(
        set(
            train_rows.loc[
                train_rows[fold_col] == fold_number,
                fold_patient_col
            ].astype(str)
        ).isdisjoint(
            set(
                test_rows.loc[
                    test_rows[fold_col] == fold_number,
                    fold_patient_col
                ].astype(str)
            )
        )
        for fold_number in fold_numbers
    )

)


# ------------------------------------------------------------
# 9. Verify previous audit results
# ------------------------------------------------------------

with open(
    SCRIPT72A1_SUMMARY,
    "r",
    encoding="utf-8"
) as file:

    summary72a1 = json.load(file)


with open(
    SCRIPT72A3_SUMMARY,
    "r",
    encoding="utf-8"
) as file:

    summary72a3 = json.load(file)


report71a = SCRIPT71A_REPORT.read_text(
    encoding="utf-8",
    errors="replace"
)

# Verify actual corrected report content.

script71a_pass = (

    "Total records: 171" in report71a

    and "PASS: 91" in report71a

    and "PASS_WITH_PRIOR_SEG_AUDIT: 80" in report71a

)


script72a1_pass = (

    summary72a1.get("manifest_records") == 171

    and summary72a1.get("audited_records") == 171

    and summary72a1.get(
        "validation_checks", {}
    ).get("total") == 9

    and summary72a1.get(
        "validation_checks", {}
    ).get("failed") == 0

)


script72a3_pass = (

    summary72a3.get("patients_processed") == 80

    and summary72a3.get("errors") == 0

    and summary72a3.get("validation_failed") == 0

)


# ------------------------------------------------------------
# 10. Frozen preprocessing configuration
# ------------------------------------------------------------

configuration = {

    "configuration_name": (
        "PDAC_CT_PREPROCESSING_CONFIGURATION_V1"
    ),

    "status": "FROZEN_FOR_IMPLEMENTATION",

    "input": {

        "modality": "CT",

        "primary_cohort_patients": 122,

        "external_cohort_patients": 49,

        "input_type": "2D axial CT slices"

    },

    "intensity": {

        "lower_bound": -200,

        "upper_bound": 300,

        "operation": "Fixed intensity clipping",

        "scaling": (
            "Linear scaling to [0, 1] "
            "after clipping"
        ),

        "hu_assumption": False,

        "note": (
            "NIfTI numerical values are not automatically "
            "assumed to represent calibrated HU."
        )

    },

    "geometry": {

        "orientation": "RAS",

        "target_in_plane_size": [224, 224],

        "ct_interpolation": "Linear",

        "mask_interpolation": "Nearest neighbour",

        "preserve_patient_geometry": True

    },

    "localization": {

        "region": "Pancreas",

        "pancreas_mask_allowed_for_research_roi": True,

        "tumour_mask_as_model_input": False,

        "tumour_mask_for_slice_selection": False,

        "deployment_caveat": (
            "Manual pancreas masks cannot be assumed "
            "available during deployment. A deployable "
            "localization strategy must be evaluated."
        )

    },

    "splitting": {

        "method": "Preserved patient-level five-fold split",

        "regenerate_folds": False,

        "slice_generation": (
            "After patient-level split assignment only"
        )

    },

    "external_evaluation": {

        "cohort": "MSD",

        "positive_only": True,

        "external_specificity": "Not estimable",

        "external_binary_auc": "Not estimable"

    },

    "special_cases": {

        "tcia_extreme_values": (
            "Retain all nine flagged patients. "
            "Do not replace or exclude values solely "
            "because of the observed -2048 pattern."
        )

    },

    "reproducibility": {

        "random_seed": 42,

        "source_images_modified": False,

        "source_masks_modified": False,

        "patients_excluded": 0

    }

}


# ------------------------------------------------------------
# 11. Validation checks
# ------------------------------------------------------------

checks = [

    check(
        cohort_pass,
        "Integrated cohort integrity",
        (
            f"Unique patients={unique_patients}; "
            f"cohort counts={cohort_counts}; "
            f"duplicate IDs={duplicate_manifest_ids}; "
            f"missing labels={missing_labels}"
        )
    ),

    check(
        five_fold_assignment_pass,
        "Five-fold patient assignment integrity",
        (
            f"Fold numbers={fold_numbers}; "
            f"primary patients={len(primary_ids)}; "
            f"fold patients={len(fold_ids)}"
        )
    ),

    check(
        each_patient_test_once,
        "Each primary patient tested exactly once",
        (
            f"Test rows={len(test_rows)}; "
            f"unique test patients={len(test_counts)}"
        )
    ),

    check(
        bool(roles_valid),
        "Train/test role labels",
        f"Observed role values={sorted(observed_roles)}"
    ),

    check(
        train_test_disjoint,
        "Train/test patient separation within folds",
        "No patient occurs in both train and test in the same fold."
    ),

    check(
        script71a_pass,
        "Script 71A model input readiness",
        "Corrected 171-case readiness report verified."
    ),

    check(
        script72a1_pass,
        "Script 72A1 corrected ROI audit",
        (
            f"Audited={summary72a1.get('audited_records')}; "
            f"failed validations="
            f"{summary72a1.get('validation_checks', {}).get('failed')}"
        )
    ),

    check(
        script72a3_pass,
        "Script 72A3 TCIA background audit",
        (
            f"Patients={summary72a3.get('patients_processed')}; "
            f"errors={summary72a3.get('errors')}; "
            f"failed validations="
            f"{summary72a3.get('validation_failed')}"
        )
    )

]


validation_df = pd.DataFrame(checks)

all_pass = bool(
    (validation_df["status"] == "PASS").all()
)


# ------------------------------------------------------------
# 12. Save configuration and validation
# ------------------------------------------------------------

configuration_path = (
    OUTPUT_DIR / "preprocessing_configuration_v1.json"
)

with open(
    configuration_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


validation_path = (
    OUTPUT_DIR / "script73_validation_checks.csv"
)

validation_df.to_csv(
    validation_path,
    index=False
)


# ------------------------------------------------------------
# 13. Source artifact hashes
# ------------------------------------------------------------

source_hashes = {

    name: sha256_file(path)

    for name, path in required_files.items()

}

with open(
    OUTPUT_DIR / "source_artifact_hashes.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        source_hashes,
        file,
        indent=4
    )


# ------------------------------------------------------------
# 14. Closure report
# ------------------------------------------------------------

status = (

    "PREPROCESSING_STAGE_CLOSED"

    if all_pass

    else "PREPROCESSING_STAGE_CLOSURE_REQUIRES_REVIEW"

)

report_path = (
    OUTPUT_DIR / "script73_preprocessing_closure_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "SCRIPT 73 - PREPROCESSING STAGE CLOSURE\n"
    )

    file.write("=" * 72 + "\n\n")

    file.write(
        f"Generated: {datetime.now().isoformat()}\n"
    )

    file.write(
        f"Closure status: {status}\n\n"
    )

    file.write("COHORT SUMMARY\n")
    file.write("-" * 72 + "\n")

    file.write(
        f"Total unique patients: {unique_patients}\n"
    )

    for name, count in cohort_counts.items():

        file.write(
            f"{name}: {count}\n"
        )

    file.write("\nFOLD SUMMARY\n")
    file.write("-" * 72 + "\n")

    file.write(
        f"Primary patients: {len(primary_ids)}\n"
    )

    file.write(
        f"Fold numbers: {fold_numbers}\n"
    )

    file.write(
        f"Test rows: {len(test_rows)}\n"
    )

    file.write(
        f"Each patient tested once: "
        f"{each_patient_test_once}\n"
    )

    file.write(
        f"Train/test separation: "
        f"{train_test_disjoint}\n"
    )

    file.write("\nVALIDATION\n")
    file.write("-" * 72 + "\n")

    file.write(
        validation_df.to_string(index=False)
    )

    file.write("\n\nFROZEN CONFIGURATION\n")
    file.write("-" * 72 + "\n")

    file.write(
        json.dumps(configuration, indent=4)
    )

    file.write("\n\nRESEARCH LIMITATIONS\n")
    file.write("-" * 72 + "\n")

    limitations = [

        "NIfTI HU calibration is not assumed.",

        "Primary cohort source-label confounding remains.",

        "MSD is positive-only external evaluation.",

        "External specificity and binary ROC-AUC "
        "cannot be estimated from MSD alone.",

        "Pancreas-mask-assisted localization requires "
        "a separate inference-time strategy.",

        "The frozen settings must be implemented and "
        "validated on actual model inputs.",

        "This script records configuration and does not "
        "apply image preprocessing."

    ]

    for index, item in enumerate(
        limitations,
        start=1
    ):

        file.write(
            f"{index}. {item}\n"
        )

    file.write(
        "\nNo source images or masks were modified.\n"
    )

    file.write(
        "No patients were excluded.\n"
    )

    file.write(
        "No fold assignments were regenerated.\n"
    )


# ------------------------------------------------------------
# 15. JSON summary
# ------------------------------------------------------------

summary = {

    "script": "73",

    "title": "Preprocessing Stage Closure",

    "status": status,

    "total_patients": unique_patients,

    "primary_patients": len(primary_ids),

    "fold_count": len(fold_numbers),

    "each_patient_tested_once": bool(
        each_patient_test_once
    ),

    "validation_checks": len(checks),

    "validation_passed": int(
        (validation_df["status"] == "PASS").sum()
    ),

    "validation_failed": int(
        (validation_df["status"] == "FAIL").sum()
    ),

    "configuration_file": configuration_path.name,

    "images_modified": False,

    "masks_modified": False,

    "patients_excluded": 0,

    "folds_regenerated": False

}

with open(
    OUTPUT_DIR / "script73_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ------------------------------------------------------------
# 16. Final console output
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("SCRIPT 73 - FINAL SUMMARY")
print("=" * 72)

print(f"\nUnique patients: {unique_patients}")

print("\nCohort counts:")

for name, count in cohort_counts.items():

    print(f"  {name}: {count}")

print(f"\nPrimary patients: {len(primary_ids)}")

print(f"Fold numbers: {fold_numbers}")

print(
    f"Each patient tested once: "
    f"{each_patient_test_once}"
)

print("\nVALIDATION RESULTS:")

print(
    validation_df.to_string(index=False)
)

print("\nCLOSURE STATUS:")
print(status)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):

    if path.is_file():

        print(f"  {path.name}")

print("\n" + "=" * 72)
