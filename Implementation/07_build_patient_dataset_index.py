
from pathlib import Path
import json
import sys
import traceback

import numpy as np
import pandas as pd


# ============================================================
# STEP 07: BUILD PATIENT-LEVEL DATASET INDEX
# ============================================================

PROJECT_ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

STEP06_DIR = (
    PROJECT_ROOT
    / "results"
    / "model_development"
    / "step06_primary_cohort_v2"
)

BAG_DIR = STEP06_DIR / "patient_bags"

REPORT_PATH = STEP06_DIR / "step06_patient_bag_report.csv"

FOLD_PATH = (
    STEP06_DIR
    / "preserved_five_fold_assignments.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "model_development"
    / "step07_dataset_index"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def find_column(df, candidates, description):
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not identify {description} column.\n"
        f"Available columns: {list(df.columns)}"
    )


def scalar_to_string(value):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return str(value.reshape(-1)[0])
        return str(value.tolist())

    return str(value)


def load_npz_metadata(path):
    """
    Inspect an NPZ file without assuming its internal key names.
    Identify the patient bag array and validate its dimensions.
    """

    with np.load(path, allow_pickle=False) as data:

        keys = list(data.files)

        if not keys:
            raise ValueError("NPZ file contains no arrays.")

        candidates = []

        for key in keys:
            arr = data[key]

            if (
                arr.ndim == 4
                and arr.shape[1] == 1
                and arr.shape[2:] == (224, 224)
            ):
                candidates.append((key, arr.shape))

        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one patient bag array. "
                f"Found: {candidates}; keys: {keys}"
            )

        bag_key, shape = candidates[0]
        bag = data[bag_key]

        if shape[0] <= 0:
            raise ValueError("Patient bag has zero slices.")

        if not np.isfinite(bag).all():
            raise ValueError("Patient bag contains NaN or infinity.")

        minimum = float(bag.min())
        maximum = float(bag.max())

        if minimum < -1e-5 or maximum > 1.00001:
            raise ValueError(
                f"Image values outside expected [0,1] range: "
                f"{minimum}, {maximum}"
            )

        return {
            "bag_key": bag_key,
            "bag_shape": str(tuple(shape)),
            "slice_count": int(shape[0]),
            "minimum_value": minimum,
            "maximum_value": maximum,
            "npz_keys": "|".join(keys),
        }


def identify_bag(patient_id, bag_files):
    """
    Match patient ID to an NPZ filename.
    Requires exactly one match.
    """

    matches = [
        path for path in bag_files
        if patient_id.lower() in path.stem.lower()
    ]

    if len(matches) != 1:
        raise ValueError(
            f"{patient_id}: expected one matching NPZ file, "
            f"found {len(matches)}: {[p.name for p in matches[:5]]}"
        )

    return matches[0]


# ============================================================
# INPUT CHECKS
# ============================================================

print("=" * 70)
print("STEP 07: PATIENT DATASET INDEX")
print("=" * 70)

for path in [STEP06_DIR, BAG_DIR, REPORT_PATH, FOLD_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")

report = pd.read_csv(REPORT_PATH)
folds = pd.read_csv(FOLD_PATH)

print("\nStep 06 report shape:", report.shape)
print("Fold assignment shape:", folds.shape)

print("\nReport columns:")
print(list(report.columns))

print("\nFold columns:")
print(list(folds.columns))


# ============================================================
# IDENTIFY REQUIRED COLUMNS
# ============================================================

report_patient_col = find_column(
    report,
    ["patient_id", "case_uid"],
    "patient ID in Step 06 report"
)

report_cohort_col = find_column(
    report,
    ["cohort"],
    "cohort in Step 06 report"
)

report_label_col = find_column(
    report,
    ["label", "target"],
    "label in Step 06 report"
)

fold_patient_col = find_column(
    folds,
    ["patient_id", "case_uid"],
    "patient ID in fold assignments"
)

fold_number_col = find_column(
    folds,
    ["fold"],
    "fold number"
)

fold_role_col = find_column(
    folds,
    ["role"],
    "fold role"
)

fold_label_col = find_column(
    folds,
    ["label", "target"],
    "fold label"
)

fold_cohort_col = find_column(
    folds,
    ["cohort"],
    "fold cohort"
)


# ============================================================
# VALIDATE STEP 06 REPORT
# ============================================================

report[report_patient_col] = (
    report[report_patient_col].astype(str).str.strip()
)

if report[report_patient_col].duplicated().any():
    duplicates = report.loc[
        report[report_patient_col].duplicated(keep=False),
        report_patient_col
    ].tolist()

    raise ValueError(f"Duplicate patients in Step 06 report: {duplicates}")

if len(report) != 122:
    raise ValueError(
        f"Expected 122 report rows, found {len(report)}"
    )

report_labels = pd.to_numeric(
    report[report_label_col],
    errors="raise"
).astype(int)

if not set(report_labels.unique()).issubset({0, 1}):
    raise ValueError("Unexpected patient labels.")

report["label"] = report_labels

report["patient_id"] = report[report_patient_col].astype(str)
report["cohort_name"] = report[report_cohort_col].astype(str)


# ============================================================
# DISCOVER AND VALIDATE PATIENT BAGS
# ============================================================

bag_files = sorted(BAG_DIR.glob("*.npz"))

print("\nNPZ files discovered:", len(bag_files))

if len(bag_files) != 122:
    raise ValueError(
        f"Expected 122 NPZ files, found {len(bag_files)}"
    )

patient_records = []
errors = []

for index, row in report.iterrows():

    patient_id = row["patient_id"]

    print(
        f"\n[{index + 1}/122] Validating {patient_id}"
    )

    try:
        bag_path = identify_bag(patient_id, bag_files)

        metadata = load_npz_metadata(bag_path)

        record = {
            "patient_id": patient_id,
            "cohort": row["cohort_name"],
            "label": int(row["label"]),
            "bag_path": str(bag_path.resolve()),
            "bag_filename": bag_path.name,
            **metadata,
            "status": "PASS",
        }

        patient_records.append(record)

        print(
            f"PASS | slices={metadata['slice_count']} "
            f"| shape={metadata['bag_shape']}"
        )

    except Exception as exc:

        errors.append({
            "patient_id": patient_id,
            "error": str(exc),
        })

        print("FAIL:", exc)


# ============================================================
# BUILD PATIENT DATASET INDEX
# ============================================================

if errors:
    error_path = OUTPUT_DIR / "step07_errors.json"

    with open(error_path, "w", encoding="utf-8") as f:
        json.dump(errors, f, indent=4)

    raise RuntimeError(
        f"{len(errors)} patient bags failed validation. "
        f"See {error_path}"
    )

patient_index = pd.DataFrame(patient_records)

if len(patient_index) != 122:
    raise ValueError("Final patient index does not contain 122 patients.")

if patient_index["patient_id"].nunique() != 122:
    raise ValueError("Patient index contains duplicate patient IDs.")

patient_index_path = OUTPUT_DIR / "patient_dataset_index.csv"

patient_index.to_csv(patient_index_path, index=False)


# ============================================================
# VALIDATE PRESERVED FOLD ASSIGNMENTS
# ============================================================

folds["patient_id"] = (
    folds[fold_patient_col].astype(str).str.strip()
)

folds["fold"] = pd.to_numeric(
    folds[fold_number_col],
    errors="raise"
).astype(int)

folds["role"] = (
    folds[fold_role_col].astype(str).str.strip().str.lower()
)

folds["label"] = pd.to_numeric(
    folds[fold_label_col],
    errors="raise"
).astype(int)

folds["cohort"] = folds[fold_cohort_col].astype(str)

if len(folds) != 610:
    raise ValueError(
        f"Expected 610 fold rows, found {len(folds)}"
    )

if folds["patient_id"].nunique() != 122:
    raise ValueError("Fold assignments do not contain 122 unique patients.")

if set(folds["fold"].unique()) != {1, 2, 3, 4, 5}:
    raise ValueError("Unexpected fold numbers.")

if not set(folds["role"].unique()).issubset({"train", "test"}):
    raise ValueError("Unexpected fold roles.")

assignments_per_patient = folds.groupby(
    "patient_id"
).size()

if not (assignments_per_patient == 5).all():
    raise ValueError(
        "Each patient must have exactly five fold assignments."
    )

test_counts = (
    folds[folds["role"] == "test"]
    .groupby("patient_id")
    .size()
)

if len(test_counts) != 122 or not (test_counts == 1).all():
    raise ValueError(
        "Each patient must appear in exactly one test partition."
    )


# ============================================================
# CROSS-CHECK LABELS AND COHORTS
# ============================================================

comparison = folds.merge(
    patient_index[["patient_id", "label", "cohort"]],
    on="patient_id",
    how="left",
    suffixes=("_fold", "_bag"),
    validate="many_to_one"
)

if comparison["label_bag"].isna().any():
    raise ValueError("Some fold records have no matching patient bag.")

if not (
    comparison["label_fold"] == comparison["label_bag"]
).all():
    raise ValueError("Label mismatch between fold file and patient index.")

if not (
    comparison["cohort_fold"] == comparison["cohort_bag"]
).all():
    raise ValueError("Cohort mismatch between fold file and patient index.")


# ============================================================
# BUILD FIVE-FOLD DATASET INDEX
# ============================================================

five_fold_index = comparison.merge(
    patient_index[
        [
            "patient_id",
            "bag_path",
            "bag_filename",
            "bag_key",
            "bag_shape",
            "slice_count",
        ]
    ],
    on="patient_id",
    how="left",
    validate="many_to_one"
)

if len(five_fold_index) != 610:
    raise ValueError("Five-fold dataset index must contain 610 rows.")

five_fold_path = OUTPUT_DIR / "five_fold_dataset_index.csv"

five_fold_index.to_csv(five_fold_path, index=False)



# ============================================================
# FINAL SUMMARY
# ============================================================

cohort_counts = (
    patient_index["cohort"]
    .value_counts()
    .to_dict()
)

label_counts = (
    patient_index["label"]
    .value_counts()
    .to_dict()
)

fold_summary = {}

for fold_number in range(1, 6):

    fold_data = five_fold_index[
        five_fold_index["fold"] == fold_number
    ]

    train_data = fold_data[
        fold_data["role"] == "train"
    ]

    test_data = fold_data[
        fold_data["role"] == "test"
    ]

    fold_summary[str(fold_number)] = {
        "train_patients": int(len(train_data)),
        "test_patients": int(len(test_data)),

        "train_positive": int(
            (train_data["label_fold"] == 1).sum()
        ),

        "train_negative": int(
            (train_data["label_fold"] == 0).sum()
        ),

        "test_positive": int(
            (test_data["label_fold"] == 1).sum()
        ),

        "test_negative": int(
            (test_data["label_fold"] == 0).sum()
        ),
    }


summary = {
    "step": "07",
    "status": "PASS",

    "total_patients": int(len(patient_index)),
    "total_bags": int(len(bag_files)),
    "total_fold_rows": int(len(five_fold_index)),

    "total_selected_slices": int(
        patient_index["slice_count"].sum()
    ),

    "cohort_counts": {
        str(k): int(v)
        for k, v in cohort_counts.items()
    },

    "label_counts": {
        str(k): int(v)
        for k, v in label_counts.items()
    },

    "fold_summary": fold_summary,

    "checks": {
        "122_patient_records": True,
        "122_unique_patients": True,
        "122_valid_patient_bags": True,
        "610_fold_assignments": True,
        "five_assignments_per_patient": True,
        "one_test_assignment_per_patient": True,
        "label_consistency": True,
        "cohort_consistency": True,
    },
}


summary_path = OUTPUT_DIR / "step07_validation_report.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)


summary_text = [
    "STEP 07: PATIENT DATASET INDEX",
    "=" * 50,
    "STATUS: PASS",
    f"Patients: {len(patient_index)}",
    f"Patient bags: {len(bag_files)}",
    f"Selected slices: {patient_index['slice_count'].sum()}",
    f"Fold rows: {len(five_fold_index)}",
    "",
    "Cohort counts:",
    str(cohort_counts),
    "",
    "Label counts:",
    str(label_counts),
    "",
    "Fold summary:",
    json.dumps(fold_summary, indent=4),
    "",
    "All validation checks passed.",
]

summary_txt_path = OUTPUT_DIR / "step07_summary.txt"

summary_txt_path.write_text(
    "\n".join(summary_text),
    encoding="utf-8"
)


# ============================================================
# FINISH
# ============================================================

print("\n" + "=" * 70)
print("STEP 07 FINAL SUMMARY")
print("=" * 70)

print("Patients:", len(patient_index))
print("Patient bags:", len(bag_files))
print("Selected slices:", int(patient_index["slice_count"].sum()))
print("Fold assignments:", len(five_fold_index))

print("\nFold summary:")

for fold_number, values in fold_summary.items():
    print(f"Fold {fold_number}: {values}")

print("\nOutput directory:", OUTPUT_DIR)
print("Patient index:", patient_index_path)
print("Five-fold index:", five_fold_path)
print("Validation report:", summary_path)

print("\nSTEP 07: PASS")

