# 21E_aam_mil_fold_integrity.py

from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

BAG_DIR = (
    ROOT / "results" / "model_development" /
    "step06_primary_cohort_v2" / "patient_bags"
)

ORIGINAL_MANIFEST = (
    ROOT / "results" / "cohort_phase" /
    "script53_corrected" /
    "primary_5fold_assignments_preserved.csv"
)

AUDIT_COPY = (
    ROOT / "results" / "model_development" /
    "step20h_ecd_mil_v2_retraining" /
    "input_fold_assignments_audit_copy.csv"
)

OUT_DIR = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21e_fold_integrity"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_MANIFEST = OUT_DIR / "step21e_aam_mil_fold_manifest.csv"
OUTPUT_REPORT = OUT_DIR / "step21e_fold_integrity_report.json"

EXPECTED_PATIENTS = 122
EXPECTED_FOLDS = 5

print("=" * 70)
print("STEP 21E - PATIENT-LEVEL FOLD INTEGRITY AUDIT")
print("=" * 70)

# ---------------------------------------------------------
# 1. Check source manifest
# ---------------------------------------------------------

if not ORIGINAL_MANIFEST.exists():
    raise FileNotFoundError(
        f"Original preserved fold manifest not found:\n"
        f"{ORIGINAL_MANIFEST}"
    )

manifest = pd.read_csv(ORIGINAL_MANIFEST)

required_columns = {
    "patient_id", "cohort", "label", "fold", "role"
}

missing_columns = required_columns - set(manifest.columns)

if missing_columns:
    raise ValueError(
        f"Missing manifest columns: {sorted(missing_columns)}"
    )

manifest["patient_id"] = manifest["patient_id"].astype(str).str.strip()
manifest["cohort"] = manifest["cohort"].astype(str).str.strip()
manifest["label"] = pd.to_numeric(
    manifest["label"], errors="raise"
).astype(int)
manifest["fold"] = pd.to_numeric(
    manifest["fold"], errors="raise"
).astype(int)
manifest["role"] = manifest["role"].astype(str).str.strip().str.lower()

print("\nOriginal manifest:", ORIGINAL_MANIFEST)
print("Manifest rows:", len(manifest))
print("Unique patients:", manifest["patient_id"].nunique())
print("Folds:", sorted(manifest["fold"].unique().tolist()))
print("Roles:", sorted(manifest["role"].unique().tolist()))

# ---------------------------------------------------------
# 2. Validate manifest structure
# ---------------------------------------------------------

errors = []

if manifest["patient_id"].nunique() != EXPECTED_PATIENTS:
    errors.append("Manifest does not contain 122 unique patients.")

if set(manifest["fold"].unique()) != set(range(1, 6)):
    errors.append("Fold identifiers are not exactly 1, 2, 3, 4, 5.")

if set(manifest["role"].unique()) != {"train", "test"}:
    errors.append("Roles must be exactly train and test.")

duplicate_rows = int(
    manifest.duplicated(
        subset=["patient_id", "fold", "role"]
    ).sum()
)

if duplicate_rows:
    errors.append(
        f"Found {duplicate_rows} duplicate patient/fold/role rows."
    )

rows_per_patient = manifest.groupby("patient_id").size()

if not (rows_per_patient == EXPECTED_FOLDS).all():
    errors.append(
        "Each patient must have exactly five manifest rows."
    )

test_counts = (
    manifest[manifest["role"] == "test"]
    .groupby("patient_id")
    .size()
)

if len(test_counts) != EXPECTED_PATIENTS:
    errors.append(
        "Not every patient appears in the test role."
    )

if not (test_counts == 1).all():
    errors.append(
        "Every patient must be held out exactly once."
    )

# ---------------------------------------------------------
# 3. Validate each fold
# ---------------------------------------------------------

fold_summary = []

for fold in range(1, EXPECTED_FOLDS + 1):

    fold_data = manifest[manifest["fold"] == fold]

    train = fold_data[fold_data["role"] == "train"]
    test = fold_data[fold_data["role"] == "test"]

    train_ids = set(train["patient_id"])
    test_ids = set(test["patient_id"])

    overlap = train_ids.intersection(test_ids)

    if overlap:
        errors.append(
            f"Fold {fold}: patient leakage between train and test."
        )

    if train_ids.union(test_ids) != set(manifest["patient_id"]):
        errors.append(
            f"Fold {fold}: patient coverage is incomplete."
        )

    fold_summary.append({
        "fold": fold,
        "train_patients": int(train["patient_id"].nunique()),
        "test_patients": int(test["patient_id"].nunique()),
        "train_positive": int((train.drop_duplicates("patient_id")["label"] == 1).sum()),
        "train_negative": int((train.drop_duplicates("patient_id")["label"] == 0).sum()),
        "test_positive": int((test.drop_duplicates("patient_id")["label"] == 1).sum()),
        "test_negative": int((test.drop_duplicates("patient_id")["label"] == 0).sum()),
        "train_test_overlap": len(overlap)
    })

# ---------------------------------------------------------
# 4. Build current patient-bag metadata
# ---------------------------------------------------------

bag_rows = []

for path in sorted(BAG_DIR.glob("*.npz")):

    with np.load(path, allow_pickle=False) as data:
        bag_rows.append({
            "patient_id": str(data["patient_id"].item()),
            "cohort": str(data["cohort"].item()),
            "label": int(data["label"].item())
        })

bags = pd.DataFrame(bag_rows)

if len(bags) != EXPECTED_PATIENTS:
    errors.append(
        f"Expected 122 bags, found {len(bags)}."
    )

if bags["patient_id"].duplicated().any():
    errors.append("Duplicate patient IDs found in bag directory.")

# ---------------------------------------------------------
# 5. Compare manifest with current bags
# ---------------------------------------------------------

manifest_patients = set(manifest["patient_id"])
bag_patients = set(bags["patient_id"])

missing_from_manifest = sorted(bag_patients - manifest_patients)
missing_from_bags = sorted(manifest_patients - bag_patients)

if missing_from_manifest:
    errors.append(
        "Patients missing from manifest: "
        + ", ".join(missing_from_manifest)
    )

if missing_from_bags:
    errors.append(
        "Manifest patients missing from bags: "
        + ", ".join(missing_from_bags)
    )

metadata = (
    manifest[
        manifest["role"] == "test"
    ][["patient_id", "cohort", "label"]]
    .drop_duplicates("patient_id")
)

comparison = metadata.merge(
    bags,
    on="patient_id",
    how="outer",
    suffixes=("_manifest", "_bag"),
    indicator=True
)

metadata_mismatches = comparison[
    (comparison["_merge"] != "both") |
    (comparison["cohort_manifest"] != comparison["cohort_bag"]) |
    (comparison["label_manifest"] != comparison["label_bag"])
]

if not metadata_mismatches.empty:
    errors.append(
        "Patient cohort/label metadata does not match current bags."
    )

# ---------------------------------------------------------
# 6. Compare historical audit copy if available
# ---------------------------------------------------------

audit_copy_status = "NOT_FOUND"

if AUDIT_COPY.exists():

    audit = pd.read_csv(AUDIT_COPY)

    audit_required = required_columns - set(audit.columns)

    if audit_required:
        audit_copy_status = (
            "INVALID_COLUMNS: " + str(sorted(audit_required))
        )
    else:
        audit["patient_id"] = audit["patient_id"].astype(str).str.strip()
        audit["cohort"] = audit["cohort"].astype(str).str.strip()
        audit["label"] = pd.to_numeric(audit["label"]).astype(int)
        audit["fold"] = pd.to_numeric(audit["fold"]).astype(int)
        audit["role"] = audit["role"].astype(str).str.strip().str.lower()

        cols = sorted(required_columns)

        original_sorted = (
            manifest[cols]
            .sort_values(cols)
            .reset_index(drop=True)
        )

        audit_sorted = (
            audit[cols]
            .sort_values(cols)
            .reset_index(drop=True)
        )

        audit_copy_status = (
            "IDENTICAL"
            if original_sorted.equals(audit_sorted)
            else "DIFFERENT"
        )

else:
    audit_copy_status = "NOT_FOUND"

# ---------------------------------------------------------
# 7. Create AAM-MIL fold manifest from preserved test rows
# ---------------------------------------------------------

aam_manifest = (
    manifest[manifest["role"] == "test"]
    [["patient_id", "cohort", "label", "fold"]]
    .drop_duplicates("patient_id")
    .sort_values(["fold", "patient_id"])
    .reset_index(drop=True)
)

if len(aam_manifest) != EXPECTED_PATIENTS:
    errors.append(
        "AAM-MIL manifest does not contain exactly 122 patients."
    )

if aam_manifest["patient_id"].duplicated().any():
    errors.append(
        "AAM-MIL manifest contains duplicate patient IDs."
    )

aam_manifest.to_csv(OUTPUT_MANIFEST, index=False)

# ---------------------------------------------------------
# 8. Final report
# ---------------------------------------------------------

report = {
    "step": "21E",
    "status": "COMPLETED" if not errors else "FAILED",
    "source_manifest": str(ORIGINAL_MANIFEST),
    "audit_copy": str(AUDIT_COPY),
    "audit_copy_comparison": audit_copy_status,
    "manifest_rows": int(len(manifest)),
    "unique_patients": int(manifest["patient_id"].nunique()),
    "fold_count": int(manifest["fold"].nunique()),
    "duplicate_manifest_rows": duplicate_rows,
    "aam_mil_manifest_patients": int(len(aam_manifest)),
    "patient_bag_count": int(len(bags)),
    "missing_from_manifest": missing_from_manifest,
    "missing_from_bags": missing_from_bags,
    "metadata_mismatch_count": int(len(metadata_mismatches)),
    "fold_summary": fold_summary,
    "errors": errors,
    "training_seed_reference": 42,
    "split_policy": (
        "Reuse original preserved patient-level five-fold assignments. "
        "Do not generate new random folds."
    ),
    "output_manifest": str(OUTPUT_MANIFEST)
}

with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("STEP 21E SUMMARY")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nOUTPUTS")
print(OUTPUT_MANIFEST)
print(OUTPUT_REPORT)

if errors:
    raise RuntimeError(
        "STEP 21E FAILED. Do not proceed to training."
    )

print("\nSTEP 21E COMPLETED SUCCESSFULLY")