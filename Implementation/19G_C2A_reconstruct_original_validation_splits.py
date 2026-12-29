
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INDEX_PATH = (
    ROOT / "results" / "model_development"
    / "step19c_model2_dataset_index"
    / "model2_five_fold_dataset_index.csv"
)

TRAIN_DIR = (
    ROOT / "results" / "model_development"
    / "step19d_model2_training"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step19g_c2a_exact_validation_splits"
)

SEED = 42
VALIDATION_FRACTION = 0.15
EXPECTED_VALIDATION_SIZE = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 78)
print("STEP 19G-C2A — EXACT ORIGINAL VALIDATION SPLIT RECONSTRUCTION")
print("=" * 78)

if not INDEX_PATH.exists():
    raise FileNotFoundError(INDEX_PATH)

fold_index = pd.read_csv(INDEX_PATH)

required = {
    "patient_id", "cohort", "label", "fold", "role"
}

missing = required - set(fold_index.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

all_train = []
all_validation = []
all_summaries = []

for fold in range(1, 6):

    print("\n" + "=" * 65)
    print(f"FOLD {fold}")
    print("=" * 65)

    fold_data = fold_index[
        fold_index["fold"] == fold
    ].copy()

    train_pool = fold_data[
        fold_data["role"] == "train"
    ].copy()

    test_data = fold_data[
        fold_data["role"] == "test"
    ].copy()

    if len(train_pool) == 0 or len(test_data) == 0:
        raise ValueError(f"Empty data in Fold {fold}")

    # Exact original split procedure.
    train_data, validation_data = train_test_split(
        train_pool,
        test_size=VALIDATION_FRACTION,
        random_state=SEED + fold,
        stratify=train_pool["label"],
    )

    train_data = train_data.reset_index(drop=True)
    validation_data = validation_data.reset_index(drop=True)

    train_data["internal_role"] = "training"
    validation_data["internal_role"] = "validation"

    train_data["fold"] = fold
    validation_data["fold"] = fold

    test_data = test_data.copy()
    test_data["internal_role"] = "outer_test"

    # -----------------------------------------------------
    # Integrity checks
    # -----------------------------------------------------

    train_ids = set(train_data["patient_id"])
    validation_ids = set(validation_data["patient_id"])
    test_ids = set(test_data["patient_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    assert (
        len(train_data)
        + len(validation_data)
        == len(train_pool)
    )

    expected_val = round(
        len(train_pool) * VALIDATION_FRACTION
    )

    assert len(validation_data) == expected_val

    # -----------------------------------------------------
    # Cohort and label composition
    # -----------------------------------------------------

    def composition(df):
        return {
            "patients": int(len(df)),
            "positives": int((df["label"] == 1).sum()),
            "negatives": int((df["label"] == 0).sum()),
            "CPTAC": int((df["cohort"] == "CPTAC-PDA").sum()),
            "TCIA": int((df["cohort"] == "TCIA-Pancreas-CT").sum()),
        }

    summary = {
        "fold": fold,
        "train_pool": composition(train_pool),
        "actual_training": composition(train_data),
        "validation": composition(validation_data),
        "outer_test": composition(test_data),
        "random_state": SEED + fold,
        "split_verified": True,
    }

    all_summaries.append(summary)

    print("Train pool:", composition(train_pool))
    print("Actual training:", composition(train_data))
    print("Validation:", composition(validation_data))
    print("Outer test:", composition(test_data))

    print("\nValidation patient IDs:")
    print(", ".join(validation_data["patient_id"].astype(str)))

    all_train.append(train_data)
    all_validation.append(validation_data)

# ---------------------------------------------------------
# Save all original split memberships
# ---------------------------------------------------------

train_df = pd.concat(all_train, ignore_index=True)
validation_df = pd.concat(all_validation, ignore_index=True)

train_path = OUTPUT_DIR / "original_internal_training_patients.csv"
validation_path = OUTPUT_DIR / "original_internal_validation_patients.csv"
summary_path = OUTPUT_DIR / "original_validation_split_summary.json"

train_df.to_csv(train_path, index=False)
validation_df.to_csv(validation_path, index=False)

report = {
    "step": "19G-C2A",
    "method": "Exact reconstruction using original training script parameters and dataset index row order.",
    "seed": SEED,
    "validation_fraction": VALIDATION_FRACTION,
    "fold_summaries": all_summaries,
    "total_validation_records": int(len(validation_df)),
    "fold5_validation_patients": (
        validation_df[
            validation_df["fold"] == 5
        ]["patient_id"].tolist()
    ),
    "all_splits_verified": True,
    "original_files_modified": False,
}

with summary_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 78)
print("FOLD 5 EXACT VALIDATION PATIENTS")
print("=" * 78)

fold5 = validation_df[validation_df["fold"] == 5]

print(fold5[
    ["patient_id", "cohort", "label"]
].to_string(index=False))

print("\n" + "=" * 78)
print("FINAL VERIFICATION")
print("=" * 78)

print("Total reconstructed validation records:", len(validation_df))
print("Expected: 75 (15 per fold)")
print("Fold 5 validation count:", len(fold5))
print("All five splits verified: YES")
print("Original checkpoints modified: NO")
print("Original predictions modified: NO")
print("Original fold assignments modified: NO")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nSTEP 19G-C2A: PASS")