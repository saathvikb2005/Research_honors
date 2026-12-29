# 21F_aam_mil_training_preflight.py

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

BAG_DIR = (
    ROOT / "results" / "model_development" /
    "step06_primary_cohort_v2" / "patient_bags"
)

SOURCE_MANIFEST = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21e_fold_integrity" /
    "step21e_aam_mil_fold_manifest.csv"
)

OUT_DIR = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21f_training_preflight"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_MANIFEST = OUT_DIR / "step21f_training_manifest.csv"
OUTPUT_REPORT = OUT_DIR / "step21f_training_preflight_report.json"

SEED = 42
VALIDATION_FRACTION = 0.15
EXPECTED_PATIENTS = 122
EXPECTED_FOLDS = 5

print("=" * 70)
print("STEP 21F - AAM-MIL TRAINING PREFLIGHT")
print("=" * 70)

if not SOURCE_MANIFEST.exists():
    raise FileNotFoundError(
        f"Step21E manifest missing: {SOURCE_MANIFEST}"
    )

source = pd.read_csv(SOURCE_MANIFEST)

required = {"patient_id", "cohort", "label", "fold"}

if not required.issubset(source.columns):
    raise ValueError(
        f"Missing columns: {required - set(source.columns)}"
    )

source["patient_id"] = source["patient_id"].astype(str)
source["cohort"] = source["cohort"].astype(str)
source["label"] = source["label"].astype(int)
source["fold"] = source["fold"].astype(int)

if len(source) != EXPECTED_PATIENTS:
    raise ValueError(
        f"Expected 122 patients in Step21E manifest, found {len(source)}."
    )

if source["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in Step21E manifest.")

if source["patient_id"].nunique() != EXPECTED_PATIENTS:
    raise ValueError("Patient count is not 122.")

if set(source["fold"].unique()) != set(range(1, 6)):
    raise ValueError("Expected folds 1 through 5.")

# ---------------------------------------------------------
# Load bag metadata and slice counts
# ---------------------------------------------------------

bag_metadata = {}

for path in sorted(BAG_DIR.glob("*.npz")):
    with np.load(path, allow_pickle=False) as data:
        patient_id = str(data["patient_id"].item())
        cohort = str(data["cohort"].item())
        label = int(data["label"].item())
        slices = int(data["images"].shape[0])

    if patient_id in bag_metadata:
        raise ValueError(f"Duplicate bag patient: {patient_id}")

    bag_metadata[patient_id] = {
        "cohort": cohort,
        "label": label,
        "slices": slices
    }

if len(bag_metadata) != EXPECTED_PATIENTS:
    raise ValueError(
        f"Expected 122 bags, found {len(bag_metadata)}."
    )

# Verify manifest against bags
for row in source.itertuples(index=False):
    actual = bag_metadata.get(row.patient_id)

    if actual is None:
        raise ValueError(
            f"Missing patient bag: {row.patient_id}"
        )

    if actual["cohort"] != row.cohort:
        raise ValueError(
            f"Cohort mismatch: {row.patient_id}"
        )

    if actual["label"] != row.label:
        raise ValueError(
            f"Label mismatch: {row.patient_id}"
        )

# ---------------------------------------------------------
# Deterministic stratified split helper
# ---------------------------------------------------------

def stratified_inner_split(train_df, fold_number):
    """
    Split outer-training patients into train and validation.

    Stratification is by binary patient label.
    The original outer test partition remains untouched.
    """

    rng = np.random.default_rng(SEED + fold_number)

    train_ids = []
    validation_ids = []

    for label in sorted(train_df["label"].unique()):

        class_ids = (
            train_df.loc[
                train_df["label"] == label,
                "patient_id"
            ]
            .sort_values()
            .to_numpy()
        )

        shuffled = rng.permutation(class_ids)

        n_validation = max(
            1,
            int(round(
                len(shuffled) * VALIDATION_FRACTION
            ))
        )

        if n_validation >= len(shuffled):
            raise ValueError(
                f"Too few class-{label} patients for split."
            )

        validation_ids.extend(
            shuffled[:n_validation].tolist()
        )

        train_ids.extend(
            shuffled[n_validation:].tolist()
        )

    return set(train_ids), set(validation_ids)


# ---------------------------------------------------------
# Generate fold-specific train/validation/test roles
# ---------------------------------------------------------

all_rows = []
fold_reports = []
errors = []

for fold in range(1, EXPECTED_FOLDS + 1):

    print(f"\nPreparing fold {fold}/5")

    test_df = source[source["fold"] == fold].copy()

    test_ids = set(test_df["patient_id"])

    outer_train_df = source[
        ~source["patient_id"].isin(test_ids)
    ].copy()

    train_ids, validation_ids = stratified_inner_split(
        outer_train_df,
        fold
    )

    # Verify disjointness
    if train_ids.intersection(validation_ids):
        errors.append(
            f"Fold {fold}: training-validation overlap."
        )

    if train_ids.intersection(test_ids):
        errors.append(
            f"Fold {fold}: training-test overlap."
        )

    if validation_ids.intersection(test_ids):
        errors.append(
            f"Fold {fold}: validation-test overlap."
        )

    if train_ids.union(validation_ids).union(test_ids) != set(
        source["patient_id"]
    ):
        errors.append(
            f"Fold {fold}: incomplete patient coverage."
        )

    if len(train_ids) + len(validation_ids) + len(test_ids) != EXPECTED_PATIENTS:
        errors.append(
            f"Fold {fold}: unexpected patient count."
        )

    fold_rows = []

    for patient_id in sorted(train_ids):
        role = "train"
        fold_rows.append({
            "patient_id": patient_id,
            "cohort": bag_metadata[patient_id]["cohort"],
            "label": bag_metadata[patient_id]["label"],
            "fold": fold,
            "role": role,
            "num_slices": bag_metadata[patient_id]["slices"]
        })

    for patient_id in sorted(validation_ids):
        role = "validation"
        fold_rows.append({
            "patient_id": patient_id,
            "cohort": bag_metadata[patient_id]["cohort"],
            "label": bag_metadata[patient_id]["label"],
            "fold": fold,
            "role": role,
            "num_slices": bag_metadata[patient_id]["slices"]
        })

    for patient_id in sorted(test_ids):
        role = "test"
        fold_rows.append({
            "patient_id": patient_id,
            "cohort": bag_metadata[patient_id]["cohort"],
            "label": bag_metadata[patient_id]["label"],
            "fold": fold,
            "role": role,
            "num_slices": bag_metadata[patient_id]["slices"]
        })

    all_rows.extend(fold_rows)

    fold_df = pd.DataFrame(fold_rows)

    role_counts = {}
    for role in ("train", "validation", "test"):
        role_df = fold_df[fold_df["role"] == role]

        role_counts[role] = {
            "patients": int(len(role_df)),
            "positive": int((role_df["label"] == 1).sum()),
            "negative": int((role_df["label"] == 0).sum()),
            "mean_slices": float(role_df["num_slices"].mean())
        }

    fold_reports.append({
        "fold": fold,
        "role_counts": role_counts,
        "train_validation_overlap": len(
            train_ids.intersection(validation_ids)
        ),
        "train_test_overlap": len(
            train_ids.intersection(test_ids)
        ),
        "validation_test_overlap": len(
            validation_ids.intersection(test_ids)
        ),
        "total_patients": len(fold_df)
    })

    print(
        f"  Train: {len(train_ids)} | "
        f"Validation: {len(validation_ids)} | "
        f"Test: {len(test_ids)}"
    )

# ---------------------------------------------------------
# Save and audit generated manifest
# ---------------------------------------------------------

output_df = pd.DataFrame(all_rows)

output_df = output_df.sort_values(
    ["fold", "role", "patient_id"]
).reset_index(drop=True)

output_df.to_csv(OUTPUT_MANIFEST, index=False)

# Check each fold has all 122 patients exactly once
for fold in range(1, EXPECTED_FOLDS + 1):
    fold_df = output_df[output_df["fold"] == fold]

    if len(fold_df) != EXPECTED_PATIENTS:
        errors.append(
            f"Fold {fold}: expected 122 rows, found {len(fold_df)}."
        )

    if fold_df["patient_id"].nunique() != EXPECTED_PATIENTS:
        errors.append(
            f"Fold {fold}: duplicate or missing patient assignments."
        )

# Every patient must be test exactly once
test_rows = output_df[output_df["role"] == "test"]

test_counts = test_rows["patient_id"].value_counts()

if len(test_counts) != EXPECTED_PATIENTS:
    errors.append(
        "Not all patients appear in outer test partitions."
    )

if not (test_counts == 1).all():
    errors.append(
        "Each patient must appear in the outer test partition exactly once."
    )

# ---------------------------------------------------------
# Report
# ---------------------------------------------------------

report = {
    "step": "21F",
    "status": "COMPLETED" if not errors else "FAILED",
    "seed": SEED,
    "validation_fraction": VALIDATION_FRACTION,
    "patient_count": EXPECTED_PATIENTS,
    "fold_count": EXPECTED_FOLDS,
    "output_rows": int(len(output_df)),
    "role_counts_total": {
        role: int((output_df["role"] == role).sum())
        for role in ("train", "validation", "test")
    },
    "outer_test_unique_patients": int(
        test_rows["patient_id"].nunique()
    ),
    "fold_reports": fold_reports,
    "errors": errors,
    "method": (
        "Original outer five-fold test partitions preserved. "
        "A deterministic 85:15 stratified patient-level split "
        "was applied only within each outer-training partition."
    ),
    "source_label_warning": (
        "Cohort and binary label remain perfectly confounded. "
        "Stratification does not resolve source-label confounding."
    ),
    "output_manifest": str(OUTPUT_MANIFEST)
}

with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("STEP 21F SUMMARY")
print("=" * 70)
print(json.dumps(report, indent=4))

print("\nOUTPUTS")
print(OUTPUT_MANIFEST)
print(OUTPUT_REPORT)

if errors:
    raise RuntimeError(
        "STEP 21F FAILED. Do not start training."
    )

print("\nSTEP 21F COMPLETED SUCCESSFULLY")