
# ============================================================
# STEP 21U - PATIENT AND SLICE CLASS-IMBALANCE AUDIT
# Read-only audit. No training or data modification.
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import json

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

BAG_DIR = (
    ROOT / "results" / "model_development" /
    "step06_primary_cohort_v2" / "patient_bags"
)

MANIFEST_PATH = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21f_training_preflight" /
    "step21f_training_manifest.csv"
)

OUT_DIR = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21u_sample_imbalance_audit"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("STEP 21U - SAMPLE IMBALANCE AUDIT")
print("=" * 75)

# ------------------------------------------------------------
# 1. Load manifest
# ------------------------------------------------------------

manifest = pd.read_csv(MANIFEST_PATH)

required = {
    "patient_id", "cohort", "label", "fold", "role"
}

if not required.issubset(manifest.columns):
    raise ValueError("Required manifest columns are missing.")

manifest["patient_id"] = manifest["patient_id"].astype(str)
manifest["label"] = manifest["label"].astype(int)
manifest["fold"] = manifest["fold"].astype(int)

if manifest["patient_id"].nunique() != 122:
    raise ValueError("Expected 122 unique patients.")

# ------------------------------------------------------------
# 2. Read slice counts from every patient bag
# ------------------------------------------------------------

records = []

for path in sorted(BAG_DIR.glob("*_bag.npz")):

    with np.load(path, allow_pickle=False) as data:

        patient_id = str(data["patient_id"].item())
        label = int(data["label"].item())
        cohort = str(data["cohort"].item())
        images = data["images"]

        slice_count = int(images.shape[0])

    records.append({
        "patient_id": patient_id,
        "label": label,
        "cohort": cohort,
        "slice_count": slice_count
    })

bags = pd.DataFrame(records)

if len(bags) != 122:
    raise ValueError(
        f"Expected 122 bags, found {len(bags)}"
    )

if bags["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs found.")

# ------------------------------------------------------------
# 3. Verify labels and cohorts against manifest
# ------------------------------------------------------------

merged = bags.merge(
    manifest[
        ["patient_id", "label", "cohort"]
    ],
    on="patient_id",
    suffixes=("_bag", "_manifest"),
    how="outer",
    indicator=True
)

if not (merged["_merge"] == "both").all():
    raise ValueError("Bag and manifest patient IDs differ.")

if not (
    merged["label_bag"] == merged["label_manifest"]
).all():
    raise ValueError("Label mismatch detected.")

if not (
    merged["cohort_bag"] == merged["cohort_manifest"]
).all():
    raise ValueError("Cohort mismatch detected.")

bags = bags.merge(
    manifest[["patient_id", "fold", "role"]],
    on="patient_id",
    how="left"
)

# ------------------------------------------------------------
# 4. Overall patient and slice imbalance
# ------------------------------------------------------------

print("\nOVERALL CLASS DISTRIBUTION")

overall = (
    bags.groupby("label")
    .agg(
        patients=("patient_id", "count"),
        total_slices=("slice_count", "sum"),
        mean_slices=("slice_count", "mean"),
        median_slices=("slice_count", "median"),
        min_slices=("slice_count", "min"),
        max_slices=("slice_count", "max"),
        std_slices=("slice_count", "std")
    )
    .reset_index()
)

overall["patient_percentage"] = (
    overall["patients"] / len(bags) * 100
)

overall["slice_percentage"] = (
    overall["total_slices"] /
    overall["total_slices"].sum() * 100
)

print(overall.to_string(index=False))

# ------------------------------------------------------------
# 5. Cohort distribution
# ------------------------------------------------------------

print("\nCOHORT DISTRIBUTION")

cohort_summary = (
    bags.groupby(["cohort", "label"])
    .agg(
        patients=("patient_id", "count"),
        total_slices=("slice_count", "sum"),
        mean_slices=("slice_count", "mean"),
        median_slices=("slice_count", "median")
    )
    .reset_index()
)

print(cohort_summary.to_string(index=False))

# ------------------------------------------------------------
# 6. Fold-wise train / validation / test distribution
# ------------------------------------------------------------

print("\nFOLD-WISE ROLE DISTRIBUTION")

fold_records = []

for fold in sorted(manifest["fold"].unique()):

    for role in ["train", "validation", "test"]:

        subset = bags[
            (bags["fold"] == fold) &
            (bags["role"] == role)
        ]

        positive = subset[subset["label"] == 1]
        negative = subset[subset["label"] == 0]

        pos_patients = len(positive)
        neg_patients = len(negative)

        pos_slices = int(positive["slice_count"].sum())
        neg_slices = int(negative["slice_count"].sum())

        total_patients = len(subset)
        total_slices = pos_slices + neg_slices

        fold_records.append({
            "fold": fold,
            "role": role,
            "total_patients": total_patients,
            "positive_patients": pos_patients,
            "negative_patients": neg_patients,
            "positive_slices": pos_slices,
            "negative_slices": neg_slices,
            "total_slices": total_slices,
            "positive_slice_percentage": (
                100 * pos_slices / total_slices
                if total_slices else 0
            ),
            "negative_slice_percentage": (
                100 * neg_slices / total_slices
                if total_slices else 0
            ),
            "positive_mean_slices": (
                positive["slice_count"].mean()
                if pos_patients else 0
            ),
            "negative_mean_slices": (
                negative["slice_count"].mean()
                if neg_patients else 0
            )
        })

fold_summary = pd.DataFrame(fold_records)

print(fold_summary.to_string(index=False))

# ------------------------------------------------------------
# 7. Recalculate AAM-MIL training class weights
# ------------------------------------------------------------

print("\nAAM-MIL TRAINING CLASS WEIGHTS")

weight_records = []

for fold in sorted(manifest["fold"].unique()):

    train = manifest[
        (manifest["fold"] == fold) &
        (manifest["role"] == "train")
    ]

    counts = np.bincount(
        train["label"].to_numpy(),
        minlength=2
    )

    weights = len(train) / (2.0 * counts)

    weight_records.append({
        "fold": fold,
        "negative_patients": int(counts[0]),
        "positive_patients": int(counts[1]),
        "negative_weight": float(weights[0]),
        "positive_weight": float(weights[1]),
        "positive_to_negative_weight_ratio": (
            float(weights[1] / weights[0])
        )
    })

weights_df = pd.DataFrame(weight_records)

print(weights_df.to_string(index=False))

# ------------------------------------------------------------
# 8. Training slice sampling implications
# ------------------------------------------------------------

MAX_TRAIN_SLICES = 32

print("\nTRAINING SLICE SAMPLING AUDIT")

sampling_records = []

for fold in sorted(manifest["fold"].unique()):

    train = bags[
        (bags["fold"] == fold) &
        (bags["role"] == "train")
    ]

    for label in [0, 1]:

        subset = train[train["label"] == label]

        original_slices = int(
            subset["slice_count"].sum()
        )

        capped_slices = int(
            subset["slice_count"]
            .clip(upper=MAX_TRAIN_SLICES)
            .sum()
        )

        sampling_records.append({
            "fold": fold,
            "label": label,
            "patients": len(subset),
            "original_slices": original_slices,
            "max32_sampled_slices_per_epoch": capped_slices,
            "mean_original_slices": (
                subset["slice_count"].mean()
            ),
            "patients_over_32_slices": int(
                (subset["slice_count"] > MAX_TRAIN_SLICES).sum()
            )
        })

sampling_df = pd.DataFrame(sampling_records)

print(sampling_df.to_string(index=False))

# ------------------------------------------------------------
# 9. Save reports
# ------------------------------------------------------------

bags.to_csv(
    OUT_DIR / "step21u_patient_slice_inventory.csv",
    index=False
)

overall.to_csv(
    OUT_DIR / "step21u_overall_class_distribution.csv",
    index=False
)

cohort_summary.to_csv(
    OUT_DIR / "step21u_cohort_distribution.csv",
    index=False
)

fold_summary.to_csv(
    OUT_DIR / "step21u_fold_role_distribution.csv",
    index=False
)

weights_df.to_csv(
    OUT_DIR / "step21u_class_weights.csv",
    index=False
)

sampling_df.to_csv(
    OUT_DIR / "step21u_training_slice_sampling.csv",
    index=False
)

report = {
    "step": "21U",
    "patients": int(len(bags)),
    "total_slices": int(bags["slice_count"].sum()),
    "patient_class_distribution": (
        overall.to_dict(orient="records")
    ),
    "cohort_distribution": (
        cohort_summary.to_dict(orient="records")
    ),
    "fold_role_distribution": (
        fold_summary.to_dict(orient="records")
    ),
    "class_weights": (
        weights_df.to_dict(orient="records")
    ),
    "training_slice_sampling": (
        sampling_df.to_dict(orient="records")
    ),
    "note": (
        "Descriptive audit only. Slice counts are not used "
        "as model prediction features."
    )
}

with open(
    OUT_DIR / "step21u_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\nOUTPUT DIRECTORY:")
print(OUT_DIR)

print("\nSTEP 21U AUDIT COMPLETED SUCCESSFULLY")