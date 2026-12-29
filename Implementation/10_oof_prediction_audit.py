
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)


# ============================================================
# STEP 10: OUT-OF-FOLD PREDICTION AUDIT
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INDEX_DIR = ROOT / "results" / "model_development" / "step07_dataset_index"
PRED_DIR = ROOT / "results" / "model_development" / "step09_model1_training"

PATIENT_INDEX_PATH = INDEX_DIR / "patient_dataset_index.csv"
FOLD_INDEX_PATH = INDEX_DIR / "five_fold_dataset_index.csv"

OUTPUT_DIR = ROOT / "results" / "model_development" / "step10_oof_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_FILES = {
    1: PRED_DIR / "fold_1" / "test_predictions.csv",
    2: PRED_DIR / "fold_2" / "test_predictions.csv",
    3: PRED_DIR / "fold_3" / "test_predictions.csv",
    4: PRED_DIR / "fold_4" / "test_predictions.csv",
    5: PRED_DIR / "fold_5" / "test_predictions.csv",
}

REQUIRED_PREDICTION_COLUMNS = {
    "patient_id",
    "cohort",
    "label",
    "probability",
    "prediction",
}


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(data):

    y = data["label"].astype(int).to_numpy()
    probabilities = data["probability"].astype(float).to_numpy()
    predictions = data["prediction"].astype(int).to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else None
    specificity = tn / (tn + fp) if (tn + fp) else None

    auc = None

    if len(np.unique(y)) == 2:
        auc = float(roc_auc_score(y, probabilities))

    return {
        "patients": int(len(data)),
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "sensitivity": (
            float(sensitivity) if sensitivity is not None else None
        ),
        "specificity": (
            float(specificity) if specificity is not None else None
        ),
        "roc_auc": auc,
        "brier_score": float(
            brier_score_loss(y, probabilities)
        ),
        "log_loss": float(
            log_loss(y, probabilities, labels=[0, 1])
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# LOAD ORIGINAL DATA
# ============================================================

print("=" * 72)
print("STEP 10: OUT-OF-FOLD PREDICTION AUDIT")
print("=" * 72)

patient_index = pd.read_csv(PATIENT_INDEX_PATH)
fold_index = pd.read_csv(FOLD_INDEX_PATH)

if len(patient_index) != 122:
    raise ValueError("Expected 122 patients in patient index.")

if "label" not in fold_index.columns:
    if "label_fold" in fold_index.columns:
        fold_index = fold_index.rename(
            columns={"label_fold": "label"}
        )
    else:
        raise ValueError("Label column missing in fold index.")

if "cohort" not in fold_index.columns:
    if "cohort_fold" in fold_index.columns:
        fold_index = fold_index.rename(
            columns={"cohort_fold": "cohort"}
        )
    else:
        raise ValueError("Cohort column missing in fold index.")

fold_index["label"] = fold_index["label"].astype(int)
patient_index["label"] = patient_index["label"].astype(int)

print("Patient index:", len(patient_index))
print("Fold assignments:", len(fold_index))


# ============================================================
# LOAD ALL FIVE FOLD PREDICTIONS
# ============================================================

prediction_frames = []

for fold_number, path in PREDICTION_FILES.items():

    print(f"\nChecking fold {fold_number}...")

    if not path.exists():
        raise FileNotFoundError(path)

    data = pd.read_csv(path)

    missing = REQUIRED_PREDICTION_COLUMNS - set(data.columns)

    if missing:
        raise ValueError(
            f"Fold {fold_number}: missing columns {missing}"
        )

    if data["patient_id"].duplicated().any():
        raise ValueError(
            f"Duplicate patient IDs inside fold {fold_number}"
        )

    data["fold"] = fold_number

    if not data["label"].isin([0, 1]).all():
        raise ValueError("Invalid prediction labels.")

    if not data["prediction"].isin([0, 1]).all():
        raise ValueError("Invalid predicted classes.")

    if not data["probability"].between(0, 1).all():
        raise ValueError("Invalid probability values.")

    data["label"] = data["label"].astype(int)
    data["prediction"] = data["prediction"].astype(int)

    # Verify each patient belongs to this fold's test partition.
    expected = fold_index[
        (fold_index["fold"] == fold_number)
        & (fold_index["role"] == "test")
    ].copy()

    if set(data["patient_id"]) != set(expected["patient_id"]):
        raise ValueError(
            f"Fold {fold_number}: prediction IDs do not match "
            "preserved test assignments."
        )

    check = data.merge(
        expected[["patient_id", "label", "cohort"]],
        on="patient_id",
        suffixes=("_prediction", "_expected"),
        validate="one_to_one"
    )

    if not (
        check["label_prediction"] == check["label_expected"]
    ).all():
        raise ValueError(f"Label mismatch in fold {fold_number}.")

    if not (
        check["cohort_prediction"] == check["cohort_expected"]
    ).all():
        raise ValueError(f"Cohort mismatch in fold {fold_number}.")

    print("Patients:", len(data))
    print("Fold assignment verification: PASS")

    prediction_frames.append(data)


# ============================================================
# CONSOLIDATE OUT-OF-FOLD PREDICTIONS
# ============================================================

oof = pd.concat(
    prediction_frames,
    ignore_index=True
)

if len(oof) != 122:
    raise ValueError("Expected 122 out-of-fold predictions.")

if oof["patient_id"].nunique() != 122:
    raise ValueError("Each patient must appear exactly once.")

if set(oof["patient_id"]) != set(patient_index["patient_id"]):
    raise ValueError("OOF patients do not match primary cohort.")

print("\nOOF COVERAGE: PASS")
print("Total predictions:", len(oof))
print("Unique patients:", oof["patient_id"].nunique())


# ============================================================
# POOLED METRICS
# ============================================================

pooled_metrics = calculate_metrics(oof)

print("\n" + "=" * 72)
print("POOLED OUT-OF-FOLD METRICS")
print("=" * 72)

print(json.dumps(pooled_metrics, indent=4))


# ============================================================
# FOLD-WISE METRICS
# ============================================================

fold_results = []

for fold_number in range(1, 6):

    data = oof[oof["fold"] == fold_number]

    metrics = calculate_metrics(data)

    metrics["fold"] = fold_number

    fold_results.append(metrics)

fold_metrics = pd.DataFrame(fold_results)

fold_metrics.to_csv(
    OUTPUT_DIR / "fold_wise_oof_metrics.csv",
    index=False
)


# ============================================================
# COHORT ANALYSIS
# ============================================================

cohort_summary = (
    oof.groupby(["cohort", "label"])
    .agg(
        patients=("patient_id", "count"),
        mean_probability=("probability", "mean"),
        median_probability=("probability", "median"),
        minimum_probability=("probability", "min"),
        maximum_probability=("probability", "max"),
        correct_predictions=(
            "prediction",
            lambda x: int(
                (x.to_numpy() ==
                 oof.loc[x.index, "label"].to_numpy()).sum()
            )
        )
    )
    .reset_index()
)

cohort_summary.to_csv(
    OUTPUT_DIR / "cohort_probability_analysis.csv",
    index=False
)

# Check whether source and label are perfectly associated.
source_label_table = pd.crosstab(
    oof["cohort"],
    oof["label"]
)

source_label_table.to_csv(
    OUTPUT_DIR / "source_label_cross_tabulation.csv"
)

print("\nCOHORT PROBABILITY ANALYSIS")
print(cohort_summary.to_string(index=False))

print("\nSOURCE-LABEL TABLE")
print(source_label_table.to_string())


# ============================================================
# PATIENT-LEVEL ERROR ANALYSIS
# ============================================================

errors = oof[
    oof["label"] != oof["prediction"]
].copy()

errors["error_type"] = np.where(
    errors["label"] == 1,
    "False Negative",
    "False Positive"
)

errors.to_csv(
    OUTPUT_DIR / "misclassified_patients.csv",
    index=False
)

print("\nMisclassified patients:", len(errors))
print(errors[
    ["patient_id", "cohort", "label", "probability", "prediction", "error_type"]
].to_string(index=False))


# ============================================================
# CONFIDENCE ANALYSIS
# ============================================================

oof["confidence"] = np.maximum(
    oof["probability"],
    1 - oof["probability"]
)

confidence_summary = {
    "mean_confidence": float(oof["confidence"].mean()),
    "median_confidence": float(oof["confidence"].median()),
    "probability_below_0_01": int(
        (oof["probability"] < 0.01).sum()
    ),
    "probability_above_0_99": int(
        (oof["probability"] > 0.99).sum()
    ),
    "confidence_above_0_95": int(
        (oof["confidence"] > 0.95).sum()
    ),
}

print("\nCONFIDENCE ANALYSIS")
print(json.dumps(confidence_summary, indent=4))


# ============================================================
# SAVE CONSOLIDATED OUTPUTS
# ============================================================

oof = oof.sort_values(
    ["fold", "patient_id"]
).reset_index(drop=True)

oof.to_csv(
    OUTPUT_DIR / "all_122_oof_predictions.csv",
    index=False
)

summary = {
    "step": "10",
    "status": "PASS",
    "model": "ResNet18 + Gated Attention MIL",
    "prediction_type": "Patient-level out-of-fold predictions",
    "patients_expected": 122,
    "patients_evaluated": int(oof["patient_id"].nunique()),
    "duplicate_patient_ids": int(
        oof["patient_id"].duplicated().sum()
    ),
    "fold_metrics": fold_results,
    "pooled_metrics": pooled_metrics,
    "confidence_analysis": confidence_summary,
    "source_label_table": source_label_table.to_dict(),
    "source_label_confounding": (
        "All CPTAC-PDA cases are positive and all "
        "TCIA-Pancreas-CT controls are negative."
    ),
    "interpretation": (
        "These metrics describe discrimination within the "
        "confounded primary cohort. They do not establish "
        "PDAC-specific discrimination or clinical validity."
    )
}

with open(
    OUTPUT_DIR / "step10_oof_audit_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

print("\n" + "=" * 72)
print("STEP 10 COMPLETED")
print("=" * 72)

print("Output:", OUTPUT_DIR)
print("OOF predictions:", len(oof))
print("Misclassified patients:", len(errors))
print("STEP 10: PASS")
