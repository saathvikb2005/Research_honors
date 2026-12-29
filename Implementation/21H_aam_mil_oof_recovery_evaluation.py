
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    classification_report
)


# ============================================================
# STEP 21H - AAM-MIL OOF RECOVERY AND EVALUATION
# ============================================================

ROOT = Path(
    r"D:\RESEARCH HONORS\Implementation"
    r"\results\model_development\step21_aam_mil"
)

INPUT_DIR = ROOT / "step21g_training" / "predictions"

OUTPUT_DIR = ROOT / "step21h_oof_recovery_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROGRESS_FILE = INPUT_DIR / "aam_mil_oof_predictions_progress.csv"

FOLD_FILES = [
    INPUT_DIR / f"aam_mil_fold_{i}_test_predictions.csv"
    for i in range(1, 6)
]

REQUIRED_COLUMNS = [
    "patient_id",
    "label",
    "prediction",
    "probability_negative",
    "probability_positive",
    "entropy",
    "max_slice_attention",
    "num_slices_evaluated"
]


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def calculate_metrics(df, name):

    y_true = df["label"].astype(int).to_numpy()
    y_pred = df["prediction"].astype(int).to_numpy()
    y_prob = df["probability_positive"].astype(float).to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    result = {
        "dataset": name,
        "patients": len(df),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "sensitivity": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(
            log_loss(y_true, np.column_stack([1-y_prob, y_prob]),
                     labels=[0, 1])
        ),
    }

    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(
            roc_auc_score(y_true, y_prob)
        )
        result["pr_auc"] = float(
            average_precision_score(y_true, y_prob)
        )
    else:
        result["roc_auc"] = None
        result["pr_auc"] = None

    return result


print("=" * 72)
print("STEP 21H - AAM-MIL OOF RECOVERY AND EVALUATION")
print("=" * 72)


# ------------------------------------------------------------
# 1. Load five fold prediction files
# ------------------------------------------------------------

fold_frames = []

for fold_number, file_path in enumerate(FOLD_FILES, start=1):

    check(file_path.exists(), f"Missing prediction file: {file_path}")

    df = pd.read_csv(file_path)

    check(len(df) > 0, f"Empty prediction file: {file_path}")

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    check(
        not missing,
        f"Missing columns in Fold {fold_number}: {missing}"
    )

    df["fold"] = fold_number

    fold_frames.append(df)

    print(
        f"Fold {fold_number}: "
        f"{len(df)} patients loaded"
    )


# ------------------------------------------------------------
# 2. Reconstruct OOF predictions
# ------------------------------------------------------------

oof = pd.concat(fold_frames, ignore_index=True)

print("\nReconstructed OOF rows:", len(oof))

check(
    len(oof) == 122,
    f"Expected 122 OOF records, found {len(oof)}"
)

check(
    oof["patient_id"].notna().all(),
    "Missing patient IDs detected"
)

check(
    not oof["patient_id"].duplicated().any(),
    "Duplicate patient IDs detected across folds"
)

check(
    set(oof["label"].astype(int).unique()).issubset({0, 1}),
    "Invalid class labels detected"
)

check(
    set(oof["prediction"].astype(int).unique()).issubset({0, 1}),
    "Invalid predictions detected"
)

oof["label"] = oof["label"].astype(int)
oof["prediction"] = oof["prediction"].astype(int)

for col in [
    "probability_negative",
    "probability_positive",
    "entropy",
    "max_slice_attention",
    "num_slices_evaluated"
]:
    oof[col] = pd.to_numeric(oof[col], errors="raise")

check(
    np.isfinite(oof["probability_positive"]).all(),
    "Non-finite probabilities detected"
)

check(
    oof["probability_positive"].between(0, 1).all(),
    "Probability outside [0,1]"
)

check(
    np.allclose(
        oof["probability_negative"] +
        oof["probability_positive"],
        1.0,
        atol=1e-4
    ),
    "Negative and positive probabilities do not sum to 1"
)

check(
    (oof["num_slices_evaluated"] > 0).all(),
    "Invalid slice counts detected"
)


# ------------------------------------------------------------
# 3. Verify progress OOF file
# ------------------------------------------------------------

progress_status = "NOT AVAILABLE"

if PROGRESS_FILE.exists():

    progress = pd.read_csv(PROGRESS_FILE)

    print("\nProgress OOF rows:", len(progress))

    if len(progress) == 122:

        check(
            not progress["patient_id"].duplicated().any(),
            "Duplicate IDs in progress OOF file"
        )

        reconstructed_ids = set(oof["patient_id"])
        progress_ids = set(progress["patient_id"])

        check(
            reconstructed_ids == progress_ids,
            "Progress OOF patient IDs do not match fold predictions"
        )

        progress_status = "122 PATIENTS VERIFIED"

        print("Progress OOF patient IDs: VERIFIED")

    else:
        progress_status = (
            f"WARNING: progress file has {len(progress)} rows"
        )

else:
    progress_status = "PROGRESS FILE NOT FOUND"


# ------------------------------------------------------------
# 4. Calculate pooled OOF metrics
# ------------------------------------------------------------

overall = calculate_metrics(oof, "AAM-MIL POOLED OOF")

print("\n" + "=" * 72)
print("POOLED OOF RESULTS")
print("=" * 72)

for key, value in overall.items():
    print(f"{key:22s}: {value}")


# ------------------------------------------------------------
# 5. Fold-wise evaluation
# ------------------------------------------------------------

fold_results = []

print("\n" + "=" * 72)
print("FOLD-WISE RESULTS")
print("=" * 72)

for fold_number in range(1, 6):

    fold_df = oof[oof["fold"] == fold_number]

    metrics = calculate_metrics(
        fold_df,
        f"Fold {fold_number}"
    )

    fold_results.append(metrics)

    print(
        f"\nFold {fold_number}: "
        f"Patients={metrics['patients']} | "
        f"Accuracy={metrics['accuracy']:.4f} | "
        f"Sensitivity={metrics['sensitivity']:.4f} | "
        f"Specificity={metrics['specificity']:.4f} | "
        f"AUC={metrics['roc_auc']}"
    )


# ------------------------------------------------------------
# 6. Classification report
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("CLASSIFICATION REPORT")
print("=" * 72)

print(
    classification_report(
        oof["label"],
        oof["prediction"],
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)


# ------------------------------------------------------------
# 7. Prediction confidence analysis
# ------------------------------------------------------------

oof["correct"] = (
    oof["label"] == oof["prediction"]
)

confidence_summary = (
    oof.groupby("correct")
    .agg(
        patients=("patient_id", "count"),
        mean_positive_probability=("probability_positive", "mean"),
        mean_entropy=("entropy", "mean"),
        mean_max_slice_attention=("max_slice_attention", "mean")
    )
    .reset_index()
)


# ------------------------------------------------------------
# 8. Save outputs
# ------------------------------------------------------------

oof_path = OUTPUT_DIR / "step21h_reconstructed_oof_predictions.csv"

metrics_path = OUTPUT_DIR / "step21h_pooled_metrics.json"

fold_path = OUTPUT_DIR / "step21h_fold_metrics.csv"

confidence_path = OUTPUT_DIR / "step21h_confidence_analysis.csv"

oof.to_csv(oof_path, index=False)

pd.DataFrame(fold_results).to_csv(
    fold_path,
    index=False
)

confidence_summary.to_csv(
    confidence_path,
    index=False
)

report = {
    "step": "21H",
    "status": "COMPLETED",
    "patient_count": len(oof),
    "fold_count": 5,
    "progress_file_status": progress_status,
    "pooled_metrics": overall,
    "fold_results": fold_results,
    "output_oof": str(oof_path),
    "output_fold_metrics": str(fold_path),
    "output_confidence_analysis": str(confidence_path)
}

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)


# ------------------------------------------------------------
# 9. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("STEP 21H SUMMARY")
print("=" * 72)

print("Status:", "COMPLETED")
print("Patients:", len(oof))
print("Unique patients:", oof["patient_id"].nunique())
print("Progress file:", progress_status)

print("\nPooled accuracy:", round(overall["accuracy"] * 100, 2), "%")
print("Sensitivity:", round(overall["sensitivity"] * 100, 2), "%")
print("Specificity:", round(overall["specificity"] * 100, 2), "%")
print("ROC-AUC:", overall["roc_auc"])
print("PR-AUC:", overall["pr_auc"])

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nSTEP 21H COMPLETED SUCCESSFULLY")