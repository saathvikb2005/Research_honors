
from pathlib import Path
import json
import re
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
    brier_score_loss
)

# ============================================================
# STEP 21I
# CROSS-MODEL PATIENT FAILURE AND CONFIDENCE INVESTIGATION
# ============================================================

PROJECT = Path(r"D:\RESEARCH HONORS\Implementation")

AAM_FILE = (
    PROJECT
    / "results"
    / "model_development"
    / "step21_aam_mil"
    / "step21h_oof_recovery_evaluation"
    / "step21h_reconstructed_oof_predictions.csv"
)

ECD_ROOT = (
    PROJECT
    / "results"
    / "model_development"
    / "step20k_r_corrected_ecd_mil_v2_retraining"
)

OUTPUT = (
    PROJECT
    / "results"
    / "model_development"
    / "step21_aam_mil"
    / "step21i_cross_model_failure_analysis"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def find_column(df, aliases):
    normalized = {
        normalize_name(col): col
        for col in df.columns
    }

    for alias in aliases:
        key = normalize_name(alias)
        if key in normalized:
            return normalized[key]

    return None

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def load_csv(path):
    return pd.read_csv(path)

def discover_ecd_file():

    require(ECD_ROOT.exists(), f"ECD folder not found: {ECD_ROOT}")

    candidates = []

    id_aliases = ["patient_id", "patient", "subject_id"]
    label_aliases = [
        "label", "true_label", "actual_label",
        "y_true", "target", "ground_truth"
    ]
    pred_aliases = [
        "prediction", "predicted_label",
        "predicted_class", "y_pred", "pred_class"
    ]
    prob_aliases = [
        "probability_positive",
        "prob_positive",
        "positive_probability",
        "p_positive",
        "prob_1",
        "class_1_probability",
        "probability_class_1",
        "positive_prob",
        "cancer_probability"
    ]

    print("\nSearching corrected ECD-MIL output folder:")
    print(ECD_ROOT)

    for path in ECD_ROOT.rglob("*.csv"):

        try:
            df = pd.read_csv(path)
        except Exception:
            continue

        if len(df) != 122:
            continue

        id_col = find_column(df, id_aliases)
        label_col = find_column(df, label_aliases)
        pred_col = find_column(df, pred_aliases)
        prob_col = find_column(df, prob_aliases)

        if all([id_col, label_col, pred_col, prob_col]):

            score = 0
            name = path.name.lower()

            if "oof" in name:
                score += 3
            if "prediction" in name:
                score += 3
            if "corrected" in name:
                score += 2
            if "ecd" in name:
                score += 2

            candidates.append({
                "path": path,
                "score": score,
                "columns": {
                    "patient_id": id_col,
                    "label": label_col,
                    "prediction": pred_col,
                    "probability_positive": prob_col
                }
            })

    if not candidates:

        print("\nNo suitable 122-row ECD prediction CSV found.")

        print("\nAvailable CSV files and columns:")

        for path in ECD_ROOT.rglob("*.csv"):
            try:
                df = pd.read_csv(path, nrows=2)
                print("\n", path)
                print(list(df.columns))
            except Exception:
                pass

        raise RuntimeError(
            "ECD prediction file could not be identified. "
            "Inspect the printed CSV headers before proceeding."
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    best_score = candidates[0]["score"]
    best = [x for x in candidates if x["score"] == best_score]

    if len(best) > 1:
        print("\nMultiple equally ranked ECD prediction files found:")
        for item in best:
            print(item["path"])

        raise RuntimeError(
            "Ambiguous ECD prediction file. "
            "Select the correct corrected OOF file explicitly."
        )

    selected = candidates[0]

    print("\nSelected ECD prediction file:")
    print(selected["path"])
    print("Detected columns:", selected["columns"])

    return selected["path"], selected["columns"]

# ------------------------------------------------------------
# 1. Load AAM-MIL predictions
# ------------------------------------------------------------

print("=" * 72)
print("STEP 21I - CROSS-MODEL FAILURE ANALYSIS")
print("=" * 72)

require(AAM_FILE.exists(), f"AAM file not found: {AAM_FILE}")

aam_raw = load_csv(AAM_FILE)

print("\nAAM-MIL records:", len(aam_raw))
print("AAM-MIL columns:", list(aam_raw.columns))

aam_required = [
    "patient_id",
    "label",
    "prediction",
    "probability_positive",
    "probability_negative"
]

require(
    all(c in aam_raw.columns for c in aam_required),
    "AAM-MIL required columns are missing."
)

aam = aam_raw.copy()

aam = aam.rename(columns={
    "label": "label_aam",
    "prediction": "prediction_aam",
    "probability_positive": "prob_positive_aam",
    "probability_negative": "prob_negative_aam"
})

if "fold" not in aam.columns:
    print(
        "\nWARNING: AAM prediction file has no fold column. "
        "Fold-specific analysis will be unavailable."
    )

aam["label_aam"] = pd.to_numeric(aam["label_aam"])
aam["prediction_aam"] = pd.to_numeric(aam["prediction_aam"])
aam["prob_positive_aam"] = pd.to_numeric(
    aam["prob_positive_aam"]
)
aam["prob_negative_aam"] = pd.to_numeric(
    aam["prob_negative_aam"]
)

require(len(aam) == 122, "AAM must contain 122 patients.")
require(aam["patient_id"].is_unique, "Duplicate AAM patient IDs.")

# ------------------------------------------------------------
# 2. Locate and load corrected ECD-MIL OOF predictions
# ------------------------------------------------------------

ecd_path, ecd_columns = discover_ecd_file()

ecd_raw = load_csv(ecd_path)

ecd = pd.DataFrame({
    "patient_id": ecd_raw[ecd_columns["patient_id"]],
    "label_ecd": ecd_raw[ecd_columns["label"]],
    "prediction_ecd": ecd_raw[ecd_columns["prediction"]],
    "prob_positive_ecd": ecd_raw[
        ecd_columns["probability_positive"]
    ]
})

ecd["label_ecd"] = pd.to_numeric(ecd["label_ecd"])
ecd["prediction_ecd"] = pd.to_numeric(ecd["prediction_ecd"])
ecd["prob_positive_ecd"] = pd.to_numeric(
    ecd["prob_positive_ecd"]
)

require(len(ecd) == 122, "ECD must contain 122 patients.")
require(ecd["patient_id"].is_unique, "Duplicate ECD patient IDs.")

require(
    ecd["prob_positive_ecd"].between(0, 1).all(),
    "Invalid ECD positive probabilities."
)

# ------------------------------------------------------------
# 3. Match patients and verify labels
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("PATIENT ALIGNMENT")
print("=" * 72)

comparison = aam.merge(
    ecd,
    on="patient_id",
    how="outer",
    indicator=True,
    validate="one_to_one"
)

print(comparison["_merge"].value_counts())

require(
    (comparison["_merge"] == "both").all(),
    "Patient ID mismatch between AAM and ECD."
)

comparison.drop(columns=["_merge"], inplace=True)

require(
    (comparison["label_aam"] == comparison["label_ecd"]).all(),
    "Patient labels disagree between models."
)

comparison["label"] = comparison["label_aam"].astype(int)

comparison["prediction_aam"] = (
    comparison["prediction_aam"].astype(int)
)
comparison["prediction_ecd"] = (
    comparison["prediction_ecd"].astype(int)
)

comparison["correct_aam"] = (
    comparison["prediction_aam"] == comparison["label"]
)

comparison["correct_ecd"] = (
    comparison["prediction_ecd"] == comparison["label"]
)

print("Matched patients:", len(comparison))
print("Label agreement: PASS")

# ------------------------------------------------------------
# 4. Patient-level error categories
# ------------------------------------------------------------

def classify_case(row):

    a = row["correct_aam"]
    e = row["correct_ecd"]

    if a and e:
        return "BOTH_CORRECT"

    if not a and not e:
        return "BOTH_WRONG"

    if a and not e:
        return "AAM_ONLY_CORRECT"

    return "ECD_ONLY_CORRECT"

comparison["error_category"] = comparison.apply(
    classify_case,
    axis=1
)

print("\n" + "=" * 72)
print("ERROR CATEGORY COUNTS")
print("=" * 72)

category_counts = (
    comparison["error_category"]
    .value_counts()
    .rename_axis("category")
    .reset_index(name="patients")
)

print(category_counts.to_string(index=False))

# ------------------------------------------------------------
# 5. Error direction
# ------------------------------------------------------------

def error_type(label, prediction):

    if label == 1 and prediction == 0:
        return "FALSE_NEGATIVE"

    if label == 0 and prediction == 1:
        return "FALSE_POSITIVE"

    if label == prediction:
        return "CORRECT"

    return "UNKNOWN"

comparison["aam_error_type"] = comparison.apply(
    lambda r: error_type(
        r["label"], r["prediction_aam"]
    ),
    axis=1
)

comparison["ecd_error_type"] = comparison.apply(
    lambda r: error_type(
        r["label"], r["prediction_ecd"]
    ),
    axis=1
)

# ------------------------------------------------------------
# 6. Confidence and entropy
# ------------------------------------------------------------

for model in ["aam", "ecd"]:

    p = comparison[f"prob_positive_{model}"].to_numpy()

    comparison[f"confidence_{model}"] = np.maximum(p, 1-p)

    p_safe = np.clip(p, 1e-12, 1-1e-12)

    comparison[f"entropy_{model}"] = -(
        p_safe * np.log(p_safe)
        + (1-p_safe) * np.log(1-p_safe)
    )

# ------------------------------------------------------------
# 7. Metrics
# ------------------------------------------------------------

def evaluate_model(df, model):

    y = df["label"].astype(int).to_numpy()
    pred = df[f"prediction_{model}"].astype(int).to_numpy()
    prob = df[f"prob_positive_{model}"].astype(float).to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "model": model.upper(),
        "patients": len(df),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "sensitivity": float(recall_score(
            y, pred, zero_division=0
        )),
        "specificity": float(tn/(tn+fp)) if tn+fp else None,
        "precision": float(precision_score(
            y, pred, zero_division=0
        )),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "brier_score": float(brier_score_loss(y, prob))
    }

metrics = [
    evaluate_model(comparison, "ecd"),
    evaluate_model(comparison, "aam")
]

metrics_df = pd.DataFrame(metrics)

print("\n" + "=" * 72)
print("CROSS-MODEL METRICS")
print("=" * 72)

print(metrics_df.to_string(index=False))

# ------------------------------------------------------------
# 8. Confidence analysis by correctness
# ------------------------------------------------------------

confidence_rows = []

for model in ["ecd", "aam"]:

    for correct in [True, False]:

        subset = comparison[
            comparison[f"correct_{model}"] == correct
        ]

        confidence_rows.append({
            "model": model.upper(),
            "prediction_status": (
                "CORRECT" if correct else "INCORRECT"
            ),
            "patients": len(subset),
            "mean_confidence": (
                subset[f"confidence_{model}"].mean()
                if len(subset) else np.nan
            ),
            "mean_entropy": (
                subset[f"entropy_{model}"].mean()
                if len(subset) else np.nan
            )
        })

confidence_df = pd.DataFrame(confidence_rows)

print("\n" + "=" * 72)
print("CONFIDENCE ANALYSIS")
print("=" * 72)

print(confidence_df.to_string(index=False))

# ------------------------------------------------------------
# 9. Error analysis by actual class
# ------------------------------------------------------------

class_error_rows = []

for model in ["ecd", "aam"]:

    for label in [0, 1]:

        subset = comparison[comparison["label"] == label]

        pred_col = f"prediction_{model}"

        errors = subset[subset[pred_col] != label]

        class_error_rows.append({
            "model": model.upper(),
            "actual_class": label,
            "patients": len(subset),
            "errors": len(errors),
            "error_rate": (
                len(errors)/len(subset)
                if len(subset) else np.nan
            )
        })

class_error_df = pd.DataFrame(class_error_rows)

# ------------------------------------------------------------
# 10. Fold-wise comparison using AAM outer fold assignment
# ------------------------------------------------------------

fold_rows = []

if "fold" in comparison.columns:

    for fold in sorted(comparison["fold"].dropna().unique()):

        subset = comparison[comparison["fold"] == fold]

        for model in ["ecd", "aam"]:

            result = evaluate_model(subset, model)
            result["fold"] = int(fold)

            fold_rows.append(result)

fold_df = pd.DataFrame(fold_rows)

if len(fold_df):
    print("\n" + "=" * 72)
    print("FOLD-WISE MODEL COMPARISON")
    print("=" * 72)

    print(
        fold_df[
            [
                "fold", "model", "patients",
                "accuracy", "sensitivity",
                "specificity", "roc_auc"
            ]
        ].to_string(index=False)
    )

# ------------------------------------------------------------
# 11. Identify high-confidence errors
# ------------------------------------------------------------

high_confidence_errors = comparison[
    (
        (~comparison["correct_ecd"])
        & (comparison["confidence_ecd"] >= 0.80)
    )
    |
    (
        (~comparison["correct_aam"])
        & (comparison["confidence_aam"] >= 0.80)
    )
].copy()

# ------------------------------------------------------------
# 12. Save outputs
# ------------------------------------------------------------

comparison_path = OUTPUT / "step21i_patient_level_comparison.csv"
category_path = OUTPUT / "step21i_error_category_counts.csv"
metrics_path = OUTPUT / "step21i_model_metrics.csv"
confidence_path = OUTPUT / "step21i_confidence_analysis.csv"
class_error_path = OUTPUT / "step21i_class_error_analysis.csv"
fold_path = OUTPUT / "step21i_fold_comparison.csv"
high_error_path = OUTPUT / "step21i_high_confidence_errors.csv"
report_path = OUTPUT / "step21i_summary.json"

comparison.to_csv(comparison_path, index=False)
category_counts.to_csv(category_path, index=False)
metrics_df.to_csv(metrics_path, index=False)
confidence_df.to_csv(confidence_path, index=False)
class_error_df.to_csv(class_error_path, index=False)
fold_df.to_csv(fold_path, index=False)
high_confidence_errors.to_csv(high_error_path, index=False)

report = {
    "step": "21I",
    "status": "COMPLETED",
    "patients": len(comparison),
    "label_agreement": True,
    "ecd_source_file": str(ecd_path),
    "aam_source_file": str(AAM_FILE),
    "error_categories": {
        str(row["category"]): int(row["patients"])
        for _, row in category_counts.iterrows()
    },
    "model_metrics": metrics,
    "high_confidence_error_count": len(high_confidence_errors),
    "output_directory": str(OUTPUT)
}

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

# ------------------------------------------------------------
# 13. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("STEP 21I SUMMARY")
print("=" * 72)

print("Status: COMPLETED")
print("Matched patients:", len(comparison))
print("Both correct:", int(
    (comparison["error_category"] == "BOTH_CORRECT").sum()
))
print("Both wrong:", int(
    (comparison["error_category"] == "BOTH_WRONG").sum()
))
print("AAM only correct:", int(
    (comparison["error_category"] == "AAM_ONLY_CORRECT").sum()
))
print("ECD only correct:", int(
    (comparison["error_category"] == "ECD_ONLY_CORRECT").sum()
))
print("High-confidence errors:", len(high_confidence_errors))

print("\nOUTPUT DIRECTORY:")
print(OUTPUT)

print("\nSTEP 21I COMPLETED SUCCESSFULLY")