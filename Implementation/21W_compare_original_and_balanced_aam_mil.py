
from pathlib import Path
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
    log_loss
)

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

ORIGINAL_DIR = (
    ROOT / "results/model_development/step21_aam_mil/"
    "step21g_training/predictions"
)

BALANCED_FILE = (
    ROOT / "results/model_development/step21_aam_mil/"
    "step21v_class_balanced_training/predictions/"
    "aam_mil_balanced_final_oof_predictions.csv"
)

OUT = (
    ROOT / "results/model_development/step21_aam_mil/"
    "step21w_balanced_comparison"
)

OUT.mkdir(parents=True, exist_ok=True)


def load_original():
    files = [
        ORIGINAL_DIR / f"aam_mil_fold_{k}_test_predictions.csv"
        for k in range(1, 6)
    ]

    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing original prediction files:\n" +
            "\n".join(missing)
        )

    df = pd.concat(
        [pd.read_csv(p, dtype={"patient_id": str}) for p in files],
        ignore_index=True
    )

    return df


def find_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col

    raise KeyError(
        f"Could not find {description}. "
        f"Available columns: {list(df.columns)}"
    )


def standardize(df, model_name):
    df = df.copy()

    prob_col = find_column(
        df,
        ["probability_positive", "prob_positive", "prob", "p_positive"],
        "positive probability"
    )

    pred_col = find_column(
        df,
        ["prediction", "predicted_label", "pred"],
        "predicted label"
    )

    required = ["patient_id", "label"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")

    result = pd.DataFrame({
        "patient_id": df["patient_id"].astype(str),
        "label": df["label"].astype(int),
        "probability": df[prob_col].astype(float),
        "prediction": df[pred_col].astype(int)
    })

    if "fold" in df.columns:
        result["fold"] = df["fold"].astype(int)

    if result["patient_id"].duplicated().any():
        raise ValueError(
            f"{model_name}: duplicate patient IDs detected."
        )

    if not result["probability"].between(0, 1).all():
        raise ValueError(
            f"{model_name}: invalid probability values."
        )

    expected = (result["probability"] >= 0.5).astype(int)
    mismatch = int((expected != result["prediction"]).sum())

    print(f"\n{model_name} prediction-threshold mismatches: {mismatch}")

    return result


def calculate_metrics(df, name):
    y = df["label"].to_numpy()
    p = df["probability"].to_numpy()
    pred = df["prediction"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "patients": len(df),
        "positive_patients": int(y.sum()),
        "negative_patients": int((y == 0).sum()),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / max(tn + fp, 1),
        "precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y, p),
        "PR_AUC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "LogLoss": log_loss(y, p, labels=[0, 1])
    }


print("=" * 72)
print("STEP 21W - ORIGINAL vs CLASS-BALANCED AAM-MIL")
print("=" * 72)

original_raw = load_original()

if not BALANCED_FILE.exists():
    raise FileNotFoundError(BALANCED_FILE)

balanced_raw = pd.read_csv(
    BALANCED_FILE,
    dtype={"patient_id": str}
)

original = standardize(original_raw, "Original AAM-MIL")
balanced = standardize(balanced_raw, "Balanced AAM-MIL")

print("\nOriginal patients:", len(original))
print("Balanced patients:", len(balanced))

if len(original) != 122 or len(balanced) != 122:
    raise ValueError("Expected exactly 122 OOF patients per model.")

if set(original.patient_id) != set(balanced.patient_id):
    raise ValueError("Patient ID sets do not match.")

original = original.sort_values("patient_id").reset_index(drop=True)
balanced = balanced.sort_values("patient_id").reset_index(drop=True)

if not np.array_equal(
    original["label"].to_numpy(),
    balanced["label"].to_numpy()
):
    raise ValueError("Patient labels do not match.")

comparison = pd.DataFrame([
    calculate_metrics(original, "Original AAM-MIL"),
    calculate_metrics(balanced, "Class-Balanced AAM-MIL")
])

print("\n=== POOLED OOF COMPARISON ===")
print(comparison.to_string(index=False))

comparison.to_csv(
    OUT / "step21w_pooled_metrics.csv",
    index=False
)

# Patient-level prediction changes
patients = original.merge(
    balanced,
    on="patient_id",
    suffixes=("_original", "_balanced")
)

patients["prediction_changed"] = (
    patients.prediction_original != patients.prediction_balanced
)

patients["original_correct"] = (
    patients.prediction_original == patients.label_original
)

patients["balanced_correct"] = (
    patients.prediction_balanced == patients.label_balanced
)

patients["improved"] = (
    ~patients.original_correct & patients.balanced_correct
)

patients["regressed"] = (
    patients.original_correct & ~patients.balanced_correct
)

patients.to_csv(
    OUT / "step21w_patient_level_changes.csv",
    index=False
)

print("\n=== PATIENT-LEVEL CHANGES ===")
print("Changed predictions:", int(patients.prediction_changed.sum()))
print("Previously wrong, now correct:", int(patients.improved.sum()))
print("Previously correct, now wrong:", int(patients.regressed.sum()))

# Fold-wise metrics
if "fold_original" in patients.columns:
    fold_col = "fold_original"
elif "fold" in patients.columns:
    fold_col = "fold"
else:
    fold_col = None

if fold_col:
    fold_rows = []

    for fold in sorted(patients[fold_col].dropna().unique()):
        g = patients[patients[fold_col] == fold]

        for model, pred_col, prob_col in [
            ("Original AAM-MIL",
             "prediction_original", "probability_original"),
            ("Class-Balanced AAM-MIL",
             "prediction_balanced", "probability_balanced")
        ]:
            temp = pd.DataFrame({
                "label": g["label_original"],
                "prediction": g[pred_col],
                "probability": g[prob_col]
            })

            row = calculate_metrics(temp, model)
            row["fold"] = int(fold)
            fold_rows.append(row)

    fold_results = pd.DataFrame(fold_rows)
    fold_results.to_csv(
        OUT / "step21w_fold_metrics.csv",
        index=False
    )

    print("\n=== FOLD-WISE METRICS ===")
    print(
        fold_results[
            ["fold", "model", "accuracy", "sensitivity",
             "specificity", "balanced_accuracy", "ROC_AUC"]
        ].to_string(index=False)
    )

print("\nReports saved to:")
print(OUT)
print("\nSTEP 21W COMPLETED")
