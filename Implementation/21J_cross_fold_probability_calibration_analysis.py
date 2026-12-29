
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss
)


# ============================================================
# STEP 21J - PROBABILITY, THRESHOLD AND CALIBRATION ANALYSIS
# ============================================================

PROJECT = Path(r"D:\RESEARCH HONORS\Implementation")

INPUT = (
    PROJECT
    / "results"
    / "model_development"
    / "step21_aam_mil"
    / "step21i_cross_model_failure_analysis"
    / "step21i_patient_level_comparison.csv"
)

OUTPUT = (
    PROJECT
    / "results"
    / "model_development"
    / "step21_aam_mil"
    / "step21j_probability_calibration_analysis"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def calculate_metrics(y, probability, threshold):

    prediction = (probability >= threshold).astype(int)

    tp = int(((y == 1) & (prediction == 1)).sum())
    tn = int(((y == 0) & (prediction == 0)).sum())
    fp = int(((y == 0) & (prediction == 1)).sum())
    fn = int(((y == 1) & (prediction == 0)).sum())

    return {
        "threshold": float(threshold),
        "patients": len(y),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, prediction)
        ),
        "sensitivity": float(recall_score(
            y, prediction, zero_division=0
        )),
        "specificity": float(
            tn / (tn + fp)
        ) if tn + fp else 0.0,
        "precision": float(precision_score(
            y, prediction, zero_division=0
        )),
        "f1": float(f1_score(
            y, prediction, zero_division=0
        ))
    }


def calibration_bins(y, probability, model, fold):

    data = pd.DataFrame({
        "label": y,
        "probability": probability
    })

    data["bin"] = pd.cut(
        data["probability"],
        bins=np.linspace(0, 1, 11),
        include_lowest=True
    )

    grouped = (
        data.groupby("bin", observed=False)
        .agg(
            patients=("label", "count"),
            mean_probability=("probability", "mean"),
            observed_positive_rate=("label", "mean")
        )
        .reset_index()
    )

    grouped["model"] = model
    grouped["fold"] = fold

    return grouped


def calculate_ece(y, probability, bins=10):

    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0

    for i in range(bins):

        if i == 0:
            mask = (
                (probability >= edges[i])
                & (probability <= edges[i + 1])
            )
        else:
            mask = (
                (probability > edges[i])
                & (probability <= edges[i + 1])
            )

        if mask.sum() == 0:
            continue

        confidence = probability[mask].mean()
        observed = y[mask].mean()

        ece += (
            mask.sum() / len(y)
        ) * abs(confidence - observed)

    return float(ece)


print("=" * 72)
print("STEP 21J - PROBABILITY AND CALIBRATION INVESTIGATION")
print("=" * 72)

require(INPUT.exists(), f"Input file missing: {INPUT}")

df = pd.read_csv(INPUT)

required = [
    "patient_id",
    "label",
    "fold",
    "prob_positive_ecd",
    "prob_positive_aam"
]

require(
    all(col in df.columns for col in required),
    "Required columns missing."
)

require(len(df) == 122, "Expected 122 patients.")
require(df["patient_id"].is_unique, "Duplicate patient IDs.")

df["label"] = df["label"].astype(int)
df["fold"] = df["fold"].astype(int)

y_all = df["label"].to_numpy()

models = {
    "ECD": "prob_positive_ecd",
    "AAM": "prob_positive_aam"
}

for name, column in models.items():

    df[column] = pd.to_numeric(df[column])

    require(
        df[column].between(0, 1).all(),
        f"Invalid probabilities for {name}"
    )


# ------------------------------------------------------------
# 1. Verify existing classification thresholds
# ------------------------------------------------------------

print("\n=== EXISTING PREDICTION VERIFICATION ===")

verification = []

for model, column in models.items():

    prediction_col = f"prediction_{model.lower()}"

    if prediction_col not in df.columns:
        continue

    calculated = (df[column] >= 0.5).astype(int)

    matches = (
        calculated.to_numpy()
        == df[prediction_col].astype(int).to_numpy()
    )

    verification.append({
        "model": model,
        "matches_at_0.5": int(matches.sum()),
        "mismatches_at_0.5": int((~matches).sum()),
        "total": len(df)
    })

    print(
        model,
        "| matches:", int(matches.sum()),
        "| mismatches:", int((~matches).sum())
    )

verification_df = pd.DataFrame(verification)


# ------------------------------------------------------------
# 2. Probability distribution by actual class and fold
# ------------------------------------------------------------

distribution_rows = []

for model, column in models.items():

    for fold in sorted(df["fold"].unique()):

        fold_df = df[df["fold"] == fold]

        for label in [0, 1]:

            subset = fold_df[fold_df["label"] == label]

            p = subset[column].to_numpy()

            distribution_rows.append({
                "model": model,
                "fold": int(fold),
                "actual_class": label,
                "patients": len(subset),
                "mean_probability": float(p.mean()),
                "median_probability": float(np.median(p)),
                "std_probability": float(p.std()),
                "min_probability": float(p.min()),
                "max_probability": float(p.max()),
                "below_0.5": int((p < 0.5).sum()),
                "at_or_above_0.5": int((p >= 0.5).sum())
            })

distribution_df = pd.DataFrame(distribution_rows)

print("\n=== PROBABILITY DISTRIBUTIONS ===")
print(distribution_df.to_string(index=False))


# ------------------------------------------------------------
# 3. Pooled threshold sweep
# ------------------------------------------------------------

threshold_rows = []

for model, column in models.items():

    probability = df[column].to_numpy()

    for threshold in THRESHOLDS:

        result = calculate_metrics(
            y_all,
            probability,
            threshold
        )

        result["model"] = model
        result["scope"] = "POOLED_OOF_EXPLORATORY"

        threshold_rows.append(result)

threshold_df = pd.DataFrame(threshold_rows)

print("\n=== POOLED THRESHOLD SWEEP ===")

print(
    threshold_df[
        [
            "model", "threshold", "accuracy",
            "sensitivity", "specificity",
            "precision", "f1"
        ]
    ].to_string(index=False)
)


# ------------------------------------------------------------
# 4. Fold-specific threshold sweep
# ------------------------------------------------------------

fold_threshold_rows = []

for fold in sorted(df["fold"].unique()):

    fold_df = df[df["fold"] == fold]

    y = fold_df["label"].to_numpy()

    for model, column in models.items():

        probability = fold_df[column].to_numpy()

        for threshold in THRESHOLDS:

            result = calculate_metrics(
                y,
                probability,
                threshold
            )

            result["model"] = model
            result["fold"] = int(fold)

            fold_threshold_rows.append(result)

fold_threshold_df = pd.DataFrame(fold_threshold_rows)


# ------------------------------------------------------------
# 5. Calibration metrics
# ------------------------------------------------------------

calibration_rows = []
bin_frames = []

for model, column in models.items():

    probability = df[column].to_numpy()

    calibration_rows.append({
        "model": model,
        "patients": len(df),
        "brier_score": float(
            brier_score_loss(y_all, probability)
        ),
        "ece_10_bins": calculate_ece(
            y_all, probability
        ),
        "roc_auc": float(
            roc_auc_score(y_all, probability)
        )
    })

    bins = calibration_bins(
        y_all,
        probability,
        model,
        "POOLED"
    )

    bin_frames.append(bins)

    for fold in sorted(df["fold"].unique()):

        fold_df = df[df["fold"] == fold]

        y = fold_df["label"].to_numpy()
        p = fold_df[column].to_numpy()

        calibration_rows.append({
            "model": model,
            "patients": len(fold_df),
            "brier_score": float(
                brier_score_loss(y, p)
            ),
            "ece_10_bins": calculate_ece(y, p),
            "roc_auc": float(
                roc_auc_score(y, p)
            ),
            "fold": int(fold)
        })

calibration_df = pd.DataFrame(calibration_rows)

bins_df = pd.concat(bin_frames, ignore_index=True)

print("\n=== CALIBRATION SUMMARY ===")
print(calibration_df.to_string(index=False))


# ------------------------------------------------------------
# 6. Fold-level prediction behaviour
# ------------------------------------------------------------

fold_behaviour = []

for fold in sorted(df["fold"].unique()):

    fold_df = df[df["fold"] == fold]

    for model, column in models.items():

        p = fold_df[column].to_numpy()

        fold_behaviour.append({
            "fold": int(fold),
            "model": model,
            "patients": len(fold_df),
            "predicted_positive_at_0.5": int((p >= 0.5).sum()),
            "predicted_negative_at_0.5": int((p < 0.5).sum()),
            "mean_probability": float(p.mean()),
            "mean_probability_actual_positive": float(
                fold_df.loc[
                    fold_df["label"] == 1, column
                ].mean()
            ),
            "mean_probability_actual_negative": float(
                fold_df.loc[
                    fold_df["label"] == 0, column
                ].mean()
            )
        })

fold_behaviour_df = pd.DataFrame(fold_behaviour)

print("\n=== FOLD PREDICTION BEHAVIOUR ===")
print(fold_behaviour_df.to_string(index=False))


# ------------------------------------------------------------
# 7. Save all results
# ------------------------------------------------------------

outputs = {
    "threshold_verification.csv": verification_df,
    "probability_distribution.csv": distribution_df,
    "pooled_threshold_sweep.csv": threshold_df,
    "fold_threshold_sweep.csv": fold_threshold_df,
    "calibration_metrics.csv": calibration_df,
    "calibration_bins.csv": bins_df,
    "fold_prediction_behaviour.csv": fold_behaviour_df
}

for filename, data in outputs.items():

    data.to_csv(
        OUTPUT / filename,
        index=False
    )


summary = {
    "step": "21J",
    "status": "COMPLETED",
    "patients": len(df),
    "models": ["ECD", "AAM"],
    "thresholds_explored": THRESHOLDS.tolist(),
    "warning": (
        "Threshold sweep is exploratory. "
        "Do not report an optimized OOF threshold "
        "as independently validated performance."
    ),
    "output_directory": str(OUTPUT)
}

with open(
    OUTPUT / "step21j_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)


print("\n" + "=" * 72)
print("STEP 21J SUMMARY")
print("=" * 72)

print("Status: COMPLETED")
print("Patients:", len(df))
print("Models:", len(models))
print("Thresholds explored:", len(THRESHOLDS))
print("Output:", OUTPUT)

print("\nSTEP 21J COMPLETED SUCCESSFULLY")
