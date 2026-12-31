
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)


# ============================================================
# STEP 21L — VALIDATION RELIABILITY AND CALIBRATION ANALYSIS
# Analysis only. No training.
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step21_aam_mil"
    / "step21k_validation_inference"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step21_aam_mil"
    / "step21l_validation_reliability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]
THRESHOLD = 0.50
ECE_BINS = 5
EPS = 1e-12


# ============================================================
# 1. EXPECTED CALIBRATION ERROR
# ============================================================

def calculate_ece(y_true, probabilities, bins=5):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(
        probabilities, dtype=float
    )

    bin_edges = np.linspace(0.0, 1.0, bins + 1)

    ece = 0.0
    details = []

    for index in range(bins):

        lower = bin_edges[index]
        upper = bin_edges[index + 1]

        if index == bins - 1:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        confidence = float(
            probabilities[mask].mean()
        )

        observed_frequency = float(
            y_true[mask].mean()
        )

        contribution = (
            count / len(y_true)
        ) * abs(
            confidence - observed_frequency
        )

        ece += contribution

        details.append({

            "bin": index + 1,
            "lower": float(lower),
            "upper": float(upper),
            "count": count,
            "mean_probability": confidence,
            "observed_positive_frequency": (
                observed_frequency
            ),
            "ece_contribution": float(contribution)
        })

    return float(ece), details


# ============================================================
# 2. VALIDATION METRICS
# ============================================================

def evaluate_predictions(
    df,
    model_name,
    fold_name
):

    y_true = df["label"].to_numpy(dtype=int)

    probabilities = (
        df["probability_positive"]
        .to_numpy(dtype=float)
    )

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            f"Non-finite probabilities: {model_name}, {fold_name}"
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise RuntimeError(
            f"Invalid probability range: {model_name}, {fold_name}"
        )

    if len(np.unique(y_true)) != 2:
        raise RuntimeError(
            f"Both classes are required: {model_name}, {fold_name}"
        )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    ece, ece_details = calculate_ece(
        y_true,
        probabilities,
        bins=ECE_BINS
    )

    result = {

        "model": model_name,
        "fold": fold_name,

        "n_patients": int(len(df)),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),

        "threshold": THRESHOLD,

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true, predictions
            )
        ),

        "sensitivity": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "specificity": float(
            tn / (tn + fp)
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true, probabilities
            )
        ),

        "pr_auc": float(
            average_precision_score(
                y_true, probabilities
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y_true, probabilities
            )
        ),

        "log_loss": float(
            log_loss(
                y_true,
                np.clip(
                    probabilities,
                    EPS,
                    1.0 - EPS
                ),
                labels=[0, 1]
            )
        ),

        "ece_5_bins": ece,

        "positive_probability_mean": float(
            probabilities[y_true == 1].mean()
        ),

        "negative_probability_mean": float(
            probabilities[y_true == 0].mean()
        ),

        "positive_probability_std": float(
            probabilities[y_true == 1].std()
        ),

        "negative_probability_std": float(
            probabilities[y_true == 0].std()
        ),

        "positive_probability_min": float(
            probabilities[y_true == 1].min()
        ),

        "positive_probability_max": float(
            probabilities[y_true == 1].max()
        ),

        "negative_probability_min": float(
            probabilities[y_true == 0].min()
        ),

        "negative_probability_max": float(
            probabilities[y_true == 0].max()
        ),

        "positive_predictions": int(
            predictions.sum()
        ),

        "negative_predictions": int(
            (predictions == 0).sum()
        )
    }

    return result, ece_details


# ============================================================
# 3. LOAD AND NORMALIZE MODEL PREDICTIONS
# ============================================================

def load_model_predictions(path, model_name):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "fold",
        "patient_id",
        "label",
        "probability_positive"
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{model_name}: missing columns {sorted(missing)}"
        )

    df["fold"] = df["fold"].astype(int)
    df["patient_id"] = df["patient_id"].astype(str)
    df["label"] = df["label"].astype(int)

    if not df["label"].isin([0, 1]).all():
        raise RuntimeError(
            f"{model_name}: labels must be 0 or 1"
        )

    if df.duplicated(
        subset=["fold", "patient_id"]
    ).any():
        raise RuntimeError(
            f"{model_name}: duplicate fold-patient records"
        )

    df["probability_positive"] = pd.to_numeric(
        df["probability_positive"],
        errors="raise"
    )

    return df


# ============================================================
# 4. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("STEP 21L — VALIDATION RELIABILITY ANALYSIS")
    print("=" * 75)

    ecd_path = (
        INPUT_DIR /
        "ecd_all_folds_validation_predictions.csv"
    )

    aam_path = (
        INPUT_DIR /
        "aam_all_folds_validation_predictions.csv"
    )

    ecd_df = load_model_predictions(
        ecd_path, "ECD-MIL"
    )

    aam_df = load_model_predictions(
        aam_path, "AAM-MIL"
    )

    print("\nInput verification:")
    print("ECD records:", len(ecd_df))
    print("AAM records:", len(aam_df))

    if len(ecd_df) != 75 or len(aam_df) != 75:
        raise RuntimeError(
            "Expected 75 validation records per model."
        )

    all_metrics = []
    all_calibration_details = []
    all_probability_details = []

    # --------------------------------------------------------
    # Per-fold evaluation
    # --------------------------------------------------------

    for model_name, df in [
        ("ECD-MIL", ecd_df),
        ("AAM-MIL", aam_df)
    ]:

        print("\n" + "=" * 75)
        print(model_name)
        print("=" * 75)

        for fold in FOLDS:

            fold_df = df[
                df["fold"] == fold
            ].copy()

            if len(fold_df) != 15:
                raise RuntimeError(
                    f"{model_name}, fold {fold}: "
                    f"expected 15 records, found {len(fold_df)}"
                )

            metrics, calibration = evaluate_predictions(
                fold_df,
                model_name,
                fold
            )

            all_metrics.append(metrics)

            for item in calibration:

                item["model"] = model_name
                item["fold"] = fold

                all_calibration_details.append(item)

            all_probability_details.append({

                "model": model_name,
                "fold": fold,

                "n": len(fold_df),

                "positive_mean": metrics[
                    "positive_probability_mean"
                ],

                "negative_mean": metrics[
                    "negative_probability_mean"
                ],

                "positive_std": metrics[
                    "positive_probability_std"
                ],

                "negative_std": metrics[
                    "negative_probability_std"
                ],

                "positive_min": metrics[
                    "positive_probability_min"
                ],

                "positive_max": metrics[
                    "positive_probability_max"
                ],

                "negative_min": metrics[
                    "negative_probability_min"
                ],

                "negative_max": metrics[
                    "negative_probability_max"
                ]
            })

            print(
                f"\nFold {fold}: "
                f"Accuracy={metrics['accuracy']:.4f}, "
                f"Sensitivity={metrics['sensitivity']:.4f}, "
                f"Specificity={metrics['specificity']:.4f}, "
                f"AUC={metrics['roc_auc']:.4f}, "
                f"Brier={metrics['brier_score']:.4f}, "
                f"ECE={metrics['ece_5_bins']:.4f}"
            )

    # --------------------------------------------------------
    # Save per-fold metrics
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(all_metrics)

    metrics_path = (
        OUTPUT_DIR /
        "step21l_fold_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    # --------------------------------------------------------
    # Save calibration bin details
    # --------------------------------------------------------

    calibration_df = pd.DataFrame(
        all_calibration_details
    )

    calibration_df.to_csv(
        OUTPUT_DIR /
        "step21l_calibration_bin_details.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save probability distribution details
    # --------------------------------------------------------

    probability_df = pd.DataFrame(
        all_probability_details
    )

    probability_df.to_csv(
        OUTPUT_DIR /
        "step21l_probability_distribution.csv",
        index=False
    )

    # --------------------------------------------------------
    # Descriptive fold-level averages
    # Do not interpret as pooled independent validation.
    # --------------------------------------------------------

    summary_rows = []

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "roc_auc",
        "pr_auc",
        "brier_score",
        "log_loss",
        "ece_5_bins"
    ]

    for model_name in ["ECD-MIL", "AAM-MIL"]:

        subset = metrics_df[
            metrics_df["model"] == model_name
        ]

        row = {
            "model": model_name,
            "folds": len(subset)
        }

        for column in metric_columns:

            row[column + "_mean"] = float(
                subset[column].mean()
            )

            row[column + "_std"] = float(
                subset[column].std(ddof=1)
            )

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        OUTPUT_DIR /
        "step21l_fold_metric_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Repeated patient audit
    # --------------------------------------------------------

    repeated_rows = []

    for model_name, df in [
        ("ECD-MIL", ecd_df),
        ("AAM-MIL", aam_df)
    ]:

        counts = (
            df.groupby("patient_id")
            .size()
            .reset_index(name="validation_appearances")
        )

        counts["model"] = model_name

        repeated_rows.append(counts)

    repeated_df = pd.concat(
        repeated_rows,
        ignore_index=True
    )

    repeated_df.to_csv(
        OUTPUT_DIR /
        "step21l_repeated_patient_audit.csv",
        index=False
    )

    # --------------------------------------------------------
    # JSON summary
    # --------------------------------------------------------

    summary = {

        "step": "21L",

        "purpose": (
            "Fold-wise validation reliability and calibration analysis"
        ),

        "training_performed": False,

        "checkpoints_modified": False,

        "outer_test_predictions_used": False,

        "threshold": THRESHOLD,

        "ece_bins": ECE_BINS,

        "ecd_validation_records": len(ecd_df),

        "aam_validation_records": len(aam_df),

        "fold_metric_summary": summary_rows,

        "important_limitation": (
            "Validation patient sets differ between models. "
            "Fold-wise results are descriptive. "
            "Validation records may repeat patients across folds. "
            "Calibration estimates are uncertain because each "
            "fold contains only 15 patients."
        ),

        "output_directory": str(OUTPUT_DIR),

        "status": "COMPLETED"
    }

    with open(
        OUTPUT_DIR / "step21l_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Display summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FOLD-WISE METRIC SUMMARY")
    print("=" * 75)

    display_columns = [
        "model",
        "accuracy_mean",
        "sensitivity_mean",
        "specificity_mean",
        "roc_auc_mean",
        "brier_score_mean",
        "ece_5_bins_mean"
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 75)
    print("STEP 21L COMPLETED")
    print("=" * 75)

    print("Output directory:")
    print(OUTPUT_DIR)

    print("\nFiles generated:")
    for path in sorted(OUTPUT_DIR.glob("*")):
        print(" -", path.name)


if __name__ == "__main__":
    main()
