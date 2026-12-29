"""
ECD-MIL STEP 20E
OOF PREDICTION AND UNCERTAINTY ANALYSIS

Purpose
-------
Analyse the existing five-fold out-of-fold predictions from Step 20D.

The script:
1. Validates patient-level OOF predictions.
2. Calculates overall and fold-wise classification metrics.
3. Compares uncertainty measures for correct and incorrect predictions.
4. Identifies false negatives and false positives.
5. Calculates risk-coverage curves and AURC.
6. Performs a descriptive threshold sweep.
7. Evaluates probability calibration.
8. Saves CSV, JSON and PNG outputs.

Important
---------
- Does NOT retrain ECD-MIL.
- Does NOT modify model checkpoints.
- Does NOT regenerate fold assignments.
- Does NOT tune a threshold using held-out labels.
- All results are exploratory OOF analyses.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
)

from scipy.stats import spearmanr

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT_PATH = (
    ROOT
    / "results"
    / "model_development"
    / "step20d_ecd_mil_training"
    / "ecd_mil_oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20e_oof_uncertainty_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSIFICATION_THRESHOLD = 0.5

ECE_BINS = 10

RISK_COVERAGE_POINTS = 101

UNCERTAINTY_COLUMNS = {
    "insufficiency": [
        "insufficiency",
        "uncertainty_insufficiency",
        "u_insufficiency",
        "insufficiency_uncertainty",
    ],
    "conflict": [
        "conflict",
        "uncertainty_conflict",
        "u_conflict",
        "conflict_uncertainty",
    ],
    "raw_jsd": [
        "raw_jsd",
        "jsd",
        "raw_directional_jsd",
    ],
    "attention_entropy": [
        "attention_entropy",
        "entropy_attention",
        "attention_distribution_entropy",
    ],
    "total_evidence": [
        "total_evidence",
        "evidence_total",
        "patient_total_evidence",
        "evidence_strength",
    ],
}

# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def normalize_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
    )

def resolve_column(df, aliases, required=True):

    lookup = {
        normalize_name(column): column
        for column in df.columns
    }

    for alias in aliases:

        key = normalize_name(alias)

        if key in lookup:
            return lookup[key]

    if required:

        raise ValueError(
            "\nRequired column could not be found.\n"
            f"Expected one of: {aliases}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None

def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, list):

        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, tuple):

        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):

        if not np.isfinite(value):
            return None

        return float(value)

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if pd.isna(value):
        return None

    return value

def save_json(data, path):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_safe(data),
            file,
            indent=4,
        )

def safe_auc(y_true, scores):

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    if len(np.unique(y_true)) < 2:
        return np.nan

    return float(
        roc_auc_score(
            y_true,
            scores,
        )
    )

def safe_spearman(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    if valid.sum() < 3:
        return {
            "rho": None,
            "p_value": None,
            "n": int(valid.sum()),
        }

    result = spearmanr(
        x[valid],
        y[valid],
    )

    return {
        "rho": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(valid.sum()),
    }

# ============================================================
# 3. EXPECTED CALIBRATION ERROR
# ============================================================

def calculate_ece(
    y_true,
    probabilities,
    bins=10,
):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    boundaries = np.linspace(
        0.0,
        1.0,
        bins + 1,
    )

    ece = 0.0

    records = []

    for index in range(bins):

        lower = boundaries[index]
        upper = boundaries[index + 1]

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
            count
            / len(y_true)
            * abs(
                confidence
                - observed_frequency
            )
        )

        ece += contribution

        records.append({
            "bin": index + 1,
            "lower": float(lower),
            "upper": float(upper),
            "count": count,
            "mean_probability": confidence,
            "observed_positive_frequency": (
                observed_frequency
            ),
            "ece_contribution": float(
                contribution
            ),
        })

    return float(ece), records

# ============================================================
# 4. CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.5,
):

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    ece, _ = calculate_ece(
        y_true,
        probabilities,
        bins=ECE_BINS,
    )

    return {
        "patients": int(len(y_true)),
        "threshold": float(threshold),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "sensitivity": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "specificity": float(
            tn / (tn + fp)
            if (tn + fp) > 0
            else np.nan
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "roc_auc": safe_auc(
            y_true,
            probabilities,
        ),

        "brier_score": float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        ),

        "log_loss": float(
            log_loss(
                y_true,
                np.clip(
                    probabilities,
                    1e-7,
                    1 - 1e-7,
                ),
                labels=[0, 1],
            )
        ),

        "ece": float(ece),
    }

# ============================================================
# 5. RISK-COVERAGE ANALYSIS
# ============================================================

def risk_coverage_analysis(
    y_true,
    predictions,
    uncertainty,
    measure_name,
):

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    predictions = np.asarray(
        predictions,
        dtype=int,
    )

    uncertainty = np.asarray(
        uncertainty,
        dtype=float,
    )

    valid = (
        np.isfinite(uncertainty)
    )

    y_true = y_true[valid]
    predictions = predictions[valid]
    uncertainty = uncertainty[valid]

    if len(y_true) == 0:

        raise ValueError(
            f"No valid values for {measure_name}"
        )

    # Lower uncertainty is retained first.
    order = np.argsort(
        uncertainty,
        kind="mergesort",
    )

    y_sorted = y_true[order]
    pred_sorted = predictions[order]

    points = []

    total = len(y_sorted)

    for retained in range(
        1,
        total + 1,
    ):

        retained_true = y_sorted[:retained]
        retained_pred = pred_sorted[:retained]

        risk = float(
            np.mean(
                retained_true
                != retained_pred
            )
        )

        coverage = (
            retained / total
        )

        points.append({
            "coverage": float(coverage),
            "risk": risk,
            "retained_patients": int(retained),
        })

    # Correct NumPy API: trapezoid.
    aurc = float(
        np.trapezoid(
            [item["risk"] for item in points],
            [item["coverage"] for item in points],
        )
    )

    curve = pd.DataFrame(points)

    curve.insert(
        0,
        "uncertainty_measure",
        measure_name,
    )

    return {
        "measure": measure_name,
        "patients": int(total),
        "aurc": aurc,
        "curve": curve,
    }

# ============================================================
# 6. LOAD AND STANDARDIZE OOF DATA
# ============================================================

def load_oof_predictions():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"OOF prediction file not found:\n"
            f"{INPUT_PATH}"
        )

    df = pd.read_csv(
        INPUT_PATH
    )

    if df.empty:

        raise ValueError(
            "OOF prediction file is empty."
        )

    print(
        f"Validated input rows: {len(df)}"
    )

    # --------------------------------------------------------
    # Resolve required columns
    # --------------------------------------------------------

    column_map = {

        "patient_id": resolve_column(
            df,
            [
                "patient_id",
                "case_id",
                "case_uid",
                "patient",
                "subject_id",
            ],
        ),

        "label": resolve_column(
            df,
            [
                "label",
                "true_label",
                "ground_truth",
                "target",
                "y_true",
            ],
        ),

        "probability": resolve_column(
            df,
            [
                "probability_positive",
                "probability",
                "positive_probability",
                "predicted_probability",
                "prob_pos",
                "y_probability",
            ],
        ),

        "fold": resolve_column(
            df,
            [
                "fold",
                "fold_id",
                "test_fold",
            ],
            required=False,
        ),

        "cohort": resolve_column(
            df,
            [
                "cohort",
                "dataset",
                "source",
            ],
            required=False,
        ),
    }

    # --------------------------------------------------------
    # Resolve uncertainty columns
    # --------------------------------------------------------

    uncertainty_map = {}

    for measure, aliases in UNCERTAINTY_COLUMNS.items():

        uncertainty_map[measure] = resolve_column(
            df,
            aliases,
            required=False,
        )

    print("\nResolved columns:")

    for name, column in column_map.items():
        print(f"  {name}: {column}")

    print("\nUncertainty columns:")

    for name, column in uncertainty_map.items():
        print(f"  {name}: {column}")

    missing_uncertainty = [
        name
        for name, column in uncertainty_map.items()
        if column is None
    ]

    if missing_uncertainty:

        raise ValueError(
            "\nMissing expected uncertainty columns: "
            f"{missing_uncertainty}\n"
            "Available columns:\n"
            f"{list(df.columns)}"
        )

    # --------------------------------------------------------
    # Standardized working dataframe
    # --------------------------------------------------------

    data = pd.DataFrame()

    data["patient_id"] = (
        df[column_map["patient_id"]]
        .astype(str)
        .str.strip()
    )

    data["label"] = pd.to_numeric(
        df[column_map["label"]],
        errors="coerce",
    )

    data["probability_positive"] = pd.to_numeric(
        df[column_map["probability"]],
        errors="coerce",
    )

    if column_map["fold"] is not None:

        data["fold"] = pd.to_numeric(
            df[column_map["fold"]],
            errors="coerce",
        )

    else:

        data["fold"] = np.nan

    if column_map["cohort"] is not None:

        data["cohort"] = (
            df[column_map["cohort"]]
            .astype(str)
        )

    else:

        data["cohort"] = "UNKNOWN"

    for measure, source_column in uncertainty_map.items():

        data[measure] = pd.to_numeric(
            df[source_column],
            errors="coerce",
        )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if data["patient_id"].isna().any():

        raise ValueError(
            "Missing patient identifiers."
        )

    if data["patient_id"].duplicated().any():

        duplicates = data.loc[
            data["patient_id"].duplicated(
                keep=False
            ),
            "patient_id",
        ].tolist()

        raise ValueError(
            "Duplicate patient-level OOF predictions:\n"
            f"{duplicates}"
        )

    if data["label"].isna().any():

        raise ValueError(
            "Missing or non-numeric labels."
        )

    data["label"] = data["label"].astype(int)

    if not set(
        data["label"].unique()
    ).issubset({0, 1}):

        raise ValueError(
            "Labels must be binary 0/1."
        )

    if data["probability_positive"].isna().any():

        raise ValueError(
            "Missing or invalid positive probabilities."
        )

    probabilities = (
        data["probability_positive"]
        .to_numpy(dtype=float)
    )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Non-finite predicted probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Predicted probabilities must lie in [0, 1]."
        )

    for measure in UNCERTAINTY_COLUMNS:

        values = data[measure].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Non-finite values in {measure}."
            )

    data["prediction"] = (
        data["probability_positive"]
        >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    data["correct"] = (
        data["prediction"]
        == data["label"]
    )

    data["error"] = (
        ~data["correct"]
    ).astype(int)

    if len(data) != 122:

        warnings.warn(
            f"Expected 122 OOF patients; found {len(data)}."
        )

    if data["label"].nunique() < 2:

        raise ValueError(
            "Both classes are required for analysis."
        )

    return data

# ============================================================
# 7. FOLD-WISE METRICS
# ============================================================

def foldwise_metrics(data):

    records = []

    valid_folds = (
        data["fold"]
        .dropna()
        .unique()
    )

    for fold in sorted(valid_folds):

        part = data[
            data["fold"] == fold
        ]

        if part.empty:
            continue

        metrics = calculate_metrics(
            part["label"],
            part["probability_positive"],
            CLASSIFICATION_THRESHOLD,
        )

        metrics["fold"] = int(fold)

        records.append(metrics)

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records)

    columns = [
        "fold",
        "patients",
        "threshold",
        "tn",
        "fp",
        "fn",
        "tp",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
        "roc_auc",
        "brier_score",
        "log_loss",
        "ece",
    ]

    return result[columns]

# ============================================================
# 8. UNCERTAINTY COMPARISON
# ============================================================

def uncertainty_comparison(data):

    records = []

    y_error = data["error"].to_numpy(
        dtype=int
    )

    for measure in UNCERTAINTY_COLUMNS:

        values = data[measure].to_numpy(
            dtype=float
        )

        correct_values = values[
            data["correct"].to_numpy()
        ]

        incorrect_values = values[
            data["error"].to_numpy() == 1
        ]

        records.append({

            "uncertainty_measure": measure,

            "correct_n": int(
                len(correct_values)
            ),

            "incorrect_n": int(
                len(incorrect_values)
            ),

            "correct_mean": float(
                np.mean(correct_values)
            ),

            "incorrect_mean": float(
                np.mean(incorrect_values)
            ),

            "correct_median": float(
                np.median(correct_values)
            ),

            "incorrect_median": float(
                np.median(incorrect_values)
            ),

            "error_detection_auroc": safe_auc(
                y_error,
                values,
            ),

            "spearman_with_error": safe_spearman(
                values,
                y_error,
            ),
        })

    return pd.DataFrame(records)

# ============================================================
# 9. FALSE NEGATIVES AND FALSE POSITIVES
# ============================================================

def error_case_tables(data):

    columns = [
        "fold",
        "patient_id",
        "cohort",
        "label",
        "prediction",
        "probability_positive",
        "total_evidence",
        "insufficiency",
        "conflict",
        "raw_jsd",
        "attention_entropy",
    ]

    if "slice_count" in data.columns:
        columns.append("slice_count")

    false_negatives = data[
        (data["label"] == 1)
        & (data["prediction"] == 0)
    ].copy()

    false_positives = data[
        (data["label"] == 0)
        & (data["prediction"] == 1)
    ].copy()

    available_fn_columns = [
        col
        for col in columns
        if col in false_negatives.columns
    ]

    available_fp_columns = [
        col
        for col in columns
        if col in false_positives.columns
    ]

    false_negatives = false_negatives[
        available_fn_columns
    ].sort_values(
        "probability_positive"
    )

    false_positives = false_positives[
        available_fp_columns
    ].sort_values(
        "probability_positive",
        ascending=False,
    )

    return false_negatives, false_positives

# ============================================================
# 10. DESCRIPTIVE THRESHOLD SWEEP
# ============================================================

def threshold_sweep(data):

    y_true = data["label"].to_numpy(
        dtype=int
    )

    probabilities = (
        data["probability_positive"]
        .to_numpy(dtype=float)
    )

    records = []

    thresholds = np.round(
        np.arange(
            0.05,
            0.951,
            0.025,
        ),
        3,
    )

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        records.append({

            "threshold": float(threshold),

            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),

            "accuracy": float(
                accuracy_score(
                    y_true,
                    predictions,
                )
            ),

            "sensitivity": float(
                tp / (tp + fn)
                if (tp + fn) > 0
                else np.nan
            ),

            "specificity": float(
                tn / (tn + fp)
                if (tn + fp) > 0
                else np.nan
            ),

            "precision": float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),

            "f1": float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),
        })

    return pd.DataFrame(records)

# ============================================================
# 11. CALIBRATION TABLE
# ============================================================

def calibration_analysis(data):

    ece, records = calculate_ece(
        data["label"],
        data["probability_positive"],
        bins=ECE_BINS,
    )

    return (
        pd.DataFrame(records),
        ece,
    )

# ============================================================
# 12. PLOTS
# ============================================================

def plot_probability_distribution(data):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for label, name in [
        (0, "Negative"),
        (1, "Positive"),
    ]:

        values = data.loc[
            data["label"] == label,
            "probability_positive",
        ]

        ax.hist(
            values,
            bins=20,
            alpha=0.55,
            label=name,
        )

    ax.axvline(
        CLASSIFICATION_THRESHOLD,
        linestyle="--",
        label="Threshold = 0.5",
    )

    ax.set_title(
        "ECD-MIL OOF Probability Distribution"
    )

    ax.set_xlabel(
        "Predicted Positive Probability"
    )

    ax.set_ylabel(
        "Patient Count"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "step20e_probability_distribution.png",
        dpi=200,
    )

    plt.close(fig)

def plot_uncertainty_comparison(data):

    measures = list(
        UNCERTAINTY_COLUMNS.keys()
    )

    fig, axes = plt.subplots(
        1,
        len(measures),
        figsize=(19, 5),
    )

    for ax, measure in zip(
        axes,
        measures,
    ):

        correct = data.loc[
            data["correct"],
            measure,
        ].to_numpy()

        incorrect = data.loc[
            ~data["correct"],
            measure,
        ].to_numpy()

        ax.boxplot(
            [
                correct,
                incorrect,
            ],
            tick_labels=[
                "Correct",
                "Incorrect",
            ],
        )

        ax.set_title(
            measure.replace("_", " ").title()
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

    fig.suptitle(
        "Uncertainty Measures: Correct vs Incorrect OOF Predictions"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "step20e_uncertainty_comparison.png",
        dpi=200,
    )

    plt.close(fig)

def plot_risk_coverage(curves):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for measure, result in curves.items():

        curve = result["curve"]

        ax.plot(
            curve["coverage"],
            curve["risk"],
            label=(
                f"{measure} "
                f"(AURC={result['aurc']:.4f})"
            ),
        )

    ax.set_xlabel(
        "Coverage"
    )

    ax.set_ylabel(
        "Classification Risk"
    )

    ax.set_title(
        "ECD-MIL OOF Risk-Coverage Curves"
    )

    ax.set_xlim(
        0,
        1,
    )

    ax.set_ylim(
        bottom=0,
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "step20e_risk_coverage_curves.png",
        dpi=200,
    )

    plt.close(fig)

def plot_calibration(data):

    y_true = data["label"].to_numpy(
        dtype=int
    )

    probabilities = (
        data["probability_positive"]
        .to_numpy(dtype=float)
    )

    _, records = calculate_ece(
        y_true,
        probabilities,
        bins=ECE_BINS,
    )

    if not records:
        return

    table = pd.DataFrame(records)

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    ax.plot(
        table["mean_probability"],
        table["observed_positive_frequency"],
        marker="o",
        label="ECD-MIL",
    )

    ax.set_xlabel(
        "Mean Predicted Probability"
    )

    ax.set_ylabel(
        "Observed Positive Frequency"
    )

    ax.set_title(
        "ECD-MIL OOF Calibration"
    )

    ax.set_xlim(
        0,
        1,
    )

    ax.set_ylim(
        0,
        1,
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "step20e_calibration_curve.png",
        dpi=200,
    )

    plt.close(fig)

# ============================================================
# 13. MAIN
# ============================================================

def main():

    print("\n" + "=" * 78)
    print("ECD-MIL STEP 20E")
    print("OOF PREDICTION AND UNCERTAINTY ANALYSIS")
    print("=" * 78)

    print(
        f"\nInput:\n{INPUT_PATH}"
    )

    print(
        f"\nOutput:\n{OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    data = load_oof_predictions()

    print(
        f"\nValidated OOF predictions: {len(data)}"
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    overall = calculate_metrics(
        data["label"],
        data["probability_positive"],
        CLASSIFICATION_THRESHOLD,
    )

    print("\nOVERALL METRICS")

    print(
        json.dumps(
            json_safe(overall),
            indent=4,
        )
    )

    save_json(
        overall,
        OUTPUT_DIR
        / "step20e_overall_metrics.json",
    )

    # --------------------------------------------------------
    # Fold-wise metrics
    # --------------------------------------------------------

    fold_metrics = foldwise_metrics(
        data
    )

    print("\nFOLD-WISE METRICS")

    if not fold_metrics.empty:

        print(
            fold_metrics.to_string(
                index=False
            )
        )

        fold_metrics.to_csv(
            OUTPUT_DIR
            / "step20e_fold_metrics.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Cohort and label probability summary
    # --------------------------------------------------------

    probability_summary = (
        data.groupby(
            [
                "cohort",
                "label",
            ],
            dropna=False,
        )
        .agg(
            patients=(
                "patient_id",
                "count",
            ),
            mean_probability=(
                "probability_positive",
                "mean",
            ),
            median_probability=(
                "probability_positive",
                "median",
            ),
            std_probability=(
                "probability_positive",
                "std",
            ),
            mean_insufficiency=(
                "insufficiency",
                "mean",
            ),
            mean_conflict=(
                "conflict",
                "mean",
            ),
            mean_total_evidence=(
                "total_evidence",
                "mean",
            ),
        )
        .reset_index()
    )

    probability_summary.to_csv(
        OUTPUT_DIR
        / "step20e_probability_by_cohort_and_label.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Uncertainty comparison
    # --------------------------------------------------------

    comparison = uncertainty_comparison(
        data
    )

    print("\nUNCERTAINTY COMPARISON")

    print(
        comparison.to_string(
            index=False
        )
    )

    comparison.to_csv(
        OUTPUT_DIR
        / "step20e_uncertainty_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # False negatives and false positives
    # --------------------------------------------------------

    false_negatives, false_positives = (
        error_case_tables(data)
    )

    print(
        "\nFalse negatives:",
        len(false_negatives),
    )

    print(
        "False positives:",
        len(false_positives),
    )

    print("\nFALSE-NEGATIVE CASES")

    if not false_negatives.empty:

        print(
            false_negatives.to_string(
                index=False
            )
        )

    print("\nFALSE-POSITIVE CASES")

    if not false_positives.empty:

        print(
            false_positives.to_string(
                index=False
            )
        )

    false_negatives.to_csv(
        OUTPUT_DIR
        / "step20e_false_negatives.csv",
        index=False,
    )

    false_positives.to_csv(
        OUTPUT_DIR
        / "step20e_false_positives.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Risk-coverage analysis
    # --------------------------------------------------------

    print("\nRISK-COVERAGE ANALYSIS")

    curves = {}

    for measure in UNCERTAINTY_COLUMNS:

        result = risk_coverage_analysis(
            y_true=data["label"],
            predictions=data["prediction"],
            uncertainty=data[measure],
            measure_name=measure,
        )

        curves[measure] = result

        print(
            f"{measure:20s} "
            f"AURC = {result['aurc']:.6f}"
        )

        result["curve"].to_csv(
            OUTPUT_DIR
            / f"step20e_risk_coverage_{measure}.csv",
            index=False,
        )

    aurc_summary = pd.DataFrame([

        {
            "uncertainty_measure": measure,
            "patients": result["patients"],
            "aurc": result["aurc"],
        }

        for measure, result in curves.items()

    ])

    aurc_summary.to_csv(
        OUTPUT_DIR
        / "step20e_aurc_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Threshold sweep
    # --------------------------------------------------------

    threshold_table = threshold_sweep(
        data
    )

    threshold_table.to_csv(
        OUTPUT_DIR
        / "step20e_descriptive_threshold_sweep.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Calibration
    # --------------------------------------------------------

    calibration_table, ece = calibration_analysis(
        data
    )

    calibration_table.to_csv(
        OUTPUT_DIR
        / "step20e_calibration_bins.csv",
        index=False,
    )

    print(
        f"\nExpected Calibration Error: {ece:.6f}"
    )

    # --------------------------------------------------------
    # Save standardized OOF data
    # --------------------------------------------------------

    data.to_csv(
        OUTPUT_DIR
        / "step20e_standardized_oof_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    print("\nGenerating plots...")

    plot_probability_distribution(
        data
    )

    plot_uncertainty_comparison(
        data
    )

    plot_risk_coverage(
        curves
    )

    plot_calibration(
        data
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {

        "step": "20E",

        "experiment": (
            "ECD-MIL OOF prediction and uncertainty analysis"
        ),

        "input_file": str(INPUT_PATH),

        "output_directory": str(OUTPUT_DIR),

        "patients": int(len(data)),

        "classification_threshold": (
            CLASSIFICATION_THRESHOLD
        ),

        "overall_metrics": overall,

        "fold_metrics": (
            fold_metrics.to_dict(
                orient="records"
            )
            if not fold_metrics.empty
            else []
        ),

        "uncertainty_comparison": (
            comparison.to_dict(
                orient="records"
            )
        ),

        "risk_coverage": {

            measure: {
                "patients": result["patients"],
                "aurc": result["aurc"],
            }

            for measure, result in curves.items()
        },

        "false_negative_count": int(
            len(false_negatives)
        ),

        "false_positive_count": int(
            len(false_positives)
        ),

        "ece": float(ece),

        "interpretation_limitations": [

            "This is an exploratory OOF analysis.",

            "The OOF cohort has complete source-label confounding.",

            "The primary cohort contains CPTAC positives and TCIA negatives.",

            "Uncertainty associations do not establish causal mechanisms.",

            "The threshold sweep is descriptive and does not select a new operating threshold.",

            "Risk-coverage results are internal OOF estimates, not independent external validation.",

            "The conflict measure must not be treated as useful unless supported by its observed error-detection results.",

        ],
    }

    save_json(
        summary,
        OUTPUT_DIR
        / "step20e_analysis_summary.json",
    )

    print("\n" + "=" * 78)
    print("STEP 20E COMPLETED")
    print("=" * 78)

    print(
        f"Patients analysed : {len(data)}"
    )

    print(
        f"False negatives   : {len(false_negatives)}"
    )

    print(
        f"False positives   : {len(false_positives)}"
    )

    print(
        f"ECE               : {ece:.6f}"
    )

    print(
        "\nAURC SUMMARY"
    )

    print(
        aurc_summary.to_string(
            index=False
        )
    )

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    print(
        "\nNo model weights, fold assignments, "
        "or original predictions were modified."
    )

if __name__ == "__main__":

    main()