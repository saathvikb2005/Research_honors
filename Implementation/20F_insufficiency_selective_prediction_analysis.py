"""
ECD-MIL STEP 20F
INSUFFICIENCY-BASED SELECTIVE PREDICTION ANALYSIS

Purpose
-------
Evaluate whether ECD-MIL insufficiency uncertainty can support
selective prediction and abstention.

Comparisons:
1. Insufficiency-based selection.
2. Confidence-based selection.
3. Conflict-based selection.
4. Random rejection baseline.

Analysis:
- Risk-coverage curves.
- Retained classification metrics.
- False-negative and false-positive retention.
- Error removal.
- Correct prediction rejection.
- Fold-wise selective performance.
- Random baseline simulation.
- Comparison of uncertainty strategies.

Important:
- Uses existing Step 20D OOF predictions.
- Does not retrain the model.
- Does not modify checkpoints or fold assignments.
- Does not choose a deployment threshold.
- Results are exploratory.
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
    confusion_matrix,
)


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
    / "step20f_selective_prediction_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CLASSIFICATION_THRESHOLD = 0.5

# Coverage levels to investigate.
COVERAGE_LEVELS = [
    1.00,
    0.95,
    0.90,
    0.85,
    0.80,
    0.75,
    0.70,
    0.65,
    0.60,
    0.50,
]

# Number of random rejection simulations.
RANDOM_SIMULATIONS = 2000

RANDOM_SEED = 42

# ------------------------------------------------------------
# Column aliases
# ------------------------------------------------------------

COLUMN_ALIASES = {

    "patient_id": [
        "patient_id",
        "case_id",
        "case_uid",
        "patient",
    ],

    "label": [
        "label",
        "true_label",
        "ground_truth",
        "target",
        "y_true",
    ],

    "probability": [
        "probability_positive",
        "probability",
        "positive_probability",
        "predicted_probability",
    ],

    "fold": [
        "fold",
        "fold_id",
        "test_fold",
    ],

    "cohort": [
        "cohort",
        "dataset",
        "source",
    ],

    "insufficiency": [
        "insufficiency",
        "uncertainty_insufficiency",
        "u_insufficiency",
    ],

    "conflict": [
        "conflict",
        "uncertainty_conflict",
        "u_conflict",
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


def resolve_column(
    df,
    aliases,
    required=True,
):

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
            "\nRequired column not found.\n"
            f"Expected aliases: {aliases}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def save_json(
    data,
    path,
):

    def convert(value):

        if isinstance(value, dict):

            return {
                str(k): convert(v)
                for k, v in value.items()
            }

        if isinstance(value, list):

            return [
                convert(v)
                for v in value
            ]

        if isinstance(value, tuple):

            return [
                convert(v)
                for v in value
            ]

        if isinstance(value, np.ndarray):
            return convert(value.tolist())

        if isinstance(value, (np.integer,)):
            return int(value)

        if isinstance(value, (np.floating,)):

            if not np.isfinite(value):
                return None

            return float(value)

        if isinstance(value, float):

            if not np.isfinite(value):
                return None

            return value

        if pd.isna(value):
            return None

        return value

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            convert(data),
            file,
            indent=4,
        )


# ============================================================
# 3. LOAD OOF PREDICTIONS
# ============================================================

def load_data():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"OOF file not found:\n{INPUT_PATH}"
        )

    source = pd.read_csv(
        INPUT_PATH
    )

    if source.empty:

        raise ValueError(
            "OOF prediction file is empty."
        )

    resolved = {}

    for name, aliases in COLUMN_ALIASES.items():

        required = name not in [
            "fold",
            "cohort",
        ]

        resolved[name] = resolve_column(
            source,
            aliases,
            required=required,
        )

    data = pd.DataFrame()

    data["patient_id"] = (
        source[resolved["patient_id"]]
        .astype(str)
        .str.strip()
    )

    data["label"] = pd.to_numeric(
        source[resolved["label"]],
        errors="coerce",
    )

    data["probability_positive"] = pd.to_numeric(
        source[resolved["probability"]],
        errors="coerce",
    )

    if resolved["fold"] is not None:

        data["fold"] = pd.to_numeric(
            source[resolved["fold"]],
            errors="coerce",
        )

    else:

        data["fold"] = np.nan

    if resolved["cohort"] is not None:

        data["cohort"] = (
            source[resolved["cohort"]]
            .astype(str)
        )

    else:

        data["cohort"] = "UNKNOWN"

    data["insufficiency"] = pd.to_numeric(
        source[resolved["insufficiency"]],
        errors="coerce",
    )

    data["conflict"] = pd.to_numeric(
        source[resolved["conflict"]],
        errors="coerce",
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if data["patient_id"].duplicated().any():

        raise ValueError(
            "Duplicate patient-level OOF predictions found."
        )

    if data.isna().any().any():

        missing = (
            data.isna()
            .sum()
            .to_dict()
        )

        raise ValueError(
            f"Missing values detected:\n{missing}"
        )

    data["label"] = data["label"].astype(int)

    if not set(
        data["label"].unique()
    ).issubset({0, 1}):

        raise ValueError(
            "Labels must be binary 0/1."
        )

    if data["label"].nunique() != 2:

        raise ValueError(
            "Both classes must be present."
        )

    probability = data[
        "probability_positive"
    ].to_numpy(dtype=float)

    if not np.isfinite(probability).all():

        raise ValueError(
            "Non-finite predicted probabilities."
        )

    if (
        (probability < 0).any()
        or (probability > 1).any()
    ):

        raise ValueError(
            "Probability values must lie in [0, 1]."
        )

    for column in [
        "insufficiency",
        "conflict",
    ]:

        values = data[column].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Non-finite values in {column}."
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

    # Confidence uncertainty:
    # 0 = maximum confidence
    # 0.5 = maximum uncertainty
    data["confidence_uncertainty"] = (
        1.0
        - np.maximum(
            data["probability_positive"],
            1.0 - data["probability_positive"],
        )
    )

    print(
        f"Loaded OOF patients: {len(data)}"
    )

    print(
        f"Positive patients: {(data['label'] == 1).sum()}"
    )

    print(
        f"Negative patients: {(data['label'] == 0).sum()}"
    )

    print(
        f"Existing errors: {data['error'].sum()}"
    )

    return data


# ============================================================
# 4. RETAINED METRICS
# ============================================================

def calculate_retained_metrics(
    data,
    retained_indices,
    strategy,
    target_coverage,
):

    retained = data.iloc[
        retained_indices
    ].copy()

    if retained.empty:

        return {
            "strategy": strategy,
            "target_coverage": target_coverage,
            "actual_coverage": 0.0,
            "retained_patients": 0,
        }

    y_true = retained["label"].to_numpy(
        dtype=int
    )

    predictions = retained["prediction"].to_numpy(
        dtype=int
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    total = len(data)

    errors = int(
        np.sum(
            y_true != predictions
        )
    )

    original_errors = int(
        data["error"].sum()
    )

    rejected_errors = (
        original_errors - errors
    )

    rejected_patients = (
        total - len(retained)
    )

    correct_rejected = (
        rejected_patients - rejected_errors
    )

    return {

        "strategy": strategy,

        "target_coverage": float(
            target_coverage
        ),

        "actual_coverage": float(
            len(retained) / total
        ),

        "retained_patients": int(
            len(retained)
        ),

        "rejected_patients": int(
            rejected_patients
        ),

        "retained_errors": errors,

        "rejected_errors": int(
            rejected_errors
        ),

        "correct_predictions_rejected": int(
            correct_rejected
        ),

        "error_removal_rate": float(
            rejected_errors / original_errors
            if original_errors > 0
            else 0.0
        ),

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

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# 5. SELECTIVE STRATEGIES
# ============================================================

def get_strategy_uncertainty(
    data,
):

    return {

        "insufficiency": (
            data["insufficiency"]
            .to_numpy(dtype=float)
        ),

        "confidence": (
            data["confidence_uncertainty"]
            .to_numpy(dtype=float)
        ),

        "conflict": (
            data["conflict"]
            .to_numpy(dtype=float)
        ),
    }


def run_selective_strategies(data):

    uncertainty_map = (
        get_strategy_uncertainty(data)
    )

    records = []

    retained_index_records = []

    total = len(data)

    for strategy, uncertainty in uncertainty_map.items():

        # Lowest uncertainty retained first.
        order = np.argsort(
            uncertainty,
            kind="mergesort",
        )

        for target_coverage in COVERAGE_LEVELS:

            retain_count = max(
                1,
                int(
                    np.ceil(
                        target_coverage * total
                    )
                ),
            )

            retained_indices = (
                order[:retain_count]
            )

            metrics = calculate_retained_metrics(
                data=data,
                retained_indices=retained_indices,
                strategy=strategy,
                target_coverage=target_coverage,
            )

            records.append(metrics)

            retained_index_records.append({

                "strategy": strategy,

                "target_coverage": target_coverage,

                "retained_indices": (
                    retained_indices.tolist()
                ),
            })

    return (
        pd.DataFrame(records),
        retained_index_records,
    )


# ============================================================
# 6. RANDOM REJECTION BASELINE
# ============================================================

def random_baseline(data):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    total = len(data)

    records = []

    y_true = data["label"].to_numpy(
        dtype=int
    )

    predictions = data["prediction"].to_numpy(
        dtype=int
    )

    for target_coverage in COVERAGE_LEVELS:

        retain_count = max(
            1,
            int(
                np.ceil(
                    target_coverage * total
                )
            ),
        )

        simulation_metrics = []

        for simulation in range(
            RANDOM_SIMULATIONS
        ):

            indices = rng.choice(
                total,
                size=retain_count,
                replace=False,
            )

            retained_true = y_true[indices]
            retained_pred = predictions[indices]

            tn, fp, fn, tp = confusion_matrix(
                retained_true,
                retained_pred,
                labels=[0, 1],
            ).ravel()

            errors = int(
                np.sum(
                    retained_true
                    != retained_pred
                )
            )

            simulation_metrics.append({

                "accuracy": float(
                    accuracy_score(
                        retained_true,
                        retained_pred,
                    )
                ),

                "balanced_accuracy": float(
                    balanced_accuracy_score(
                        retained_true,
                        retained_pred,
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

                "retained_errors": errors,
            })

        simulation_df = pd.DataFrame(
            simulation_metrics
        )

        records.append({

            "strategy": "random",

            "target_coverage": float(
                target_coverage
            ),

            "actual_coverage": float(
                retain_count / total
            ),

            "retained_patients": int(
                retain_count
            ),

            "accuracy_mean": float(
                simulation_df["accuracy"].mean()
            ),

            "accuracy_std": float(
                simulation_df["accuracy"].std()
            ),

            "balanced_accuracy_mean": float(
                simulation_df[
                    "balanced_accuracy"
                ].mean()
            ),

            "sensitivity_mean": float(
                simulation_df["sensitivity"].mean()
            ),

            "specificity_mean": float(
                simulation_df["specificity"].mean()
            ),

            "retained_errors_mean": float(
                simulation_df[
                    "retained_errors"
                ].mean()
            ),

            "retained_errors_std": float(
                simulation_df[
                    "retained_errors"
                ].std()
            ),

            "simulations": RANDOM_SIMULATIONS,
        })

    return pd.DataFrame(records)


# ============================================================
# 7. FOLD-WISE SELECTIVE ANALYSIS
# ============================================================

def foldwise_selective_analysis(data):

    records = []

    if data["fold"].isna().all():

        warnings.warn(
            "Fold information unavailable. "
            "Skipping fold-wise selective analysis."
        )

        return pd.DataFrame()

    uncertainty_map = (
        get_strategy_uncertainty(data)
    )

    for fold in sorted(
        data["fold"].dropna().unique()
    ):

        fold_data = data[
            data["fold"] == fold
        ].copy()

        if fold_data.empty:
            continue

        total = len(fold_data)

        for strategy, _ in uncertainty_map.items():

            if strategy == "insufficiency":

                values = (
                    fold_data["insufficiency"]
                    .to_numpy(dtype=float)
                )

            elif strategy == "confidence":

                values = (
                    fold_data["confidence_uncertainty"]
                    .to_numpy(dtype=float)
                )

            else:

                values = (
                    fold_data["conflict"]
                    .to_numpy(dtype=float)
                )

            order = np.argsort(
                values,
                kind="mergesort",
            )

            for coverage in [
                1.0,
                0.8,
                0.6,
            ]:

                retain_count = max(
                    1,
                    int(
                        np.ceil(
                            coverage * total
                        )
                    ),
                )

                indices = order[
                    :retain_count
                ]

                metrics = calculate_retained_metrics(
                    data=fold_data,
                    retained_indices=indices,
                    strategy=strategy,
                    target_coverage=coverage,
                )

                metrics["fold"] = int(fold)

                records.append(metrics)

    return pd.DataFrame(records)


# ============================================================
# 8. ERROR-LEVEL RETENTION ANALYSIS
# ============================================================

def error_retention_analysis(data):

    records = []

    uncertainty_map = (
        get_strategy_uncertainty(data)
    )

    original_errors = data[
        data["error"] == 1
    ].copy()

    original_correct = data[
        data["error"] == 0
    ].copy()

    total = len(data)

    for strategy, uncertainty in uncertainty_map.items():

        order = np.argsort(
            uncertainty,
            kind="mergesort",
        )

        for coverage in [
            1.0,
            0.9,
            0.8,
            0.7,
            0.6,
            0.5,
        ]:

            retain_count = max(
                1,
                int(
                    np.ceil(
                        coverage * total
                    )
                ),
            )

            retained_indices = order[
                :retain_count
            ]

            retained = data.iloc[
                retained_indices
            ]

            retained_error_ids = set(
                retained.loc[
                    retained["error"] == 1,
                    "patient_id",
                ]
            )

            retained_correct_ids = set(
                retained.loc[
                    retained["error"] == 0,
                    "patient_id",
                ]
            )

            rejected_error_count = (
                len(original_errors)
                - len(retained_error_ids)
            )

            rejected_correct_count = (
                len(original_correct)
                - len(retained_correct_ids)
            )

            records.append({

                "strategy": strategy,

                "target_coverage": coverage,

                "retained_patients": int(
                    len(retained)
                ),

                "retained_errors": int(
                    len(retained_error_ids)
                ),

                "rejected_errors": int(
                    rejected_error_count
                ),

                "rejected_correct": int(
                    rejected_correct_count
                ),

                "error_removal_rate": float(
                    rejected_error_count
                    / len(original_errors)
                    if len(original_errors) > 0
                    else 0
                ),

                "correct_rejection_rate": float(
                    rejected_correct_count
                    / len(original_correct)
                    if len(original_correct) > 0
                    else 0
                ),

            })

    return pd.DataFrame(records)


# ============================================================
# 9. PLOTS
# ============================================================

def plot_risk_coverage(
    selective_df,
):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for strategy in [
        "insufficiency",
        "confidence",
        "conflict",
    ]:

        part = selective_df[
            selective_df["strategy"] == strategy
        ].sort_values(
            "actual_coverage"
        )

        risk = (
            1.0
            - part["accuracy"]
        )

        ax.plot(
            part["actual_coverage"],
            risk,
            marker="o",
            label=strategy.title(),
        )

    ax.set_xlabel(
        "Coverage"
    )

    ax.set_ylabel(
        "Classification Risk"
    )

    ax.set_title(
        "ECD-MIL Selective Risk-Coverage Comparison"
    )

    ax.set_xlim(
        0,
        1.02,
    )

    ax.set_ylim(
        bottom=0,
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "step20f_selective_risk_coverage.png",
        dpi=200,
    )

    plt.close(fig)


def plot_accuracy_comparison(
    selective_df,
    random_df,
):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for strategy in [
        "insufficiency",
        "confidence",
        "conflict",
    ]:

        part = selective_df[
            selective_df["strategy"] == strategy
        ].sort_values(
            "actual_coverage"
        )

        ax.plot(
            part["actual_coverage"],
            part["accuracy"],
            marker="o",
            label=strategy.title(),
        )

    random_sorted = random_df.sort_values(
        "actual_coverage"
    )

    ax.plot(
        random_sorted["actual_coverage"],
        random_sorted["accuracy_mean"],
        marker="s",
        linestyle="--",
        label="Random rejection",
    )

    ax.fill_between(
        random_sorted["actual_coverage"].to_numpy(),
        (
            random_sorted["accuracy_mean"]
            - random_sorted["accuracy_std"]
        ).to_numpy(),
        (
            random_sorted["accuracy_mean"]
            + random_sorted["accuracy_std"]
        ).to_numpy(),
        alpha=0.15,
    )

    ax.set_xlabel(
        "Coverage"
    )

    ax.set_ylabel(
        "Retained Accuracy"
    )

    ax.set_title(
        "Selective Accuracy vs Coverage"
    )

    ax.set_xlim(
        0,
        1.02,
    )

    ax.set_ylim(
        0,
        1.02,
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "step20f_selective_accuracy_comparison.png",
        dpi=200,
    )

    plt.close(fig)


def plot_error_removal(
    error_df,
):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for strategy in [
        "insufficiency",
        "confidence",
        "conflict",
    ]:

        part = error_df[
            error_df["strategy"] == strategy
        ].sort_values(
            "target_coverage"
        )

        ax.plot(
            part["target_coverage"],
            part["error_removal_rate"],
            marker="o",
            label=strategy.title(),
        )

    ax.set_xlabel(
        "Target Coverage"
    )

    ax.set_ylabel(
        "Proportion of Original Errors Rejected"
    )

    ax.set_title(
        "Error Removal by Selective Strategy"
    )

    ax.set_xlim(
        0,
        1.02,
    )

    ax.set_ylim(
        0,
        1.02,
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "step20f_error_removal_comparison.png",
        dpi=200,
    )

    plt.close(fig)


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("\n" + "=" * 78)
    print("ECD-MIL STEP 20F")
    print("INSUFFICIENCY-BASED SELECTIVE PREDICTION ANALYSIS")
    print("=" * 78)

    print(
        f"\nInput file:\n{INPUT_PATH}"
    )

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    data = load_data()

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    baseline = calculate_retained_metrics(
        data=data,
        retained_indices=np.arange(len(data)),
        strategy="baseline",
        target_coverage=1.0,
    )

    print("\nBASELINE PERFORMANCE")

    print(
        json.dumps(
            baseline,
            indent=4,
        )
    )

    # --------------------------------------------------------
    # Selective strategies
    # --------------------------------------------------------

    print("\nRUNNING SELECTIVE STRATEGIES")

    selective_df, retained_records = (
        run_selective_strategies(data)
    )

    selective_df.to_csv(
        OUTPUT_DIR
        / "step20f_selective_metrics.csv",
        index=False,
    )

    print("\nSELECTIVE PERFORMANCE")

    print(
        selective_df[
            [
                "strategy",
                "target_coverage",
                "actual_coverage",
                "retained_patients",
                "accuracy",
                "balanced_accuracy",
                "sensitivity",
                "specificity",
                "retained_errors",
                "rejected_errors",
                "correct_predictions_rejected",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # Random baseline
    # --------------------------------------------------------

    print(
        "\nRUNNING RANDOM REJECTION BASELINE"
    )

    random_df = random_baseline(
        data
    )

    random_df.to_csv(
        OUTPUT_DIR
        / "step20f_random_rejection_baseline.csv",
        index=False,
    )

    print("\nRANDOM BASELINE")

    print(
        random_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Fold-wise analysis
    # --------------------------------------------------------

    print(
        "\nRUNNING FOLD-WISE SELECTIVE ANALYSIS"
    )

    fold_df = foldwise_selective_analysis(
        data
    )

    fold_df.to_csv(
        OUTPUT_DIR
        / "step20f_foldwise_selective_metrics.csv",
        index=False,
    )

    if not fold_df.empty:

        print("\nFOLD-WISE SELECTIVE RESULTS")

        print(
            fold_df[
                [
                    "fold",
                    "strategy",
                    "target_coverage",
                    "actual_coverage",
                    "accuracy",
                    "sensitivity",
                    "specificity",
                    "retained_errors",
                ]
            ].to_string(index=False)
        )

    # --------------------------------------------------------
    # Error retention
    # --------------------------------------------------------

    error_df = error_retention_analysis(
        data
    )

    error_df.to_csv(
        OUTPUT_DIR
        / "step20f_error_retention_analysis.csv",
        index=False,
    )

    print("\nERROR RETENTION ANALYSIS")

    print(
        error_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Patient-level rejection details
    # --------------------------------------------------------

    rejection_records = []

    uncertainty_map = (
        get_strategy_uncertainty(data)
    )

    for strategy, values in uncertainty_map.items():

        order = np.argsort(
            values,
            kind="mergesort",
        )

        for coverage in [
            0.9,
            0.8,
            0.7,
            0.6,
            0.5,
        ]:

            retain_count = max(
                1,
                int(
                    np.ceil(
                        coverage * len(data)
                    )
                ),
            )

            retained_set = set(
                order[:retain_count].tolist()
            )

            for index, row in data.iterrows():

                rejection_records.append({

                    "strategy": strategy,

                    "target_coverage": coverage,

                    "patient_id": row["patient_id"],

                    "fold": int(row["fold"]),

                    "cohort": row["cohort"],

                    "label": int(row["label"]),

                    "prediction": int(row["prediction"]),

                    "probability_positive": float(
                        row["probability_positive"]
                    ),

                    "insufficiency": float(
                        row["insufficiency"]
                    ),

                    "conflict": float(
                        row["conflict"]
                    ),

                    "confidence_uncertainty": float(
                        row["confidence_uncertainty"]
                    ),

                    "correct": bool(
                        row["correct"]
                    ),

                    "retained": (
                        index in retained_set
                    ),

                })

    rejection_df = pd.DataFrame(
        rejection_records
    )

    rejection_df.to_csv(
        OUTPUT_DIR
        / "step20f_patient_retention_details.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    print("\nGENERATING PLOTS")

    plot_risk_coverage(
        selective_df
    )

    plot_accuracy_comparison(
        selective_df,
        random_df,
    )

    plot_error_removal(
        error_df
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {

        "step": "20F",

        "experiment": (
            "Insufficiency-based selective prediction analysis"
        ),

        "patients": int(len(data)),

        "original_errors": int(
            data["error"].sum()
        ),

        "baseline": baseline,

        "coverage_levels": COVERAGE_LEVELS,

        "random_simulations": RANDOM_SIMULATIONS,

        "random_seed": RANDOM_SEED,

        "strategies": [
            "insufficiency",
            "confidence",
            "conflict",
            "random",
        ],

        "selective_results": (
            selective_df.to_dict(
                orient="records"
            )
        ),

        "random_baseline_results": (
            random_df.to_dict(
                orient="records"
            )
        ),

        "foldwise_results": (
            fold_df.to_dict(
                orient="records"
            )
        ),

        "error_retention_results": (
            error_df.to_dict(
                orient="records"
            )
        ),

        "limitations": [

            "Exploratory analysis using existing OOF predictions.",

            "No independent external validation.",

            "Complete source-label confounding remains.",

            "Selective thresholds are descriptive, not deployment thresholds.",

            "Random baseline simulations are internal comparisons.",

            "Fold-level estimates are based on small held-out samples.",

            "The analysis does not establish clinical safety or reliability.",

        ],
    }

    save_json(
        summary,
        OUTPUT_DIR
        / "step20f_selective_prediction_summary.json",
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("STEP 20F COMPLETED")
    print("=" * 78)

    print(
        f"Patients analysed : {len(data)}"
    )

    print(
        f"Original errors   : {int(data['error'].sum())}"
    )

    print(
        f"Strategies        : 4"
    )

    print(
        f"Random simulations: {RANDOM_SIMULATIONS}"
    )

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    print(
        "\nNo model weights, original predictions, "
        "or fold assignments were modified."
    )


if __name__ == "__main__":

    main()