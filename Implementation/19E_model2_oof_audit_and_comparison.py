
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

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

from scipy.stats import binomtest


# ============================================================
# STEP 19E — OOF AUDIT AND MODEL 1 vs MODEL 2 COMPARISON
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MODEL1_OOF_PATH = (
    ROOT / "results" / "model_development"
    / "step10_oof_audit"
    / "all_122_oof_predictions.csv"
)

MODEL2_DIR = (
    ROOT / "results" / "model_development"
    / "step19d_model2_training"
)

MODEL2_OOF_PATH = (
    MODEL2_DIR / "all_122_oof_predictions.csv"
)

PRESERVED_FOLD_PATH = (
    ROOT / "results" / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

MODEL2_FOLD_PATH = (
    ROOT / "results" / "model_development"
    / "step19c_model2_dataset_index"
    / "model2_five_fold_dataset_index.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step19e_model2_oof_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_PATIENTS = 122

BOOTSTRAP_ITERATIONS = 5000

BOOTSTRAP_SEED = 1905

THRESHOLD = 0.50

CONFIDENCE_LEVEL = 0.95


# ============================================================
# GENERAL UTILITIES
# ============================================================

def require_file(path):

    if not path.is_file():
        raise FileNotFoundError(path)


def load_csv(path):

    require_file(path)

    return pd.read_csv(path)


def resolve_column(df, candidates, description):

    for column in candidates:

        if column in df.columns:
            return column

    raise ValueError(
        f"Could not identify {description}. "
        f"Available columns: {df.columns.tolist()}"
    )


def normalize_predictions(df, model_name):

    patient_col = resolve_column(
        df,
        ["patient_id"],
        "patient ID",
    )

    label_col = resolve_column(
        df,
        ["label", "y_true", "ground_truth"],
        "label",
    )

    probability_col = resolve_column(
        df,
        ["probability", "prob", "oof_probability"],
        "probability",
    )

    prediction_col = None

    for candidate in [
        "prediction",
        "predicted_label",
        "y_pred",
    ]:

        if candidate in df.columns:
            prediction_col = candidate
            break

    fold_col = None

    for candidate in [
        "fold",
        "fold_id",
    ]:

        if candidate in df.columns:
            fold_col = candidate
            break

    cohort_col = None

    for candidate in [
        "cohort",
        "cohort_name",
    ]:

        if candidate in df.columns:
            cohort_col = candidate
            break

    result = pd.DataFrame({

        "patient_id": df[patient_col].astype(str),

        "label": pd.to_numeric(
            df[label_col],
            errors="raise",
        ).astype(int),

        "probability": pd.to_numeric(
            df[probability_col],
            errors="raise",
        ).astype(float),

    })

    if prediction_col is not None:

        result["stored_prediction"] = pd.to_numeric(
            df[prediction_col],
            errors="raise",
        ).astype(int)

    else:

        result["stored_prediction"] = (
            result["probability"] >= THRESHOLD
        ).astype(int)

    if fold_col is not None:

        result["fold"] = pd.to_numeric(
            df[fold_col],
            errors="raise",
        ).astype(int)

    if cohort_col is not None:

        result["cohort"] = df[cohort_col].astype(str)

    result["model"] = model_name

    return result


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(labels, probabilities):

    labels = np.asarray(
        labels,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {

        "n": int(len(labels)),

        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                predictions,
            )
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "sensitivity": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "specificity": float(
            tn / (tn + fp)
            if (tn + fp) > 0 else np.nan
        ),

        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                labels,
                probabilities,
            )
        ) if len(np.unique(labels)) == 2 else np.nan,

        "brier_score": float(
            brier_score_loss(
                labels,
                probabilities,
            )
        ),

        "log_loss": float(
            log_loss(
                labels,
                np.clip(
                    probabilities,
                    1e-7,
                    1 - 1e-7,
                ),
                labels=[0, 1],
            )
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

    }


# ============================================================
# BOOTSTRAP PAIRED DIFFERENCES
# ============================================================

def bootstrap_metric_differences(
    labels,
    model1_probabilities,
    model2_probabilities,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=BOOTSTRAP_SEED,
):

    labels = np.asarray(labels, dtype=int)

    p1 = np.asarray(
        model1_probabilities,
        dtype=float,
    )

    p2 = np.asarray(
        model2_probabilities,
        dtype=float,
    )

    rng = np.random.default_rng(seed)

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "roc_auc",
        "brier_score",
        "log_loss",
    ]

    differences = {
        name: []
        for name in metric_names
    }

    n = len(labels)

    valid_iterations = 0

    for _ in range(iterations):

        indices = rng.integers(
            0,
            n,
            size=n,
        )

        sampled_labels = labels[indices]

        # ROC-AUC requires both classes.
        if len(np.unique(sampled_labels)) < 2:
            continue

        metrics1 = calculate_metrics(
            sampled_labels,
            p1[indices],
        )

        metrics2 = calculate_metrics(
            sampled_labels,
            p2[indices],
        )

        for name in metric_names:

            differences[name].append(
                metrics2[name] - metrics1[name]
            )

        valid_iterations += 1

    rows = []

    alpha = 1.0 - CONFIDENCE_LEVEL

    for name in metric_names:

        values = np.asarray(
            differences[name],
            dtype=float,
        )

        rows.append({

            "metric": name,

            "model2_minus_model1_mean": float(
                np.mean(values)
            ),

            "ci_lower": float(
                np.quantile(values, alpha / 2)
            ),

            "ci_upper": float(
                np.quantile(values, 1 - alpha / 2)
            ),

            "bootstrap_valid_iterations": (
                valid_iterations
            ),

            "bootstrap_requested_iterations": (
                iterations
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# LOAD SOURCE FILES
# ============================================================

print("=" * 78)
print("STEP 19E — MODEL 2 OOF AUDIT AND MODEL COMPARISON")
print("=" * 78)

start_time = time.time()

model1_raw = load_csv(
    MODEL1_OOF_PATH
)

model2_raw = load_csv(
    MODEL2_OOF_PATH
)

preserved_folds = load_csv(
    PRESERVED_FOLD_PATH
)

model2_folds = load_csv(
    MODEL2_FOLD_PATH
)

print("\nSOURCE FILES")

print("Model 1 OOF rows:", len(model1_raw))

print("Model 2 OOF rows:", len(model2_raw))

print("Preserved fold rows:", len(preserved_folds))

print("Model 2 fold rows:", len(model2_folds))


# ============================================================
# NORMALIZE MODEL PREDICTIONS
# ============================================================

model1 = normalize_predictions(
    model1_raw,
    "Model 1",
)

model2 = normalize_predictions(
    model2_raw,
    "Model 2",
)


# ============================================================
# BASIC OOF VALIDATION
# ============================================================

for name, df in [
    ("Model 1", model1),
    ("Model 2", model2),
]:

    if len(df) != EXPECTED_PATIENTS:

        raise ValueError(
            f"{name}: Expected {EXPECTED_PATIENTS} rows, "
            f"found {len(df)}"
        )

    if df["patient_id"].duplicated().any():

        raise ValueError(
            f"{name}: Duplicate patient IDs."
        )

    if not set(df["label"].unique()).issubset({0, 1}):

        raise ValueError(
            f"{name}: Unexpected labels."
        )

    if not np.isfinite(df["probability"]).all():

        raise ValueError(
            f"{name}: Non-finite probabilities."
        )

    if (
        (df["probability"] < 0)
        | (df["probability"] > 1)
    ).any():

        raise ValueError(
            f"{name}: Probabilities outside [0,1]."
        )

    calculated_predictions = (
        df["probability"] >= THRESHOLD
    ).astype(int)

    if not np.array_equal(
        calculated_predictions.to_numpy(),
        df["stored_prediction"].to_numpy(),
    ):

        raise ValueError(
            f"{name}: Stored predictions do not match "
            f"the {THRESHOLD} probability threshold."
        )

    print(f"{name} basic validation: PASS")


# ============================================================
# ALIGN PATIENTS
# ============================================================

if set(model1["patient_id"]) != set(model2["patient_id"]):

    missing_model1 = sorted(
        set(model2["patient_id"]) - set(model1["patient_id"])
    )

    missing_model2 = sorted(
        set(model1["patient_id"]) - set(model2["patient_id"])
    )

    raise ValueError(
        "Patient sets differ.\n"
        f"Missing from Model 1: {missing_model1}\n"
        f"Missing from Model 2: {missing_model2}"
    )

comparison = model1.merge(
    model2,
    on="patient_id",
    how="inner",
    suffixes=("_model1", "_model2"),
    validate="one_to_one",
)

comparison = comparison.sort_values(
    "patient_id"
).reset_index(drop=True)

if len(comparison) != EXPECTED_PATIENTS:

    raise ValueError(
        "Patient alignment did not produce 122 rows."
    )

if not np.array_equal(
    comparison["label_model1"],
    comparison["label_model2"],
):

    raise ValueError(
        "Model labels do not match."
    )

comparison["label"] = comparison[
    "label_model1"
].astype(int)

comparison["prediction_model1"] = (
    comparison["probability_model1"] >= THRESHOLD
).astype(int)

comparison["prediction_model2"] = (
    comparison["probability_model2"] >= THRESHOLD
).astype(int)

comparison["correct_model1"] = (
    comparison["prediction_model1"]
    == comparison["label"]
)

comparison["correct_model2"] = (
    comparison["prediction_model2"]
    == comparison["label"]
)

comparison["model1_error"] = (
    ~comparison["correct_model1"]
)

comparison["model2_error"] = (
    ~comparison["correct_model2"]
)

comparison["probability_difference"] = (
    comparison["probability_model2"]
    - comparison["probability_model1"]
)

comparison["prediction_changed"] = (
    comparison["prediction_model1"]
    != comparison["prediction_model2"]
)

print("\nPATIENT ALIGNMENT: PASS")

print("Aligned patients:", len(comparison))


# ============================================================
# VERIFY LABELS AGAINST PRESERVED FOLDS
# ============================================================

required_fold_columns = {
    "patient_id",
    "fold",
    "role",
}

if not required_fold_columns.issubset(
    preserved_folds.columns
):

    raise ValueError(
        "Preserved fold file missing required columns."
    )

# The preserved file should have one test assignment
# for every patient, and only one.

preserved_test = preserved_folds[
    preserved_folds["role"].astype(str).str.lower() == "test"
].copy()

if len(preserved_test) != EXPECTED_PATIENTS:

    raise ValueError(
        "Expected 122 preserved test assignments."
    )

if preserved_test["patient_id"].astype(str).duplicated().any():

    raise ValueError(
        "Duplicate patient test assignments."
    )

if not set(
    preserved_test["patient_id"].astype(str)
) == set(comparison["patient_id"].astype(str)):

    raise ValueError(
        "Preserved test patients do not match OOF patients."
    )

# Validate Model 2 fold index against preserved folds.
if len(model2_folds) != 610:

    raise ValueError(
        "Model 2 fold index must contain 610 rows."
    )

model2_test = model2_folds[
    model2_folds["role"].astype(str).str.lower() == "test"
].copy()

preserved_test = preserved_test[
    ["patient_id", "fold"]
].copy()

model2_test = model2_test[
    ["patient_id", "fold"]
].copy()

preserved_test["patient_id"] = (
    preserved_test["patient_id"].astype(str)
)

model2_test["patient_id"] = (
    model2_test["patient_id"].astype(str)
)

fold_check = preserved_test.merge(
    model2_test,
    on="patient_id",
    how="outer",
    suffixes=("_preserved", "_model2"),
    validate="one_to_one",
    indicator=True,
)

if not (fold_check["_merge"] == "both").all():

    raise ValueError(
        "Patient mismatch between preserved and Model 2 folds."
    )

if not (
    fold_check["fold_preserved"]
    == fold_check["fold_model2"]
).all():

    raise ValueError(
        "Fold assignments differ."
    )

if "fold" in comparison.columns:

    if not np.array_equal(
        comparison["fold"].astype(int),
        model2_test.set_index("patient_id")
        .loc[comparison["patient_id"], "fold"]
        .to_numpy(dtype=int),
    ):

        raise ValueError(
            "Model 1/Model 2 prediction fold alignment mismatch."
        )

comparison = comparison.merge(
    model2_test.rename(
        columns={"fold": "preserved_test_fold"}
    ),
    on="patient_id",
    how="left",
    validate="one_to_one",
)

if comparison["preserved_test_fold"].isna().any():

    raise ValueError(
        "Missing preserved test fold."
    )

comparison["preserved_test_fold"] = (
    comparison["preserved_test_fold"].astype(int)
)

print("Preserved fold assignments: PASS")


# ============================================================
# VERIFY COHORT LABEL CONFUNDING STRUCTURE
# ============================================================

if "cohort" in comparison.columns:

    cohort_col = "cohort"

else:

    cohort_col = None

if cohort_col is None and "cohort_model2" in comparison.columns:

    cohort_col = "cohort_model2"


# ============================================================
# VERIFY COHORT LABEL CONFUNDING STRUCTURE
# ============================================================

if (
    "cohort_model1" in comparison.columns
    and "cohort_model2" in comparison.columns
):

    if not (
        comparison["cohort_model1"].astype(str)
        == comparison["cohort_model2"].astype(str)
    ).all():

        raise ValueError(
            "Model 1 and Model 2 cohort identities differ."
        )

    comparison["cohort"] = (
        comparison["cohort_model2"].astype(str)
    )

elif "cohort_model2" in comparison.columns:

    comparison["cohort"] = (
        comparison["cohort_model2"].astype(str)
    )

elif "cohort_model1" in comparison.columns:

    comparison["cohort"] = (
        comparison["cohort_model1"].astype(str)
    )

elif "cohort" not in comparison.columns:

    patient_index_path = (
        ROOT / "results" / "model_development"
        / "step19c_model2_dataset_index"
        / "model2_patient_dataset_index.csv"
    )

    patient_index = load_csv(
        patient_index_path
    )

    comparison = comparison.merge(
        patient_index[
            ["patient_id", "cohort"]
        ],
        on="patient_id",
        how="left",
        validate="one_to_one",
    )

if comparison["cohort"].isna().any():

    raise ValueError(
        "Missing cohort identity in comparison."
    )

print("Cohort identity validation: PASS")



# ============================================================
# MODEL-WISE METRICS
# ============================================================

labels = comparison["label"].to_numpy()

p1 = comparison[
    "probability_model1"
].to_numpy()

p2 = comparison[
    "probability_model2"
].to_numpy()

metrics1 = calculate_metrics(
    labels,
    p1,
)

metrics2 = calculate_metrics(
    labels,
    p2,
)

metric_rows = []

for metric_name in metrics1:

    value1 = metrics1[metric_name]

    value2 = metrics2[metric_name]

    metric_rows.append({

        "metric": metric_name,

        "model1": value1,

        "model2": value2,

        "model2_minus_model1": (
            value2 - value1
            if isinstance(value1, (int, float))
            and isinstance(value2, (int, float))
            else np.nan
        ),

    })

metrics_df = pd.DataFrame(
    metric_rows
)

metrics_df.to_csv(
    OUTPUT_DIR / "model1_vs_model2_metrics.csv",
    index=False,
)


# ============================================================
# FOLD-WISE METRICS
# ============================================================

fold_rows = []

for fold, group in comparison.groupby(
    "preserved_test_fold"
):

    fold_labels = group["label"].to_numpy()

    fold_p1 = group[
        "probability_model1"
    ].to_numpy()

    fold_p2 = group[
        "probability_model2"
    ].to_numpy()

    m1 = calculate_metrics(
        fold_labels,
        fold_p1,
    )

    m2 = calculate_metrics(
        fold_labels,
        fold_p2,
    )

    for metric in [
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "f1",
        "roc_auc",
        "brier_score",
        "log_loss",
    ]:

        fold_rows.append({

            "fold": int(fold),

            "metric": metric,

            "model1": m1[metric],

            "model2": m2[metric],

            "difference_model2_minus_model1": (
                m2[metric] - m1[metric]
            ),

            "patients": len(group),

        })

fold_metrics_df = pd.DataFrame(
    fold_rows
)

fold_metrics_df.to_csv(
    OUTPUT_DIR / "fold_wise_model_comparison.csv",
    index=False,
)


# ============================================================
# PATIENT-LEVEL ERROR AUDIT
# ============================================================

error_columns = [
    "patient_id",
    "cohort",
    "label",
    "preserved_test_fold",
    "probability_model1",
    "prediction_model1",
    "correct_model1",
    "probability_model2",
    "prediction_model2",
    "correct_model2",
    "probability_difference",
    "prediction_changed",
    "model1_error",
    "model2_error",
]

error_audit = comparison[
    error_columns
].copy()

error_audit.to_csv(
    OUTPUT_DIR / "patient_level_comparison.csv",
    index=False,
)

model1_errors = comparison[
    comparison["model1_error"]
].copy()

model2_errors = comparison[
    comparison["model2_error"]
].copy()

model1_errors.to_csv(
    OUTPUT_DIR / "model1_misclassified_patients.csv",
    index=False,
)

model2_errors.to_csv(
    OUTPUT_DIR / "model2_misclassified_patients.csv",
    index=False,
)

new_model2_errors = comparison[
    comparison["correct_model1"]
    & comparison["model2_error"]
].copy()

model2_corrected_errors = comparison[
    comparison["model1_error"]
    & comparison["correct_model2"]
].copy()

new_model2_errors.to_csv(
    OUTPUT_DIR / "model2_new_errors.csv",
    index=False,
)

model2_corrected_errors.to_csv(
    OUTPUT_DIR / "model2_corrected_model1_errors.csv",
    index=False,
)


# ============================================================
# PAIRED PREDICTION DISAGREEMENT
# ============================================================

m1_correct_m2_wrong = int(
    (
        comparison["correct_model1"]
        & comparison["model2_error"]
    ).sum()
)

m1_wrong_m2_correct = int(
    (
        comparison["model1_error"]
        & comparison["correct_model2"]
    ).sum()
)

both_correct = int(
    (
        comparison["correct_model1"]
        & comparison["correct_model2"]
    ).sum()
)

both_wrong = int(
    (
        comparison["model1_error"]
        & comparison["model2_error"]
    ).sum()
)

discordant = (
    m1_correct_m2_wrong
    + m1_wrong_m2_correct
)

if discordant > 0:

    mcnemar_result = binomtest(
        k=m1_wrong_m2_correct,
        n=discordant,
        p=0.5,
        alternative="two-sided",
    )

    mcnemar_p = float(
        mcnemar_result.pvalue
    )

else:

    mcnemar_p = 1.0

paired_table = pd.DataFrame([{

    "both_correct": both_correct,

    "both_wrong": both_wrong,

    "model1_correct_model2_wrong": (
        m1_correct_m2_wrong
    ),

    "model1_wrong_model2_correct": (
        m1_wrong_m2_correct
    ),

    "discordant_patients": discordant,

    "mcnemar_exact_p_value": mcnemar_p,

}])

paired_table.to_csv(
    OUTPUT_DIR / "paired_prediction_disagreement.csv",
    index=False,
)


# ============================================================
# PAIRED BOOTSTRAP
# ============================================================

print("\nRUNNING PAIRED BOOTSTRAP")

bootstrap_df = bootstrap_metric_differences(
    labels=labels,
    model1_probabilities=p1,
    model2_probabilities=p2,
)

bootstrap_df.to_csv(
    OUTPUT_DIR / "paired_bootstrap_metric_differences.csv",
    index=False,
)


# ============================================================
# COHORT-WISE COMPARISON
# ============================================================

cohort_rows = []

for cohort, group in comparison.groupby(
    cohort_col
):

    y = group["label"].to_numpy()

    prob1 = group[
        "probability_model1"
    ].to_numpy()

    prob2 = group[
        "probability_model2"
    ].to_numpy()

    pred1 = (
        prob1 >= THRESHOLD
    ).astype(int)

    pred2 = (
        prob2 >= THRESHOLD
    ).astype(int)

    cohort_rows.append({

        "cohort": str(cohort),

        "patients": len(group),

        "positive_labels": int(
            (y == 1).sum()
        ),

        "negative_labels": int(
            (y == 0).sum()
        ),

        "model1_mean_probability": float(
            prob1.mean()
        ),

        "model2_mean_probability": float(
            prob2.mean()
        ),

        "model1_accuracy": float(
            accuracy_score(y, pred1)
        ),

        "model2_accuracy": float(
            accuracy_score(y, pred2)
        ),

        "model1_sensitivity": float(
            recall_score(
                y,
                pred1,
                zero_division=0,
            )
        ),

        "model2_sensitivity": float(
            recall_score(
                y,
                pred2,
                zero_division=0,
            )
        ),

    })

cohort_comparison_df = pd.DataFrame(
    cohort_rows
)

cohort_comparison_df.to_csv(
    OUTPUT_DIR / "cohort_wise_model_comparison.csv",
    index=False,
)


# ============================================================
# FOLD 5 INVESTIGATION
# ============================================================

fold5 = comparison[
    comparison["preserved_test_fold"] == 5
].copy()

fold5.to_csv(
    OUTPUT_DIR / "fold5_patient_error_investigation.csv",
    index=False,
)

fold5_summary = {

    "patients": int(len(fold5)),

    "model1_errors": int(
        fold5["model1_error"].sum()
    ),

    "model2_errors": int(
        fold5["model2_error"].sum()
    ),

    "model1_correct_model2_wrong": int(
        (
            fold5["correct_model1"]
            & fold5["model2_error"]
        ).sum()
    ),

    "model1_wrong_model2_correct": int(
        (
            fold5["model1_error"]
            & fold5["correct_model2"]
        ).sum()
    ),

}


# ============================================================
# FINAL SUMMARY
# ============================================================

elapsed_seconds = time.time() - start_time

summary = {

    "step": "19E",

    "status": "PASS",

    "patients_aligned": int(len(comparison)),

    "model1_metrics": metrics1,

    "model2_metrics": metrics2,

    "paired_prediction_table": {

        "both_correct": both_correct,

        "both_wrong": both_wrong,

        "model1_correct_model2_wrong": (
            m1_correct_m2_wrong
        ),

        "model1_wrong_model2_correct": (
            m1_wrong_m2_correct
        ),

        "mcnemar_exact_p_value": mcnemar_p,

    },

    "bootstrap_iterations_requested": (
        BOOTSTRAP_ITERATIONS
    ),

    "bootstrap_results": (
        bootstrap_df.to_dict(orient="records")
    ),

    "cohort_comparison": (
        cohort_comparison_df.to_dict(
            orient="records"
        )
    ),

    "fold5_investigation": fold5_summary,

    "threshold": THRESHOLD,

    "research_limitations": [

        "Primary cohort has complete source-label confounding.",

        "Model comparisons do not establish PDAC-specific discrimination.",

        "The bootstrap resamples patients from the same primary cohort.",

        "The five fold models have overlapping training sets.",

        "The paired comparison uses the same held-out patients.",

        "Statistical results are exploratory and do not establish external generalization.",

    ],

    "model1_files_modified": False,

    "model2_files_modified": False,

    "preserved_folds_modified": False,

    "elapsed_seconds": round(
        elapsed_seconds,
        2,
    ),

}

with open(
    OUTPUT_DIR / "step19e_final_summary.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=4,
    )


# ============================================================
# TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("STEP 19E — FINAL AUDIT SUMMARY")
print("=" * 78)

print("Aligned patients:", len(comparison))

print("\nMODEL 1 METRICS")

for key, value in metrics1.items():
    print(f"{key}: {value}")

print("\nMODEL 2 METRICS")

for key, value in metrics2.items():
    print(f"{key}: {value}")

print("\nMODEL 2 MINUS MODEL 1")

print(
    metrics_df[
        [
            "metric",
            "model1",
            "model2",
            "model2_minus_model1",
        ]
    ].to_string(index=False)
)

print("\nPAIRED PREDICTION DISAGREEMENT")

print(paired_table.to_string(index=False))

print("\nPAIRED BOOTSTRAP RESULTS")

print(
    bootstrap_df.to_string(index=False)
)

print("\nCOHORT COMPARISON")

print(
    cohort_comparison_df.to_string(index=False)
)

print("\nFOLD 5 INVESTIGATION")

print(
    json.dumps(
        fold5_summary,
        indent=4,
    )
)

print("\nERROR COUNTS")

print("Model 1 errors:", len(model1_errors))

print("Model 2 errors:", len(model2_errors))

print(
    "Model 2 corrected Model 1 errors:",
    len(model2_corrected_errors),
)

print(
    "Model 2 new errors:",
    len(new_model2_errors),
)

print("\nOUTPUT DIRECTORY:")

print(OUTPUT_DIR)

print("\nOriginal prediction files modified: NO")

print("Original folds modified: NO")

print("\nSTEP 19E: PASS")
