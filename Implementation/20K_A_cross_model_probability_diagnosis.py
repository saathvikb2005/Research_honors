
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)


# ============================================================
# STEP 20K-A
# CROSS-MODEL PROBABILITY AND CALIBRATION DIAGNOSIS
# ============================================================

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results" / "model_development"

MODEL_DIRS = {
    "Model1": RESULTS / "step10_oof_audit",
    "Model2": RESULTS / "step19d_model2_training",
    "ECD_MIL": RESULTS / "step20h_ecd_mil_v2_retraining",
}

ECD_VALIDATION_FILE = (
    RESULTS
    / "step20j_d_exact_validation_reconstruction"
    / "step20j_d_internal_validation_predictions.csv"
)

OUTPUT = (
    RESULTS
    / "step20k_a_cross_model_probability_diagnosis"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_PATIENTS = 122
EXPECTED_FOLDS = {1, 2, 3, 4, 5}

PROBABILITY_COLUMNS = [
    "probability_positive",
    "positive_probability",
    "prob_pos",
    "probability",
    "prob",
    "ensemble_probability",
]

REQUIRED_COLUMNS = {
    "patient_id",
    "label",
    "fold",
}


# ============================================================
# 1. FILE DISCOVERY
# ============================================================

def discover_oof_file(model_name, folder):

    if not folder.exists():
        raise FileNotFoundError(
            f"{model_name} folder not found: {folder}"
        )

    candidates = []

    for path in folder.rglob("*.csv"):

        try:
            df = pd.read_csv(path, nrows=5)
        except Exception:
            continue

        columns = set(df.columns)

        if not REQUIRED_COLUMNS.issubset(columns):
            continue

        if not any(
            column in columns
            for column in PROBABILITY_COLUMNS
        ):
            continue

        name = path.name.lower()

        # Prefer explicit OOF prediction files.
        score = 0

        if "oof" in name:
            score += 10

        if "prediction" in name:
            score += 5

        if "summary" in name:
            score -= 10

        if "audit" in name:
            score -= 2

        candidates.append({
            "path": path,
            "score": score,
            "columns": sorted(columns),
        })

    if not candidates:
        raise RuntimeError(
            f"No suitable OOF CSV found for {model_name} "
            f"inside {folder}"
        )

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    best_score = candidates[0]["score"]

    best = [
        x for x in candidates
        if x["score"] == best_score
    ]

    if len(best) != 1:

        print(
            f"\nAMBIGUOUS FILES FOR {model_name}:"
        )

        for item in best:
            print(item["path"])

        raise RuntimeError(
            f"Multiple equally suitable files for {model_name}. "
            "Resolve the input path before proceeding."
        )

    selected = best[0]["path"]

    print(f"\n{model_name} OOF file:")
    print(selected)

    return selected


# ============================================================
# 2. NORMALIZE OOF DATA
# ============================================================

def load_oof(model_name, path):

    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"{model_name}: missing columns {missing}"
        )

    probability_column = next(
        (
            column
            for column in PROBABILITY_COLUMNS
            if column in df.columns
        ),
        None,
    )

    if probability_column is None:
        raise ValueError(
            f"{model_name}: no recognized probability column."
        )

    result = pd.DataFrame()

    result["patient_id"] = (
        df["patient_id"].astype(str)
    )

    result["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    result["fold"] = pd.to_numeric(
        df["fold"],
        errors="raise",
    ).astype(int)

    result["probability"] = pd.to_numeric(
        df[probability_column],
        errors="raise",
    ).astype(float)

    if "cohort" in df.columns:
        result["cohort"] = (
            df["cohort"].astype(str)
        )
    else:
        result["cohort"] = "UNKNOWN"

    result["model"] = model_name

    if result["patient_id"].duplicated().any():
        raise RuntimeError(
            f"{model_name}: duplicate patient IDs."
        )

    if len(result) != EXPECTED_PATIENTS:
        raise RuntimeError(
            f"{model_name}: expected {EXPECTED_PATIENTS} "
            f"patients, found {len(result)}."
        )

    if not set(result["fold"].unique()) == EXPECTED_FOLDS:
        raise RuntimeError(
            f"{model_name}: unexpected fold assignments."
        )

    if not set(result["label"].unique()).issubset({0, 1}):
        raise RuntimeError(
            f"{model_name}: labels must be binary 0/1."
        )

    if not np.isfinite(
        result["probability"].to_numpy()
    ).all():
        raise RuntimeError(
            f"{model_name}: non-finite probabilities."
        )

    if (
        (result["probability"] < 0).any()
        or (result["probability"] > 1).any()
    ):
        raise RuntimeError(
            f"{model_name}: probabilities outside [0,1]."
        )

    return result


# ============================================================
# 3. CALIBRATION METRICS
# ============================================================

def calculate_ece(y, p, bins=10):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    edges = np.linspace(0.0, 1.0, bins + 1)

    ece = 0.0
    bin_rows = []

    for i in range(bins):

        lower = edges[i]
        upper = edges[i + 1]

        if i == bins - 1:
            mask = (
                (p >= lower)
                & (p <= upper)
            )
        else:
            mask = (
                (p >= lower)
                & (p < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        mean_confidence = float(
            p[mask].mean()
        )

        observed_frequency = float(
            y[mask].mean()
        )

        contribution = (
            count / len(y)
        ) * abs(
            mean_confidence - observed_frequency
        )

        ece += contribution

        bin_rows.append({

            "bin": i + 1,
            "lower": lower,
            "upper": upper,
            "count": count,
            "mean_probability": mean_confidence,
            "observed_positive_rate": observed_frequency,
            "absolute_gap": abs(
                mean_confidence - observed_frequency
            ),
        })

    return float(ece), bin_rows


# ============================================================
# 4. METRICS
# ============================================================

def calculate_metrics(df):

    y = df["label"].to_numpy(dtype=int)

    p = df["probability"].to_numpy(dtype=float)

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    ece, _ = calculate_ece(y, p)

    result = {

        "patients": int(len(df)),

        "positive_patients": int((y == 1).sum()),

        "negative_patients": int((y == 0).sum()),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "accuracy": float(
            accuracy_score(y, pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),

        "sensitivity": float(
            tp / (tp + fn)
        ) if tp + fn else None,

        "specificity": float(
            tn / (tn + fp)
        ) if tn + fp else None,

        "roc_auc": float(
            roc_auc_score(y, p)
        ) if len(np.unique(y)) == 2 else None,

        "brier_score": float(
            brier_score_loss(y, p)
        ),

        "log_loss": float(
            log_loss(
                y,
                np.clip(p, 1e-7, 1 - 1e-7),
                labels=[0, 1],
            )
        ),

        "ece_10_bins": ece,

        "mean_probability": float(p.mean()),

        "mean_positive_probability": float(
            p[y == 1].mean()
        ) if (y == 1).any() else None,

        "mean_negative_probability": float(
            p[y == 0].mean()
        ) if (y == 0).any() else None,

        "positive_probability_median": float(
            np.median(p[y == 1])
        ) if (y == 1).any() else None,

        "negative_probability_median": float(
            np.median(p[y == 0])
        ) if (y == 0).any() else None,

        "positive_probability_min": float(
            p[y == 1].min()
        ) if (y == 1).any() else None,

        "negative_probability_max": float(
            p[y == 0].max()
        ) if (y == 0).any() else None,
    }

    return result


# ============================================================
# 5. FOLD-WISE PROBABILITY DIAGNOSTICS
# ============================================================

def fold_diagnostics(df):

    rows = []

    for fold, group in df.groupby("fold"):

        metrics = calculate_metrics(group)

        metrics["fold"] = int(fold)

        rows.append(metrics)

    return pd.DataFrame(rows)


# ============================================================
# 6. COHORT-WISE DIAGNOSTICS
# ============================================================

def cohort_diagnostics(df):

    rows = []

    for cohort, group in df.groupby("cohort"):

        if group["label"].nunique() < 2:
            metrics = {
                "patients": len(group),
                "positive_patients": int(
                    (group["label"] == 1).sum()
                ),
                "negative_patients": int(
                    (group["label"] == 0).sum()
                ),
                "mean_probability": float(
                    group["probability"].mean()
                ),
                "note": (
                    "Single-class cohort; AUC and "
                    "within-cohort calibration interpretation "
                    "are limited."
                ),
            }
        else:
            metrics = calculate_metrics(group)

        metrics["cohort"] = cohort

        rows.append(metrics)

    return pd.DataFrame(rows)


# ============================================================
# 7. PROBABILITY DISTRIBUTION SUMMARY
# ============================================================

def probability_distribution(df):

    rows = []

    for model, model_df in df.groupby("model"):

        for label, group in model_df.groupby("label"):

            p = group["probability"].to_numpy()

            rows.append({

                "model": model,

                "class_label": int(label),

                "patients": len(group),

                "mean": float(np.mean(p)),

                "std": float(np.std(p)),

                "median": float(np.median(p)),

                "q10": float(np.quantile(p, 0.10)),

                "q25": float(np.quantile(p, 0.25)),

                "q75": float(np.quantile(p, 0.75)),

                "q90": float(np.quantile(p, 0.90)),

                "minimum": float(np.min(p)),

                "maximum": float(np.max(p)),

                "below_0_5": int((p < 0.5).sum()),

                "at_or_above_0_5": int(
                    (p >= 0.5).sum()
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# 8. ECD INTERNAL VALIDATION — SEPARATE ANALYSIS
# ============================================================


def analyze_ecd_validation():

    if not ECD_VALIDATION_FILE.exists():
        raise FileNotFoundError(
            ECD_VALIDATION_FILE
        )

    df = pd.read_csv(ECD_VALIDATION_FILE)

    required = {
        "patient_id",
        "label",
        "fold",
        "probability_positive",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "ECD validation file missing columns: "
            f"{missing}"
        )

    df = df.rename(
        columns={
            "probability_positive": "probability"
        }
    )

    df["patient_id"] = (
        df["patient_id"].astype(str)
    )

    df["label"] = pd.to_numeric(
        df["label"], errors="raise"
    ).astype(int)

    df["fold"] = pd.to_numeric(
        df["fold"], errors="raise"
    ).astype(int)

    df["probability"] = pd.to_numeric(
        df["probability"], errors="raise"
    ).astype(float)

    if len(df) != 75:
        raise RuntimeError(
            f"Expected 75 validation records; "
            f"found {len(df)}."
        )

    if set(df["fold"].unique()) != EXPECTED_FOLDS:
        raise RuntimeError(
            "Unexpected validation fold assignments."
        )

    # Repeated patients across different folds are expected.
    # Duplicates within an individual fold are not allowed.
    duplicate_mask = df.duplicated(
        subset=["fold", "patient_id"],
        keep=False,
    )

    if duplicate_mask.any():

        duplicates = df.loc[
            duplicate_mask,
            ["fold", "patient_id"],
        ]

        raise RuntimeError(
            "Duplicate patient within a fold:\n"
            f"{duplicates.to_string(index=False)}"
        )

    if not np.isfinite(
        df["probability"].to_numpy()
    ).all():
        raise RuntimeError(
            "Non-finite validation probabilities."
        )

    if (
        (df["probability"] < 0).any()
        or (df["probability"] > 1).any()
    ):
        raise RuntimeError(
            "Validation probabilities outside [0,1]."
        )

    print("\nECD internal-validation integrity:")
    print("Validation records:", len(df))
    print(
        "Unique patients across folds:",
        df["patient_id"].nunique(),
    )
    print(
        "Repeated patients across folds:",
        int(
            df["patient_id"].duplicated().sum()
        ),
    )

    print("\nRecords per fold:")
    print(
        df.groupby("fold").size().to_string()
    )

    df["model"] = "ECD_MIL_INTERNAL_VALIDATION"

    return df

# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-A — CROSS-MODEL PROBABILITY DIAGNOSIS")
    print("=" * 88)

    print("Root:", ROOT)
    print("Output:", OUTPUT)

    loaded = {}

    # --------------------------------------------------------
    # Load three OOF datasets
    # --------------------------------------------------------

    for model_name, folder in MODEL_DIRS.items():

        path = discover_oof_file(
            model_name,
            folder,
        )

        loaded[model_name] = load_oof(
            model_name,
            path,
        )

    # --------------------------------------------------------
    # Patient alignment
    # --------------------------------------------------------

    reference = loaded["Model1"].copy()

    reference = reference.sort_values(
        "patient_id"
    ).reset_index(drop=True)

    for model_name in ["Model2", "ECD_MIL"]:

        current = loaded[model_name].copy()

        current = current.sort_values(
            "patient_id"
        ).reset_index(drop=True)

        if not np.array_equal(
            reference["patient_id"].to_numpy(),
            current["patient_id"].to_numpy(),
        ):
            raise RuntimeError(
                f"{model_name}: patient IDs do not align "
                "with Model1."
            )

        if not np.array_equal(
            reference["label"].to_numpy(),
            current["label"].to_numpy(),
        ):
            raise RuntimeError(
                f"{model_name}: labels do not align."
            )

        if not np.array_equal(
            reference["fold"].to_numpy(),
            current["fold"].to_numpy(),
        ):
            raise RuntimeError(
                f"{model_name}: fold assignments differ."
            )

        if not np.array_equal(
            reference["cohort"].to_numpy(),
            current["cohort"].to_numpy(),
        ):
            raise RuntimeError(
                f"{model_name}: cohort assignments differ."
            )

        print(
            f"{model_name}: patient, label, fold and "
            "cohort alignment PASS"
        )

    # --------------------------------------------------------
    # Combine OOF
    # --------------------------------------------------------

    oof = pd.concat(
        list(loaded.values()),
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    overall_rows = []

    for model_name, group in oof.groupby("model"):

        metrics = calculate_metrics(group)

        metrics["model"] = model_name

        overall_rows.append(metrics)

    overall_df = pd.DataFrame(overall_rows)

    # --------------------------------------------------------
    # Fold-wise metrics
    # --------------------------------------------------------

    fold_frames = []

    for model_name, group in oof.groupby("model"):

        result = fold_diagnostics(group)

        result["model"] = model_name

        fold_frames.append(result)

    fold_df = pd.concat(
        fold_frames,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Cohort metrics
    # --------------------------------------------------------

    cohort_frames = []

    for model_name, group in oof.groupby("model"):

        result = cohort_diagnostics(group)

        result["model"] = model_name

        cohort_frames.append(result)

    cohort_df = pd.concat(
        cohort_frames,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Probability distributions
    # --------------------------------------------------------

    distribution_df = probability_distribution(
        oof
    )

    # --------------------------------------------------------
    # Reliability bins
    # --------------------------------------------------------

    reliability_rows = []

    for model_name, group in oof.groupby("model"):

        _, bins = calculate_ece(
            group["label"],
            group["probability"],
            bins=10,
        )

        for row in bins:

            row["model"] = model_name

            reliability_rows.append(row)

    reliability_df = pd.DataFrame(
        reliability_rows
    )

    # --------------------------------------------------------
    # ECD internal validation, kept separate
    # --------------------------------------------------------

    ecd_validation = analyze_ecd_validation()

    ecd_validation_overall = calculate_metrics(
        ecd_validation
    )

    ecd_validation_folds = fold_diagnostics(
        ecd_validation
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    oof.to_csv(
        OUTPUT / "step20k_a_aligned_oof_predictions.csv",
        index=False,
    )

    overall_df.to_csv(
        OUTPUT / "step20k_a_overall_metrics.csv",
        index=False,
    )

    fold_df.to_csv(
        OUTPUT / "step20k_a_fold_metrics.csv",
        index=False,
    )

    cohort_df.to_csv(
        OUTPUT / "step20k_a_cohort_metrics.csv",
        index=False,
    )

    distribution_df.to_csv(
        OUTPUT / "step20k_a_probability_distributions.csv",
        index=False,
    )

    reliability_df.to_csv(
        OUTPUT / "step20k_a_reliability_bins.csv",
        index=False,
    )

    ecd_validation.to_csv(
        OUTPUT / "step20k_a_ecd_internal_validation.csv",
        index=False,
    )

    ecd_validation_folds.to_csv(
        OUTPUT / "step20k_a_ecd_validation_fold_metrics.csv",
        index=False,
    )

    summary = {

        "step": "20K-A",

        "status": "COMPLETED",

        "oof_patients_per_model": EXPECTED_PATIENTS,

        "models": list(MODEL_DIRS.keys()),

        "patient_alignment": "PASS",

        "label_alignment": "PASS",

        "fold_alignment": "PASS",

        "cohort_alignment": "PASS",

        "threshold": 0.5,

        "calibration_method": (
            "Diagnostic only. No calibration fitting."
        ),

        "ecd_internal_validation_patients": (
            len(ecd_validation)
        ),

        "ecd_internal_validation_metrics": (
            ecd_validation_overall
        ),

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "outputs": [
            "step20k_a_aligned_oof_predictions.csv",
            "step20k_a_overall_metrics.csv",
            "step20k_a_fold_metrics.csv",
            "step20k_a_cohort_metrics.csv",
            "step20k_a_probability_distributions.csv",
            "step20k_a_reliability_bins.csv",
            "step20k_a_ecd_internal_validation.csv",
            "step20k_a_ecd_validation_fold_metrics.csv",
        ],
    }

    with (
        OUTPUT / "step20k_a_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            default=str,
        )

    # --------------------------------------------------------
    # Terminal report
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("OVERALL OOF METRICS")
    print("=" * 88)

    print(
        overall_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("FOLD-WISE METRICS")
    print("=" * 88)

    print(
        fold_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("PROBABILITY DISTRIBUTIONS")
    print("=" * 88)

    print(
        distribution_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("ECD INTERNAL VALIDATION — SEPARATE")
    print("=" * 88)

    print(
        json.dumps(
            ecd_validation_overall,
            indent=4,
        )
    )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP_20K_A_COMPLETED")


if __name__ == "__main__":
    main()
