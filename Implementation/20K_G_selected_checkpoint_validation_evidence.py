
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

# ============================================================
# STEP 20K-G
# SELECTED-CHECKPOINT VALIDATION EVIDENCE INVESTIGATION
# READ-ONLY
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP20J_D = (
    ROOT / "results" / "model_development"
    / "step20j_d_exact_validation_reconstruction"
)

STEP20H = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
)

FOLD_ASSIGNMENTS = (
    STEP20H / "input_fold_assignments_audit_copy.csv"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20k_g_selected_checkpoint_validation_evidence"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]

EXPECTED_TOTAL = 75
EXPECTED_PER_FOLD = 15

EPS = 1e-12

# ============================================================
# 1. HELPERS
# ============================================================

def norm(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")

def find_column(df, aliases):

    lookup = {
        norm(column): column
        for column in df.columns
    }

    for alias in aliases:

        key = norm(alias)

        if key in lookup:
            return lookup[key]

    return None

def as_numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )

def safe_mean(series):

    values = as_numeric(series).dropna()

    if values.empty:
        return None

    return float(values.mean())

def safe_median(series):

    values = as_numeric(series).dropna()

    if values.empty:
        return None

    return float(values.median())

def safe_auc(y, p):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    if len(np.unique(y)) != 2:
        return None

    return float(
        roc_auc_score(y, p)
    )

def save_json(path, obj):

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            obj,
            f,
            indent=4,
            default=str,
        )

# ============================================================
# 2. DISCOVER STEP20J-D VALIDATION PREDICTIONS
# ============================================================


def discover_prediction_files():

    if not STEP20J_D.exists():
        raise FileNotFoundError(STEP20J_D)

    candidates = []

    # Strictly accept only the reconstructed internal-validation
    # prediction file. Never include held-out reconstruction.
    expected_file = (
        STEP20J_D
        / "step20j_d_internal_validation_predictions.csv"
    )

    if not expected_file.exists():
        raise FileNotFoundError(
            "Expected internal-validation prediction file "
            f"not found: {expected_file}"
        )

    preview = pd.read_csv(
        expected_file,
        nrows=5,
    )

    patient_col = find_column(
        preview,
        ["patient_id", "case_uid", "patient"],
    )

    label_col = find_column(
        preview,
        ["label", "target", "ground_truth", "actual_label"],
    )

    probability_col = find_column(
        preview,
        [
            "probability_positive",
            "positive_probability",
            "prob_positive",
            "probability",
        ],
    )

    fold_col = find_column(
        preview,
        ["fold", "fold_number"],
    )

    if (
        patient_col is None
        or label_col is None
        or probability_col is None
        or fold_col is None
    ):
        raise RuntimeError(
            "Internal-validation prediction file does not "
            "contain the required patient, label, probability "
            "and fold columns. Found: "
            f"{list(preview.columns)}"
        )

    candidates.append({

        "path": expected_file,

        "patient_col": patient_col,

        "label_col": label_col,

        "probability_col": probability_col,

        "fold_col": fold_col,
    })

    return candidates


# ============================================================
# 3. LOAD AND NORMALIZE PREDICTIONS
# ============================================================

def infer_fold_from_path(path):

    for parent in [path.parent, *path.parents]:

        match = re.search(
            r"fold[_\-\s]?([1-5])",
            parent.name,
            re.IGNORECASE,
        )

        if match:
            return int(match.group(1))

        if parent == STEP20J_D:
            break

    return None

def load_prediction_file(candidate):

    path = candidate["path"]

    df = pd.read_csv(path)

    patient_col = candidate["patient_col"]
    label_col = candidate["label_col"]
    probability_col = candidate["probability_col"]

    result = pd.DataFrame({

        "patient_id": df[patient_col].astype(str),

        "label": as_numeric(df[label_col]),

        "probability_positive": as_numeric(
            df[probability_col]
        ),
    })

    # Fold assignment.
    if candidate["fold_col"] is not None:

        result["fold"] = as_numeric(
            df[candidate["fold_col"]]
        )

    else:

        inferred_fold = infer_fold_from_path(path)

        if inferred_fold is None:

            raise RuntimeError(
                f"Cannot determine fold for {path}. "
                "No fold column or fold-specific parent folder."
            )

        result["fold"] = inferred_fold

    # Optional class-indexed Dirichlet parameters.
    alpha_negative_col = find_column(
        df,
        [
            "alpha_negative",
            "negative_alpha",
        ],
    )

    alpha_positive_col = find_column(
        df,
        [
            "alpha_positive",
            "positive_alpha",
        ],
    )

    if alpha_negative_col is not None:

        result["alpha_negative"] = as_numeric(
            df[alpha_negative_col]
        )

    if alpha_positive_col is not None:

        result["alpha_positive"] = as_numeric(
            df[alpha_positive_col]
        )

    # Optional direct evidence fields.
    positive_evidence_col = find_column(
        df,
        [
            "positive_evidence",
            "evidence_positive",
            "e_plus",
        ],
    )

    negative_evidence_col = find_column(
        df,
        [
            "negative_evidence",
            "evidence_negative",
            "e_minus",
        ],
    )

    if positive_evidence_col is not None:

        result["stored_positive_evidence"] = as_numeric(
            df[positive_evidence_col]
        )

    if negative_evidence_col is not None:

        result["stored_negative_evidence"] = as_numeric(
            df[negative_evidence_col]
        )

    # Optional uncertainty fields.
    for field, aliases in {

        "insufficiency": [
            "insufficiency",
            "uncertainty_insufficiency",
        ],

        "conflict": [
            "conflict",
            "conflict_uncertainty",
        ],

        "raw_jsd": [
            "raw_jsd",
            "jsd",
        ],

        "attention_entropy": [
            "attention_entropy",
        ],

        "total_evidence": [
            "total_evidence",
        ],

    }.items():

        source = find_column(
            df,
            aliases,
        )

        if source is not None:

            result[field] = as_numeric(
                df[source]
            )

    result["source_file"] = str(path)

    return result

# ============================================================
# 4. CHECK PREDICTION INTEGRITY
# ============================================================

def validate_predictions(df):

    required = [
        "patient_id",
        "label",
        "probability_positive",
        "fold",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing columns: {missing}"
        )

    if df[required].isna().any().any():
        raise RuntimeError(
            "Missing values in required prediction columns."
        )

    df["label"] = df["label"].astype(int)
    df["fold"] = df["fold"].astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise RuntimeError(
            "Unexpected label values."
        )

    if not set(df["fold"].unique()).issubset(set(FOLDS)):
        raise RuntimeError(
            "Unexpected fold values."
        )

    if not np.isfinite(
        df["probability_positive"].to_numpy(dtype=float)
    ).all():
        raise FloatingPointError(
            "Non-finite probabilities detected."
        )

    if (
        (df["probability_positive"] < 0).any()
        or (df["probability_positive"] > 1).any()
    ):
        raise ValueError(
            "Probability values outside [0,1]."
        )

    duplicate = df.duplicated(
        subset=["fold", "patient_id"],
        keep=False,
    )

    if duplicate.any():

        raise RuntimeError(
            "Duplicate patient predictions:\n"
            + df.loc[
                duplicate,
                ["fold", "patient_id", "source_file"],
            ].to_string(index=False)
        )

    if len(df) != EXPECTED_TOTAL:

        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} validation rows; "
            f"found {len(df)}. "
            "Inspect the discovered files before proceeding."
        )

    for fold in FOLDS:

        group = df[df["fold"] == fold]

        if len(group) != EXPECTED_PER_FOLD:

            raise RuntimeError(
                f"Fold {fold}: expected "
                f"{EXPECTED_PER_FOLD} validation patients, "
                f"found {len(group)}."
            )

        counts = group["label"].value_counts().to_dict()

        if counts.get(0, 0) != 10 or counts.get(1, 0) != 5:

            raise RuntimeError(
                f"Fold {fold}: expected 10 negatives "
                f"and 5 positives; found {counts}."
            )

    return df

# ============================================================
# 5. RECONSTRUCT EVIDENCE FROM ALPHA
# ============================================================

def reconstruct_evidence(df):

    has_alpha = (
        "alpha_negative" in df.columns
        and "alpha_positive" in df.columns
    )

    if has_alpha:

        if (
            df["alpha_negative"].isna().any()
            or df["alpha_positive"].isna().any()
        ):
            raise RuntimeError(
                "Missing alpha values in reconstructed predictions."
            )

        if (
            (df["alpha_negative"] < 1).any()
            or (df["alpha_positive"] < 1).any()
        ):
            raise RuntimeError(
                "Dirichlet alpha values below 1."
            )

        # Class index 0 = negative, index 1 = positive.
        df["evidence_negative"] = (
            df["alpha_negative"] - 1.0
        )

        df["evidence_positive"] = (
            df["alpha_positive"] - 1.0
        )

        df["total_evidence_reconstructed"] = (
            df["evidence_negative"]
            + df["evidence_positive"]
        )

        df["positive_evidence_share"] = (
            df["evidence_positive"]
            / df["total_evidence_reconstructed"].clip(
                lower=EPS
            )
        )

        df["insufficiency_reconstructed"] = (
            2.0
            / (
                2.0
                + df["total_evidence_reconstructed"]
            )
        )

        df["probability_from_alpha"] = (
            df["alpha_positive"]
            / (
                df["alpha_negative"]
                + df["alpha_positive"]
            )
        )

        df["alpha_probability_difference"] = (
            df["probability_positive"]
            - df["probability_from_alpha"]
        )

        max_difference = float(
            df["alpha_probability_difference"]
            .abs()
            .max()
        )

        if max_difference > 1e-6:

            raise RuntimeError(
                "Alpha/probability consistency failed. "
                f"Maximum difference: {max_difference}"
            )

    else:

        print(
            "WARNING: Alpha parameters not present. "
            "Evidence reconstruction unavailable."
        )

        max_difference = None

    # Compare stored evidence fields if present.
    if (
        has_alpha
        and "stored_positive_evidence" in df.columns
    ):

        df["stored_positive_evidence_difference"] = (
            df["stored_positive_evidence"]
            - df["evidence_positive"]
        )

    if (
        has_alpha
        and "stored_negative_evidence" in df.columns
    ):

        df["stored_negative_evidence_difference"] = (
            df["stored_negative_evidence"]
            - df["evidence_negative"]
        )

    return df, max_difference

# ============================================================
# 6. PATIENT-LEVEL CLASSIFICATION
# ============================================================

def add_predictions(df):

    df = df.copy()

    df["predicted_label"] = (
        df["probability_positive"] >= 0.5
    ).astype(int)

    df["correct"] = (
        df["predicted_label"] == df["label"]
    )

    df["error_type"] = "correct"

    df.loc[
        (df["label"] == 1)
        & (df["predicted_label"] == 0),
        "error_type",
    ] = "false_negative"

    df.loc[
        (df["label"] == 0)
        & (df["predicted_label"] == 1),
        "error_type",
    ] = "false_positive"

    df["probability_margin_from_threshold"] = (
        df["probability_positive"] - 0.5
    )

    return df

# ============================================================
# 7. FOLD-WISE SUMMARY
# ============================================================

def fold_summary(df):

    rows = []

    for fold, group in df.groupby("fold"):

        y = group["label"].to_numpy(dtype=int)

        p = group[
            "probability_positive"
        ].to_numpy(dtype=float)

        pred = group["predicted_label"].to_numpy(dtype=int)

        tp = int(((y == 1) & (pred == 1)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())

        positive = group[group["label"] == 1]
        negative = group[group["label"] == 0]

        row = {

            "fold": int(fold),

            "patients": len(group),

            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,

            "accuracy": (tp + tn) / len(group),

            "sensitivity": (
                tp / (tp + fn)
                if tp + fn
                else None
            ),

            "specificity": (
                tn / (tn + fp)
                if tn + fp
                else None
            ),

            "roc_auc": safe_auc(y, p),

            "brier_score": float(
                brier_score_loss(y, p)
            ),

            "log_loss": float(
                log_loss(
                    y,
                    np.clip(p, EPS, 1 - EPS),
                    labels=[0, 1],
                )
            ),

            "positive_probability_mean": safe_mean(
                positive["probability_positive"]
            ),

            "negative_probability_mean": safe_mean(
                negative["probability_positive"]
            ),

            "positive_probability_median": safe_median(
                positive["probability_positive"]
            ),

            "negative_probability_median": safe_median(
                negative["probability_positive"]
            ),
        }

        if "evidence_positive" in group.columns:

            row["positive_evidence_actual_positive_mean"] = (
                safe_mean(positive["evidence_positive"])
            )

            row["positive_evidence_actual_negative_mean"] = (
                safe_mean(negative["evidence_positive"])
            )

            row["negative_evidence_actual_positive_mean"] = (
                safe_mean(positive["evidence_negative"])
            )

            row["negative_evidence_actual_negative_mean"] = (
                safe_mean(negative["evidence_negative"])
            )

            row["positive_evidence_share_actual_positive"] = (
                safe_mean(positive["positive_evidence_share"])
            )

            row["positive_evidence_share_actual_negative"] = (
                safe_mean(negative["positive_evidence_share"])
            )

            row["insufficiency_actual_positive_mean"] = (
                safe_mean(
                    positive["insufficiency_reconstructed"]
                )
            )

            row["insufficiency_actual_negative_mean"] = (
                safe_mean(
                    negative["insufficiency_reconstructed"]
                )
            )

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 8. CLASS-WISE EVIDENCE SUMMARY
# ============================================================

def class_evidence_summary(df):

    rows = []

    fields = [
        "probability_positive",
        "evidence_positive",
        "evidence_negative",
        "total_evidence_reconstructed",
        "positive_evidence_share",
        "insufficiency_reconstructed",
        "conflict",
        "raw_jsd",
        "attention_entropy",
    ]

    for fold, group in df.groupby("fold"):

        for label in [0, 1]:

            subset = group[
                group["label"] == label
            ]

            row = {

                "fold": int(fold),

                "actual_class": (
                    "positive" if label == 1 else "negative"
                ),

                "patients": len(subset),
            }

            for field in fields:

                if field not in subset.columns:
                    continue

                row[f"{field}_mean"] = safe_mean(
                    subset[field]
                )

                row[f"{field}_median"] = safe_median(
                    subset[field]
                )

            rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 9. PATIENT-LEVEL ERROR INVESTIGATION
# ============================================================

def build_error_report(df):

    errors = df[
        df["error_type"] != "correct"
    ].copy()

    preferred = [
        "fold",
        "patient_id",
        "label",
        "predicted_label",
        "error_type",
        "probability_positive",
        "probability_margin_from_threshold",
        "alpha_negative",
        "alpha_positive",
        "evidence_negative",
        "evidence_positive",
        "total_evidence_reconstructed",
        "positive_evidence_share",
        "insufficiency_reconstructed",
        "conflict",
        "raw_jsd",
        "attention_entropy",
    ]

    columns = [
        column
        for column in preferred
        if column in errors.columns
    ]

    return errors[columns].sort_values(
        ["fold", "error_type", "patient_id"]
    )

# ============================================================
# 10. INNER-VALIDATION ASSIGNMENT CROSS-CHECK
# ============================================================

def verify_against_assignments(df):

    if not FOLD_ASSIGNMENTS.exists():

        return {
            "status": "ASSIGNMENT_FILE_NOT_FOUND",
        }

    assignments = pd.read_csv(
        FOLD_ASSIGNMENTS
    )

    required = {
        "patient_id",
        "fold",
        "role",
        "label",
    }

    missing = required - set(assignments.columns)

    if missing:

        return {
            "status": "ASSIGNMENT_COLUMNS_MISSING",
            "missing": sorted(missing),
        }

    assignments["patient_id"] = (
        assignments["patient_id"].astype(str)
    )

    assignments["fold"] = (
        pd.to_numeric(
            assignments["fold"],
            errors="raise",
        ).astype(int)
    )

    assignments["label"] = (
        pd.to_numeric(
            assignments["label"],
            errors="raise",
        ).astype(int)
    )

    role = assignments["role"].astype(str).str.lower()

    validation = assignments[
        role.isin([
            "validation",
            "val",
            "internal_validation",
        ])
    ].copy()

    # Some assignment copies only record train/test.
    if validation.empty:

        return {
            "status": "VALIDATION_ROLE_NOT_PRESENT",
            "available_roles": sorted(
                assignments["role"].astype(str).unique().tolist()
            ),
            "note": (
                "The exact split was reconstructed by Step20J-D. "
                "This assignment copy does not expose validation "
                "patients as a separate role."
            ),
        }

    expected = validation[
        ["patient_id", "fold", "label"]
    ].drop_duplicates()

    actual = df[
        ["patient_id", "fold", "label"]
    ].drop_duplicates()

    merged = expected.merge(
        actual,
        on=["patient_id", "fold", "label"],
        how="outer",
        indicator=True,
    )

    return {

        "status": (
            "PASS"
            if (merged["_merge"] == "both").all()
            else "MISMATCH"
        ),

        "assignment_validation_rows": len(expected),

        "prediction_rows": len(actual),

        "matched_rows": int(
            (merged["_merge"] == "both").sum()
        ),

        "unmatched_rows": int(
            (merged["_merge"] != "both").sum()
        ),
    }

# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-G — SELECTED-CHECKPOINT VALIDATION EVIDENCE")
    print("=" * 88)

    print("Input:", STEP20J_D)
    print("Output:", OUTPUT)

    # --------------------------------------------------------
    # Discover candidate prediction files.
    # --------------------------------------------------------

    candidates = discover_prediction_files()

    print("\nCandidate prediction files:", len(candidates))

    for candidate in candidates:
        print(" -", candidate["path"])

    if not candidates:

        raise RuntimeError(
            "No suitable reconstructed validation prediction "
            "CSV was found in Step20J-D. "
            "Inspect the Step20J-D output directory and identify "
            "the exact validation prediction filename."
        )

    # --------------------------------------------------------
    # Load candidate files.
    # --------------------------------------------------------

    frames = []

    for candidate in candidates:

        frame = load_prediction_file(candidate)

        frames.append(frame)

    predictions = pd.concat(
        frames,
        ignore_index=True,
    )

    # Remove exact duplicate records caused by overlapping
    # discovery, but reject conflicting duplicates.
    duplicate_key = [
        "fold",
        "patient_id",
    ]

    duplicated = predictions.duplicated(
        subset=duplicate_key,
        keep=False,
    )

    if duplicated.any():

        duplicate_rows = predictions.loc[
            duplicated
        ].sort_values(
            duplicate_key
        )

        compare_columns = [
            "label",
            "probability_positive",
        ]

        conflicting = (
            duplicate_rows.groupby(
                duplicate_key
            )[compare_columns]
            .nunique()
            .max(axis=1)
        )

        if (conflicting > 1).any():

            raise RuntimeError(
                "Conflicting duplicate predictions found:\n"
                + duplicate_rows.to_string(index=False)
            )

        predictions = predictions.drop_duplicates(
            subset=duplicate_key,
            keep="first",
        )

    predictions = validate_predictions(
        predictions
    )

    predictions, alpha_max_difference = (
        reconstruct_evidence(predictions)
    )

    predictions = add_predictions(
        predictions
    )

    # --------------------------------------------------------
    # Fold-level analyses.
    # --------------------------------------------------------

    fold_df = fold_summary(
        predictions
    )

    class_df = class_evidence_summary(
        predictions
    )

    error_df = build_error_report(
        predictions
    )

    assignment_check = verify_against_assignments(
        predictions
    )

    # --------------------------------------------------------
    # Overall metrics.
    # --------------------------------------------------------

    y = predictions["label"].to_numpy(dtype=int)

    p = predictions[
        "probability_positive"
    ].to_numpy(dtype=float)

    predicted = (
        p >= 0.5
    ).astype(int)

    overall = {

        "patients": len(predictions),

        "positive_patients": int(
            (y == 1).sum()
        ),

        "negative_patients": int(
            (y == 0).sum()
        ),

        "true_positive": int(
            ((y == 1) & (predicted == 1)).sum()
        ),

        "true_negative": int(
            ((y == 0) & (predicted == 0)).sum()
        ),

        "false_positive": int(
            ((y == 0) & (predicted == 1)).sum()
        ),

        "false_negative": int(
            ((y == 1) & (predicted == 0)).sum()
        ),

        "accuracy": float(
            np.mean(y == predicted)
        ),

        "roc_auc": safe_auc(y, p),

        "brier_score": float(
            brier_score_loss(y, p)
        ),

        "log_loss": float(
            log_loss(
                y,
                np.clip(p, EPS, 1 - EPS),
                labels=[0, 1],
            )
        ),

        "alpha_probability_max_difference": (
            alpha_max_difference
        ),

        "threshold_used_for_diagnosis": 0.5,

        "threshold_changed": False,
    }

    if "evidence_positive" in predictions.columns:

        overall["positive_evidence_mean"] = safe_mean(
            predictions["evidence_positive"]
        )

        overall["negative_evidence_mean"] = safe_mean(
            predictions["evidence_negative"]
        )

        overall["total_evidence_mean"] = safe_mean(
            predictions["total_evidence_reconstructed"]
        )

        overall["positive_evidence_share_mean"] = safe_mean(
            predictions["positive_evidence_share"]
        )

        overall["insufficiency_mean"] = safe_mean(
            predictions["insufficiency_reconstructed"]
        )

    # --------------------------------------------------------
    # Save outputs.
    # --------------------------------------------------------

    predictions.to_csv(
        OUTPUT / "step20k_g_validation_patient_predictions.csv",
        index=False,
    )

    fold_df.to_csv(
        OUTPUT / "step20k_g_fold_validation_summary.csv",
        index=False,
    )

    class_df.to_csv(
        OUTPUT / "step20k_g_classwise_evidence_summary.csv",
        index=False,
    )

    error_df.to_csv(
        OUTPUT / "step20k_g_validation_error_cases.csv",
        index=False,
    )

    save_json(
        OUTPUT / "step20k_g_assignment_integrity.json",
        assignment_check,
    )

    summary = {

        "step": "20K-G",

        "status": "COMPLETED",

        "patients": len(predictions),

        "folds": FOLDS,

        "overall_metrics": overall,

        "assignment_integrity": assignment_check,

        "read_only": True,

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "checkpoint_selection_changed": False,

        "threshold_changed": False,

        "retraining_performed": False,

        "outputs": [
            "step20k_g_validation_patient_predictions.csv",
            "step20k_g_fold_validation_summary.csv",
            "step20k_g_classwise_evidence_summary.csv",
            "step20k_g_validation_error_cases.csv",
            "step20k_g_assignment_integrity.json",
        ],
    }

    save_json(
        OUTPUT / "step20k_g_summary.json",
        summary,
    )

    # --------------------------------------------------------
    # Terminal report.
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("OVERALL VALIDATION METRICS")
    print("=" * 88)

    print(
        json.dumps(
            overall,
            indent=4,
        )
    )

    print("\n" + "=" * 88)
    print("FOLD-WISE VALIDATION SUMMARY")
    print("=" * 88)

    print(
        fold_df.to_string(
            index=False,
        )
    )

    print("\n" + "=" * 88)
    print("CLASS-WISE EVIDENCE")
    print("=" * 88)

    print(
        class_df.to_string(
            index=False,
        )
    )

    print("\n" + "=" * 88)
    print("VALIDATION ERROR CASES")
    print("=" * 88)

    if error_df.empty:
        print("No validation errors at threshold 0.5.")
    else:
        print(
            error_df.to_string(
                index=False,
            )
        )

    print("\n" + "=" * 88)
    print("ASSIGNMENT INTEGRITY")
    print("=" * 88)

    print(
        json.dumps(
            assignment_check,
            indent=4,
        )
    )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP_20K_G_COMPLETED")

if __name__ == "__main__":
    main()