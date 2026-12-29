
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

# ============================================================
# STEP 20K-B
# LOGIT, EVIDENCE AND FOLD-SHIFT DIAGNOSIS
# READ-ONLY ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
    / "ecd_mil_v2_oof_predictions.csv"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20k_b_logit_evidence_fold_diagnosis"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

EXPECTED_PATIENTS = 122
EXPECTED_FOLDS = {1, 2, 3, 4, 5}

EPS = 1e-12

# ============================================================
# 1. UTILITIES
# ============================================================

def safe_float(value):

    if pd.isna(value):
        return None

    value = float(value)

    if not np.isfinite(value):
        return None

    return value

def safe_auc(y, scores):

    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(y)) < 2:
        return None

    return float(
        roc_auc_score(y, scores)
    )

def safe_spearman(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3:
        return None, None

    if np.std(x) == 0 or np.std(y) == 0:
        return None, None

    result = spearmanr(x, y)

    return (
        safe_float(result.statistic),
        safe_float(result.pvalue),
    )

def describe(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {}

    return {

        "n": int(len(values)),

        "mean": float(np.mean(values)),

        "std": float(np.std(values)),

        "median": float(np.median(values)),

        "q10": float(np.quantile(values, 0.10)),

        "q25": float(np.quantile(values, 0.25)),

        "q75": float(np.quantile(values, 0.75)),

        "q90": float(np.quantile(values, 0.90)),

        "minimum": float(np.min(values)),

        "maximum": float(np.max(values)),
    }

# ============================================================
# 2. LOAD AND VALIDATE OOF DATA
# ============================================================

def load_data():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT)

    required = {
        "patient_id",
        "label",
        "fold",
        "probability_positive",
        "alpha_negative",
        "alpha_positive",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Missing required OOF columns: "
            f"{sorted(missing)}"
        )

    numeric_columns = [
        "label",
        "fold",
        "probability_positive",
        "alpha_negative",
        "alpha_positive",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    df["patient_id"] = (
        df["patient_id"].astype(str)
    )

    df["label"] = df["label"].astype(int)
    df["fold"] = df["fold"].astype(int)

    if len(df) != EXPECTED_PATIENTS:
        raise RuntimeError(
            f"Expected {EXPECTED_PATIENTS} patients; "
            f"found {len(df)}."
        )

    if df["patient_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate patient IDs in OOF data."
        )

    if set(df["fold"].unique()) != EXPECTED_FOLDS:
        raise RuntimeError(
            "Unexpected fold assignments."
        )

    if set(df["label"].unique()) != {0, 1}:
        raise RuntimeError(
            "Expected binary labels 0 and 1."
        )

    numeric = df[
        [
            "probability_positive",
            "alpha_negative",
            "alpha_positive",
        ]
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        raise FloatingPointError(
            "Non-finite required OOF values."
        )

    if (
        (df["alpha_negative"] <= 0).any()
        or (df["alpha_positive"] <= 0).any()
    ):
        raise ValueError(
            "Dirichlet alpha parameters must be positive."
        )

    if (
        (df["probability_positive"] < 0).any()
        or (df["probability_positive"] > 1).any()
    ):
        raise ValueError(
            "Probability outside [0,1]."
        )

    return df

# ============================================================
# 3. RECONSTRUCT CLASS EVIDENCE
# ============================================================

def reconstruct_evidence(df):

    result = df.copy()

    # Class-index interpretation:
    # alpha[0] = negative class
    # alpha[1] = positive class
    #
    # Do NOT use the old positive_evidence /
    # negative_evidence columns.

    result["evidence_negative"] = (
        result["alpha_negative"] - 1.0
    )

    result["evidence_positive"] = (
        result["alpha_positive"] - 1.0
    )

    if (
        (result["evidence_negative"] < -1e-6).any()
        or (result["evidence_positive"] < -1e-6).any()
    ):
        raise ValueError(
            "Negative reconstructed evidence detected."
        )

    result["evidence_negative"] = (
        result["evidence_negative"].clip(lower=0)
    )

    result["evidence_positive"] = (
        result["evidence_positive"].clip(lower=0)
    )

    result["total_evidence_reconstructed"] = (
        result["evidence_negative"]
        + result["evidence_positive"]
    )

    result["alpha_sum"] = (
        result["alpha_negative"]
        + result["alpha_positive"]
    )

    result["probability_positive_reconstructed"] = (
        result["alpha_positive"]
        / result["alpha_sum"]
    )

    result["probability_reconstruction_error"] = (
        result["probability_positive"]
        - result["probability_positive_reconstructed"]
    )

    # Logit from the Dirichlet parameters.
    result["logit_alpha"] = np.log(
        result["alpha_positive"]
        / result["alpha_negative"]
    )

    # Independent probability-based logit check.
    clipped_probability = result[
        "probability_positive"
    ].clip(EPS, 1.0 - EPS)

    result["logit_probability"] = np.log(
        clipped_probability
        / (1.0 - clipped_probability)
    )

    result["logit_difference"] = (
        result["logit_alpha"]
        - result["logit_probability"]
    )

    # Positive evidence share.
    result["positive_evidence_share"] = (
        result["evidence_positive"]
        / result["total_evidence_reconstructed"].clip(
            lower=EPS
        )
    )

    result["negative_evidence_share"] = (
        result["evidence_negative"]
        / result["total_evidence_reconstructed"].clip(
            lower=EPS
        )
    )

    # Evidence-derived insufficiency.
    result["insufficiency_reconstructed"] = (
        2.0
        / (
            2.0
            + result["total_evidence_reconstructed"]
        )
    )

    # Evidence difference.
    result["evidence_difference"] = (
        result["evidence_positive"]
        - result["evidence_negative"]
    )

    # Evidence ratio, stabilized.
    result["positive_negative_evidence_ratio"] = (
        (result["evidence_positive"] + EPS)
        / (result["evidence_negative"] + EPS)
    )

    # Verify probability and logit identities.
    max_probability_error = float(
        result["probability_reconstruction_error"]
        .abs()
        .max()
    )

    max_logit_error = float(
        result["logit_difference"]
        .abs()
        .max()
    )

    print("\nMathematical integrity checks:")

    print(
        "Maximum alpha/probability reconstruction error:",
        max_probability_error,
    )

    print(
        "Maximum alpha/probability logit difference:",
        max_logit_error,
    )

    if max_probability_error > 1e-5:
        raise RuntimeError(
            "Alpha-derived probabilities do not match OOF "
            "probabilities."
        )

    if max_logit_error > 1e-4:
        raise RuntimeError(
            "Alpha-derived logits do not match probability logits."
        )

    return result

# ============================================================
# 4. OPTIONAL EXISTING UNCERTAINTY FIELDS
# ============================================================

def add_optional_fields(df):

    if "total_evidence" in df.columns:

        df["total_evidence_saved"] = pd.to_numeric(
            df["total_evidence"],
            errors="coerce",
        )

        df["total_evidence_difference"] = (
            df["total_evidence_saved"]
            - df["total_evidence_reconstructed"]
        )

    if "insufficiency" in df.columns:

        df["insufficiency_saved"] = pd.to_numeric(
            df["insufficiency"],
            errors="coerce",
        )

        df["insufficiency_difference"] = (
            df["insufficiency_saved"]
            - df["insufficiency_reconstructed"]
        )

    return df

# ============================================================
# 5. OVERALL CLASS-WISE DIAGNOSIS
# ============================================================

def class_diagnostics(df):

    rows = []

    fields = [
        "probability_positive",
        "logit_alpha",
        "alpha_positive",
        "alpha_negative",
        "evidence_positive",
        "evidence_negative",
        "total_evidence_reconstructed",
        "positive_evidence_share",
        "negative_evidence_share",
        "evidence_difference",
        "positive_negative_evidence_ratio",
        "insufficiency_reconstructed",
    ]

    for label, group in df.groupby("label"):

        for field in fields:

            stats = describe(group[field])

            rows.append({

                "actual_label": int(label),

                "field": field,

                **stats,
            })

    return pd.DataFrame(rows)

# ============================================================
# 6. FOLD-WISE DIAGNOSIS
# ============================================================

def fold_diagnostics(df):

    rows = []

    fields = [
        "probability_positive",
        "logit_alpha",
        "alpha_positive",
        "alpha_negative",
        "evidence_positive",
        "evidence_negative",
        "total_evidence_reconstructed",
        "positive_evidence_share",
        "evidence_difference",
        "insufficiency_reconstructed",
    ]

    for fold, fold_df in df.groupby("fold"):

        y = fold_df["label"].to_numpy(dtype=int)

        p = fold_df[
            "probability_positive"
        ].to_numpy(dtype=float)

        row = {

            "fold": int(fold),

            "patients": int(len(fold_df)),

            "positive_patients": int((y == 1).sum()),

            "negative_patients": int((y == 0).sum()),

            "roc_auc": safe_auc(
                y,
                p,
            ),

            "positive_probability_mean": float(
                fold_df.loc[
                    fold_df["label"] == 1,
                    "probability_positive",
                ].mean()
            ),

            "negative_probability_mean": float(
                fold_df.loc[
                    fold_df["label"] == 0,
                    "probability_positive",
                ].mean()
            ),

            "positive_logit_mean": float(
                fold_df.loc[
                    fold_df["label"] == 1,
                    "logit_alpha",
                ].mean()
            ),

            "negative_logit_mean": float(
                fold_df.loc[
                    fold_df["label"] == 0,
                    "logit_alpha",
                ].mean()
            ),
        }

        for field in fields:

            for label, name in [
                (1, "positive"),
                (0, "negative"),
            ]:

                values = fold_df.loc[
                    fold_df["label"] == label,
                    field,
                ]

                row[
                    f"{field}_{name}_mean"
                ] = float(values.mean())

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 7. EVIDENCE CONTRIBUTION ANALYSIS
# ============================================================

def evidence_contribution_diagnostics(df):

    rows = []

    for fold, group in df.groupby("fold"):

        for label, class_group in group.groupby("label"):

            positive_evidence = (
                class_group["evidence_positive"]
            )

            negative_evidence = (
                class_group["evidence_negative"]
            )

            total_evidence = (
                class_group["total_evidence_reconstructed"]
            )

            positive_share = (
                class_group["positive_evidence_share"]
            )

            rows.append({

                "fold": int(fold),

                "actual_label": int(label),

                "patients": len(class_group),

                "positive_evidence_mean": float(
                    positive_evidence.mean()
                ),

                "negative_evidence_mean": float(
                    negative_evidence.mean()
                ),

                "total_evidence_mean": float(
                    total_evidence.mean()
                ),

                "positive_evidence_share_mean": float(
                    positive_share.mean()
                ),

                "positive_evidence_median": float(
                    positive_evidence.median()
                ),

                "negative_evidence_median": float(
                    negative_evidence.median()
                ),

                "insufficiency_mean": float(
                    class_group[
                        "insufficiency_reconstructed"
                    ].mean()
                ),

                "probability_mean": float(
                    class_group[
                        "probability_positive"
                    ].mean()
                ),

                "logit_mean": float(
                    class_group["logit_alpha"].mean()
                ),
            })

    return pd.DataFrame(rows)

# ============================================================
# 8. WITHIN-FOLD CLASS SEPARATION
# ============================================================

def fold_separation_diagnostics(df):

    rows = []

    fields = [
        "probability_positive",
        "logit_alpha",
        "evidence_positive",
        "evidence_negative",
        "total_evidence_reconstructed",
        "positive_evidence_share",
        "evidence_difference",
    ]

    for fold, group in df.groupby("fold"):

        y = group["label"].to_numpy(dtype=int)

        for field in fields:

            values = group[field].to_numpy(dtype=float)

            auc = safe_auc(
                y,
                values,
            )

            # For negative evidence, a lower value
            # may correspond to a positive prediction.
            inverse_auc = safe_auc(
                y,
                -values,
            )

            positive = group.loc[
                group["label"] == 1,
                field,
            ].to_numpy(dtype=float)

            negative = group.loc[
                group["label"] == 0,
                field,
            ].to_numpy(dtype=float)

            rows.append({

                "fold": int(fold),

                "field": field,

                "auc_original_direction": auc,

                "auc_inverse_direction": inverse_auc,

                "positive_mean": float(
                    np.mean(positive)
                ),

                "negative_mean": float(
                    np.mean(negative)
                ),

                "positive_minus_negative": float(
                    np.mean(positive)
                    - np.mean(negative)
                ),
            })

    return pd.DataFrame(rows)

# ============================================================
# 9. CORRELATION DIAGNOSTICS
# ============================================================

def correlation_diagnostics(df):

    targets = [
        "probability_positive",
        "logit_alpha",
    ]

    predictors = [
        "evidence_positive",
        "evidence_negative",
        "total_evidence_reconstructed",
        "positive_evidence_share",
        "evidence_difference",
        "insufficiency_reconstructed",
    ]

    rows = []

    for target in targets:

        for predictor in predictors:

            rho, pvalue = safe_spearman(
                df[target],
                df[predictor],
            )

            rows.append({

                "target": target,

                "predictor": predictor,

                "spearman_rho": rho,

                "p_value": pvalue,

                "n": len(df),
            })

    return pd.DataFrame(rows)

# ============================================================
# 10. PATIENT-LEVEL CLASSIFICATION AND EVIDENCE FLAGS
# ============================================================

def patient_flags(df):

    result = df.copy()

    result["predicted_label_at_0_5"] = (
        result["probability_positive"] >= 0.5
    ).astype(int)

    result["is_error_at_0_5"] = (
        result["predicted_label_at_0_5"]
        != result["label"]
    ).astype(int)

    result["is_false_negative"] = (
        (result["label"] == 1)
        & (result["predicted_label_at_0_5"] == 0)
    ).astype(int)

    result["is_false_positive"] = (
        (result["label"] == 0)
        & (result["predicted_label_at_0_5"] == 1)
    ).astype(int)

    result["evidence_dominance"] = np.select(
        [
            result["evidence_positive"]
            > result["evidence_negative"],

            result["evidence_negative"]
            > result["evidence_positive"],
        ],
        [
            "positive_evidence_dominant",
            "negative_evidence_dominant",
        ],
        default="equal_evidence",
    )

    return result

# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-B — LOGIT, EVIDENCE AND FOLD DIAGNOSIS")
    print("=" * 88)

    print("Input:", INPUT)
    print("Output:", OUTPUT)

    df = load_data()

    print("\nInput integrity:")
    print("Patients:", len(df))
    print("Positive:", int((df["label"] == 1).sum()))
    print("Negative:", int((df["label"] == 0).sum()))

    print("\nFold counts:")
    print(df.groupby("fold").size().to_string())

    # Reconstruct evidence using class-index alpha values.
    df = reconstruct_evidence(df)

    # Compare against existing saved uncertainty fields.
    df = add_optional_fields(df)

    # Patient-level error flags.
    df = patient_flags(df)

    # --------------------------------------------------------
    # ANALYSES
    # --------------------------------------------------------

    class_df = class_diagnostics(df)

    fold_df = fold_diagnostics(df)

    contribution_df = (
        evidence_contribution_diagnostics(df)
    )

    separation_df = (
        fold_separation_diagnostics(df)
    )

    correlation_df = (
        correlation_diagnostics(df)
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT / "step20k_b_patient_level_evidence.csv",
        index=False,
    )

    class_df.to_csv(
        OUTPUT / "step20k_b_classwise_diagnostics.csv",
        index=False,
    )

    fold_df.to_csv(
        OUTPUT / "step20k_b_fold_diagnostics.csv",
        index=False,
    )

    contribution_df.to_csv(
        OUTPUT / "step20k_b_fold_class_evidence.csv",
        index=False,
    )

    separation_df.to_csv(
        OUTPUT / "step20k_b_fold_separation.csv",
        index=False,
    )

    correlation_df.to_csv(
        OUTPUT / "step20k_b_correlations.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = {

        "step": "20K-B",

        "status": "COMPLETED",

        "patients": len(df),

        "positive_patients": int(
            (df["label"] == 1).sum()
        ),

        "negative_patients": int(
            (df["label"] == 0).sum()
        ),

        "folds": sorted(
            df["fold"].unique().tolist()
        ),

        "evidence_source": (
            "Reconstructed from alpha_positive - 1 "
            "and alpha_negative - 1."
        ),

        "probability_identity_max_error": float(
            df["probability_reconstruction_error"]
            .abs()
            .max()
        ),

        "logit_identity_max_error": float(
            df["logit_difference"]
            .abs()
            .max()
        ),

        "overall_evidence": {

            "positive_class": describe(
                df["evidence_positive"]
            ),

            "negative_class": describe(
                df["evidence_negative"]
            ),

            "total": describe(
                df["total_evidence_reconstructed"]
            ),

            "positive_share": describe(
                df["positive_evidence_share"]
            ),

            "insufficiency": describe(
                df["insufficiency_reconstructed"]
            ),

            "logit": describe(
                df["logit_alpha"]
            ),
        },

        "false_negative_count": int(
            df["is_false_negative"].sum()
        ),

        "false_positive_count": int(
            df["is_false_positive"].sum()
        ),

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "outputs": [
            "step20k_b_patient_level_evidence.csv",
            "step20k_b_classwise_diagnostics.csv",
            "step20k_b_fold_diagnostics.csv",
            "step20k_b_fold_class_evidence.csv",
            "step20k_b_fold_separation.csv",
            "step20k_b_correlations.csv",
        ],
    }

    with (
        OUTPUT / "step20k_b_summary.json"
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
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("CLASS-WISE EVIDENCE DIAGNOSTICS")
    print("=" * 88)

    print(
        class_df.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("FOLD-WISE LOGIT AND PROBABILITY DIAGNOSIS")
    print("=" * 88)

    display_columns = [
        "fold",
        "patients",
        "roc_auc",
        "positive_probability_mean",
        "negative_probability_mean",
        "positive_logit_mean",
        "negative_logit_mean",
        "evidence_positive_positive_mean",
        "evidence_negative_positive_mean",
        "evidence_positive_negative_mean",
        "evidence_negative_negative_mean",
        "total_evidence_reconstructed_positive_mean",
        "total_evidence_reconstructed_negative_mean",
    ]

    print(
        fold_df[
            display_columns
        ].to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("FOLD-WISE CLASS EVIDENCE")
    print("=" * 88)

    print(
        contribution_df.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("FOLD-WISE SEPARATION")
    print("=" * 88)

    print(
        separation_df.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("OVERALL SPEARMAN CORRELATIONS")
    print("=" * 88)

    print(
        correlation_df.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("ERROR COUNTS")
    print("=" * 88)

    print(
        "False negatives:",
        int(df["is_false_negative"].sum()),
    )

    print(
        "False positives:",
        int(df["is_false_positive"].sum()),
    )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP_20K_B_COMPLETED")

if __name__ == "__main__":
    main()