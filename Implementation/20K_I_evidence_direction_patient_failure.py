
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


# ============================================================
# STEP 20K-I
# EVIDENCE DIRECTION AND PATIENT FAILURE INVESTIGATION
# READ-ONLY — NO RETRAINING
# ============================================================

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results" / "model_development"

ECD_OOF_FILE = (
    BASE / "step20h_ecd_mil_v2_retraining"
    / "ecd_mil_v2_oof_predictions.csv"
)

VALIDATION_FILE = (
    BASE / "step20j_d_exact_validation_reconstruction"
    / "step20j_d_internal_validation_predictions.csv"
)

EVIDENCE_FILE = (
    BASE / "step20k_g_selected_checkpoint_validation_evidence"
    / "step20k_g_validation_patient_predictions.csv"
)

MODEL1_FILE = (
    BASE / "step10_oof_audit"
    / "all_122_oof_predictions.csv"
)

MODEL2_FILE = (
    BASE / "step19d_model2_training"
    / "all_122_oof_predictions.csv"
)

OUTPUT = (
    BASE / "step20k_i_evidence_direction_patient_failure"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5
EPS = 1e-12

EXPECTED_OOF = 122
EXPECTED_VALIDATION = 75


# ============================================================
# 1. GENERAL HELPERS
# ============================================================

def norm(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower()
    ).strip("_")


def find_column(
    df,
    aliases,
    required=False,
    description="field"
):
    lookup = {
        norm(column): column
        for column in df.columns
    }

    for alias in aliases:
        key = norm(alias)

        if key in lookup:
            return lookup[key]

    if required:
        raise RuntimeError(
            f"Missing {description}.\n"
            f"Expected one of: {aliases}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found:\n{path}"
        )


def describe(series):
    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if len(values) == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
        }

    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "median": float(values.median()),
        "q25": float(values.quantile(0.25)),
        "q75": float(values.quantile(0.75)),
    }


def save_csv(df, filename):
    path = OUTPUT / filename
    df.to_csv(path, index=False)

    print(
        f"[SAVED] {filename} | rows={len(df)}"
    )


def save_json(filename, data):
    path = OUTPUT / filename

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            default=str
        )

    print(f"[SAVED] {filename}")


def add_prediction_metrics(df, dataset_name):
    df = df.copy()

    df["predicted_label"] = (
        df["probability_positive"] >= THRESHOLD
    ).astype(int)

    df["correct"] = (
        df["predicted_label"] == df["label"]
    )

    df["error_type"] = "correct"

    df.loc[
        (df["label"] == 1)
        & (df["predicted_label"] == 0),
        "error_type"
    ] = "false_negative"

    df.loc[
        (df["label"] == 0)
        & (df["predicted_label"] == 1),
        "error_type"
    ] = "false_positive"

    df["model"] = dataset_name

    # Evidence direction.
    df["evidence_difference"] = (
        df["evidence_positive"]
        - df["evidence_negative"]
    )

    denominator = (
        df["evidence_positive"]
        + df["evidence_negative"]
        + EPS
    )

    df["positive_evidence_share_recomputed"] = (
        df["evidence_positive"] / denominator
    )

    df["negative_evidence_share_recomputed"] = (
        df["evidence_negative"] / denominator
    )

    difference = df["evidence_difference"]

    df["evidence_direction"] = np.select(
        [
            difference.isna(),
            difference > EPS,
            difference < -EPS,
        ],
        [
            "unavailable",
            "positive_dominant",
            "negative_dominant",
        ],
        default="balanced"
    )

    return df


# ============================================================
# 2. LOAD ECD PREDICTIONS
# ============================================================

def load_ecd(
    path,
    dataset_name,
    allow_repeated=False
):
    require_file(path)

    raw = pd.read_csv(path)

    patient_col = find_column(
        raw,
        ["patient_id", "case_uid", "patient"],
        True,
        "patient ID"
    )

    label_col = find_column(
        raw,
        ["label", "target", "ground_truth"],
        True,
        "label"
    )

    probability_col = find_column(
        raw,
        [
            "probability_positive",
            "positive_probability"
        ],
        True,
        "positive probability"
    )

    fold_col = find_column(
        raw,
        ["fold", "fold_number"],
        True,
        "fold"
    )

    df = pd.DataFrame({
        "patient_id": (
            raw[patient_col]
            .astype(str)
            .str.strip()
        ),
        "label": pd.to_numeric(
            raw[label_col],
            errors="coerce"
        ),
        "probability_positive": pd.to_numeric(
            raw[probability_col],
            errors="coerce"
        ),
        "fold": pd.to_numeric(
            raw[fold_col],
            errors="coerce"
        ),
    })

    optional_fields = {
        "cohort": [
            "cohort",
            "dataset",
            "source"
        ],
        "evidence_positive": [
            "evidence_positive",
            "positive_evidence"
        ],
        "evidence_negative": [
            "evidence_negative",
            "negative_evidence"
        ],
        "total_evidence": [
            "total_evidence_reconstructed",
            "total_evidence"
        ],
        "positive_evidence_share": [
            "positive_evidence_share"
        ],
        "insufficiency": [
            "insufficiency_reconstructed",
            "insufficiency"
        ],
        "conflict": ["conflict"],
        "raw_jsd": ["raw_jsd"],
        "attention_entropy": ["attention_entropy"],
    }

    for target, aliases in optional_fields.items():
        col = find_column(raw, aliases)

        if col is None:
            if target == "cohort":
                df[target] = "UNKNOWN"
            else:
                df[target] = np.nan
        else:
            df[target] = raw[col].values

    numeric_fields = [
        "label",
        "probability_positive",
        "fold",
        "evidence_positive",
        "evidence_negative",
        "total_evidence",
        "positive_evidence_share",
        "insufficiency",
        "conflict",
        "raw_jsd",
        "attention_entropy",
    ]

    for column in numeric_fields:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if (
        df["patient_id"].isna().any()
        or (df["patient_id"] == "").any()
    ):
        raise RuntimeError(
            f"{dataset_name}: missing patient IDs."
        )

    required_numeric = [
        "label",
        "probability_positive",
        "fold"
    ]

    if df[required_numeric].isna().any().any():
        raise RuntimeError(
            f"{dataset_name}: missing required numeric values."
        )

    if not set(df["label"].unique()).issubset({0, 1}):
        raise RuntimeError(
            f"{dataset_name}: labels must be 0 or 1."
        )

    if not df["probability_positive"].between(0, 1).all():
        raise RuntimeError(
            f"{dataset_name}: invalid probabilities."
        )

    if not np.isfinite(
        df["probability_positive"]
    ).all():
        raise RuntimeError(
            f"{dataset_name}: non-finite probabilities."
        )

    df["label"] = df["label"].astype(int)
    df["fold"] = df["fold"].astype(int)

    if allow_repeated:

        # Repeated patients across different folds are allowed.
        # Repeated patient/fold combinations are not allowed.
        if df.duplicated(
            ["patient_id", "fold"]
        ).any():
            raise RuntimeError(
                f"{dataset_name}: duplicate patient/fold records."
            )

        inconsistent = (
            df.groupby("patient_id")["label"]
            .nunique()
            .gt(1)
        )

        if inconsistent.any():
            raise RuntimeError(
                f"{dataset_name}: inconsistent patient labels."
            )

    else:
        if df["patient_id"].duplicated().any():
            raise RuntimeError(
                f"{dataset_name}: duplicate patient IDs."
            )

    df["cohort"] = (
        df["cohort"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .replace("", "UNKNOWN")
    )

    return add_prediction_metrics(
        df,
        dataset_name
    )


# ============================================================
# 3. LOAD AND ALIGN VALIDATION EVIDENCE
# ============================================================

def load_validation():

    print("[INFO] Loading validation predictions...")

    prediction = load_ecd(
        VALIDATION_FILE,
        "ECD_MIL_INTERNAL_VALIDATION",
        allow_repeated=True
    )

    print("[INFO] Loading reconstructed evidence...")

    require_file(EVIDENCE_FILE)

    raw = pd.read_csv(EVIDENCE_FILE)

    patient_col = find_column(
        raw,
        ["patient_id", "case_uid", "patient"],
        True
    )

    label_col = find_column(
        raw,
        ["label", "target", "ground_truth"],
        True
    )

    fold_col = find_column(
        raw,
        ["fold", "fold_number"],
        True
    )

    probability_col = find_column(
        raw,
        [
            "probability_positive",
            "positive_probability"
        ],
        True
    )

    evidence = pd.DataFrame({
        "patient_id": (
            raw[patient_col]
            .astype(str)
            .str.strip()
        ),
        "label_evidence": pd.to_numeric(
            raw[label_col],
            errors="coerce"
        ),
        "fold": pd.to_numeric(
            raw[fold_col],
            errors="coerce"
        ),
        "probability_positive_evidence": pd.to_numeric(
            raw[probability_col],
            errors="coerce"
        ),
    })

    evidence_fields = {
        "cohort": [
            "cohort",
            "dataset",
            "source"
        ],
        "evidence_positive": [
            "evidence_positive",
            "positive_evidence"
        ],
        "evidence_negative": [
            "evidence_negative",
            "negative_evidence"
        ],
        "total_evidence": [
            "total_evidence_reconstructed",
            "total_evidence"
        ],
        "positive_evidence_share": [
            "positive_evidence_share"
        ],
        "insufficiency": [
            "insufficiency_reconstructed",
            "insufficiency"
        ],
        "conflict": ["conflict"],
        "raw_jsd": ["raw_jsd"],
        "attention_entropy": ["attention_entropy"],
    }

    for target, aliases in evidence_fields.items():

        col = find_column(raw, aliases)

        if col is None:
            if target == "cohort":
                evidence[target] = "UNKNOWN"
            else:
                evidence[target] = np.nan
        else:
            evidence[target] = raw[col].values

    # Validate evidence records.
    if evidence[
        [
            "label_evidence",
            "fold",
            "probability_positive_evidence"
        ]
    ].isna().any().any():
        raise RuntimeError(
            "Evidence file contains missing required values."
        )

    evidence["label_evidence"] = (
        evidence["label_evidence"].astype(int)
    )

    evidence["fold"] = evidence["fold"].astype(int)

    if not set(
        evidence["label_evidence"].unique()
    ).issubset({0, 1}):
        raise RuntimeError(
            "Evidence file contains invalid labels."
        )

    if not evidence[
        "probability_positive_evidence"
    ].between(0, 1).all():
        raise RuntimeError(
            "Evidence file contains invalid probabilities."
        )

    # --------------------------------------------------------
    # CRITICAL FIX:
    # Explicitly rename columns BEFORE merging.
    # No reliance on pandas automatic suffixes.
    # --------------------------------------------------------

    prediction_for_merge = prediction[
        [
            "patient_id",
            "label",
            "fold",
            "probability_positive",
            "cohort"
        ]
    ].copy()

    prediction_for_merge = prediction_for_merge.rename(
        columns={
            "label": "label_prediction",
            "probability_positive": (
                "probability_positive_prediction"
            ),
            "cohort": "cohort_prediction",
        }
    )

    # --------------------------------------------------------
    # Duplicate key checks.
    # --------------------------------------------------------

    key = ["patient_id", "fold"]

    if evidence.duplicated(key).any():
        raise RuntimeError(
            "Duplicate patient/fold records in evidence file."
        )

    if prediction_for_merge.duplicated(key).any():
        raise RuntimeError(
            "Duplicate patient/fold records in prediction file."
        )

    print("[INFO] Merging prediction and evidence records...")

    merged = prediction_for_merge.merge(
        evidence,
        on=key,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    # --------------------------------------------------------
    # Alignment validation.
    # --------------------------------------------------------

    if not (merged["_merge"] == "both").all():

        unmatched = merged.loc[
            merged["_merge"] != "both",
            [
                "patient_id",
                "fold",
                "_merge"
            ]
        ]

        raise RuntimeError(
            "Validation/evidence patient-fold alignment failed:\n"
            + unmatched.to_string(index=False)
        )

    if not np.array_equal(
        merged["label_prediction"].to_numpy(),
        merged["label_evidence"].to_numpy()
    ):
        raise RuntimeError(
            "Validation/evidence label mismatch."
        )

    probability_difference = (
        merged["probability_positive_prediction"]
        - merged["probability_positive_evidence"]
    ).abs()

    max_diff = float(probability_difference.max())

    if not np.isfinite(max_diff) or max_diff > 1e-6:
        raise RuntimeError(
            "Validation probability mismatch: "
            f"{max_diff}"
        )

    # --------------------------------------------------------
    # Construct clean validation dataframe.
    # --------------------------------------------------------

    result = pd.DataFrame({
        "patient_id": merged["patient_id"],
        "label": merged["label_prediction"].astype(int),
        "fold": merged["fold"].astype(int),
        "probability_positive": (
            merged["probability_positive_prediction"]
        ),
        "cohort": merged["cohort"],
        "evidence_positive": pd.to_numeric(
            merged["evidence_positive"],
            errors="coerce"
        ),
        "evidence_negative": pd.to_numeric(
            merged["evidence_negative"],
            errors="coerce"
        ),
        "total_evidence": pd.to_numeric(
            merged["total_evidence"],
            errors="coerce"
        ),
        "positive_evidence_share": pd.to_numeric(
            merged["positive_evidence_share"],
            errors="coerce"
        ),
        "insufficiency": pd.to_numeric(
            merged["insufficiency"],
            errors="coerce"
        ),
        "conflict": pd.to_numeric(
            merged["conflict"],
            errors="coerce"
        ),
        "raw_jsd": pd.to_numeric(
            merged["raw_jsd"],
            errors="coerce"
        ),
        "attention_entropy": pd.to_numeric(
            merged["attention_entropy"],
            errors="coerce"
        ),
    })

    # Prefer evidence-file cohort metadata.
    # Fall back to prediction metadata only if evidence is UNKNOWN.
    result["cohort"] = (
        result["cohort"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .replace("", "UNKNOWN")
    )

    prediction_cohort = (
        merged["cohort_prediction"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .replace("", "UNKNOWN")
    )

    unknown_mask = result["cohort"] == "UNKNOWN"

    result.loc[
        unknown_mask,
        "cohort"
    ] = prediction_cohort.loc[unknown_mask]

    result = add_prediction_metrics(
        result,
        "ECD_MIL_INTERNAL_VALIDATION"
    )

    print("[PASS] Validation/evidence alignment verified.")
    print("[INFO] Maximum probability difference:", max_diff)

    return result, max_diff


# ============================================================
# 4. CLASS-WISE EVIDENCE DISTRIBUTIONS
# ============================================================

def class_evidence_summary(df, dataset_name):

    fields = [
        "probability_positive",
        "evidence_positive",
        "evidence_negative",
        "evidence_difference",
        "positive_evidence_share_recomputed",
        "insufficiency",
        "conflict",
        "raw_jsd",
        "attention_entropy",
        "total_evidence",
    ]

    rows = []

    for label, class_name in [
        (1, "positive"),
        (0, "negative")
    ]:

        class_df = df[df["label"] == label]

        for correct_value, status in [
            (False, "incorrect"),
            (True, "correct")
        ]:

            group = class_df[
                class_df["correct"] == correct_value
            ]

            for field in fields:

                rows.append({
                    "dataset": dataset_name,
                    "actual_class": class_name,
                    "prediction_status": status,
                    "field": field,
                    **describe(group[field])
                })

    return pd.DataFrame(rows)


# ============================================================
# 5. FOLD-WISE EVIDENCE DIRECTION
# ============================================================

def fold_direction_summary(df):

    rows = []

    for fold, group in df.groupby("fold"):

        for label, class_name in [
            (1, "positive"),
            (0, "negative")
        ]:

            subset = group[group["label"] == label]

            if subset.empty:
                continue

            rows.append({
                "fold": int(fold),
                "actual_class": class_name,
                "records": len(subset),
                "unique_patients": (
                    subset["patient_id"].nunique()
                ),
                "false_negatives": int(
                    (
                        subset["error_type"]
                        == "false_negative"
                    ).sum()
                ),
                "false_positives": int(
                    (
                        subset["error_type"]
                        == "false_positive"
                    ).sum()
                ),
                "mean_positive_evidence": (
                    subset["evidence_positive"].mean()
                ),
                "mean_negative_evidence": (
                    subset["evidence_negative"].mean()
                ),
                "mean_evidence_difference": (
                    subset["evidence_difference"].mean()
                ),
                "negative_dominant_count": int(
                    (
                        subset["evidence_direction"]
                        == "negative_dominant"
                    ).sum()
                ),
                "positive_dominant_count": int(
                    (
                        subset["evidence_direction"]
                        == "positive_dominant"
                    ).sum()
                ),
                "unavailable_direction_count": int(
                    (
                        subset["evidence_direction"]
                        == "unavailable"
                    ).sum()
                ),
                "mean_insufficiency": (
                    subset["insufficiency"].mean()
                ),
                "mean_conflict": (
                    subset["conflict"].mean()
                ),
                "mean_probability": (
                    subset["probability_positive"].mean()
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# 6. REPEATED PATIENT INVESTIGATION
# ============================================================

def repeated_patient_analysis(validation):

    rows = []

    for patient_id, group in validation.groupby("patient_id"):

        if len(group) < 2:
            continue

        if group["label"].nunique() != 1:
            raise RuntimeError(
                f"Inconsistent labels for {patient_id}."
            )

        rows.append({
            "patient_id": patient_id,
            "label": int(group["label"].iloc[0]),
            "cohort": group["cohort"].iloc[0],
            "appearances": len(group),
            "folds": ",".join(
                map(
                    str,
                    sorted(
                        group["fold"].astype(int).tolist()
                    )
                )
            ),
            "false_negative_count": int(
                (
                    group["error_type"]
                    == "false_negative"
                ).sum()
            ),
            "false_positive_count": int(
                (
                    group["error_type"]
                    == "false_positive"
                ).sum()
            ),
            "correct_count": int(
                group["correct"].sum()
            ),
            "mean_probability": (
                group["probability_positive"].mean()
            ),
            "probability_std": (
                group["probability_positive"].std(ddof=0)
            ),
            "mean_positive_evidence": (
                group["evidence_positive"].mean()
            ),
            "mean_negative_evidence": (
                group["evidence_negative"].mean()
            ),
            "mean_evidence_difference": (
                group["evidence_difference"].mean()
            ),
            "mean_positive_evidence_share": (
                group[
                    "positive_evidence_share_recomputed"
                ].mean()
            ),
            "mean_insufficiency": (
                group["insufficiency"].mean()
            ),
            "mean_conflict": (
                group["conflict"].mean()
            ),
            "negative_dominant_appearances": int(
                (
                    group["evidence_direction"]
                    == "negative_dominant"
                ).sum()
            ),
        })

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            [
                "false_negative_count",
                "appearances"
            ],
            ascending=False
        )

    return result


# ============================================================
# 7. COHORT-WISE FAILURE ANALYSIS
# ============================================================

def cohort_analysis(df):

    rows = []

    for cohort, group in df.groupby(
        "cohort",
        dropna=False
    ):

        positives = group[group["label"] == 1]
        negatives = group[group["label"] == 0]

        fn = group[
            group["error_type"] == "false_negative"
        ]

        rows.append({
            "cohort": cohort,
            "records": len(group),
            "unique_patients": (
                group["patient_id"].nunique()
            ),
            "positive_records": len(positives),
            "negative_records": len(negatives),
            "false_negatives": len(fn),
            "false_negative_rate": (
                len(fn) / len(positives)
                if len(positives) else np.nan
            ),
            "mean_probability_positive_class": (
                positives["probability_positive"].mean()
            ),
            "mean_positive_evidence_positive_class": (
                positives["evidence_positive"].mean()
            ),
            "mean_negative_evidence_positive_class": (
                positives["evidence_negative"].mean()
            ),
            "mean_evidence_difference_positive_class": (
                positives["evidence_difference"].mean()
            ),
            "mean_insufficiency_positive_class": (
                positives["insufficiency"].mean()
            ),
            "mean_conflict_positive_class": (
                positives["conflict"].mean()
            ),
            "fn_mean_probability": (
                fn["probability_positive"].mean()
            ),
            "fn_mean_positive_evidence": (
                fn["evidence_positive"].mean()
            ),
            "fn_mean_negative_evidence": (
                fn["evidence_negative"].mean()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 8. UNCERTAINTY CORRELATIONS
# ============================================================

def uncertainty_correlations(df, dataset_name):

    predictors = [
        "evidence_positive",
        "evidence_negative",
        "evidence_difference",
        "positive_evidence_share_recomputed",
        "total_evidence",
        "insufficiency",
        "conflict",
        "raw_jsd",
        "attention_entropy",
    ]

    targets = [
        "probability_positive",
        "evidence_difference",
    ]

    rows = []

    for target in targets:

        for predictor in predictors:

            if target == predictor:
                continue

            valid = df[
                [target, predictor]
            ].dropna()

            if len(valid) < 3:
                continue

            if (
                valid[target].nunique() < 2
                or valid[predictor].nunique() < 2
            ):
                rho = np.nan
            else:
                rho = valid[target].corr(
                    valid[predictor],
                    method="spearman"
                )

            rows.append({
                "dataset": dataset_name,
                "target": target,
                "predictor": predictor,
                "spearman_rho": rho,
                "n": len(valid),
            })

    return pd.DataFrame(rows)


# ============================================================
# 9. LOAD BASELINE MODELS
# ============================================================


def load_baseline(path, name):

    require_file(path)

    raw = pd.read_csv(path)

    print(f"\n[INFO] Loading {name}: {path.name}")
    print("[INFO] Available columns:", list(raw.columns))

    patient_col = find_column(
        raw,
        ["patient_id", "case_uid", "patient"],
        True,
        "patient ID"
    )

    label_col = find_column(
        raw,
        ["label", "target", "ground_truth"],
        True,
        "ground-truth label"
    )

    # Model 1 and Model 2 baseline files may use
    # 'probability' instead of 'probability_positive'.
    probability_col = find_column(
        raw,
        [
            "probability_positive",
            "positive_probability",
            "probability",
            "prob"
        ],
        True,
        "positive-class probability"
    )

    df = pd.DataFrame({
        "patient_id": (
            raw[patient_col]
            .astype(str)
            .str.strip()
        ),
        f"{name}_label": pd.to_numeric(
            raw[label_col],
            errors="coerce"
        ),
        f"{name}_probability": pd.to_numeric(
            raw[probability_col],
            errors="coerce"
        ),
    })

    if df["patient_id"].duplicated().any():
        raise RuntimeError(
            f"{name}: duplicate patient IDs."
        )

    if df[
        [
            f"{name}_label",
            f"{name}_probability"
        ]
    ].isna().any().any():
        raise RuntimeError(
            f"{name}: missing labels or probabilities."
        )

    if not set(
        df[f"{name}_label"].unique()
    ).issubset({0, 1}):
        raise RuntimeError(
            f"{name}: labels must be 0 or 1."
        )

    df[f"{name}_label"] = (
        df[f"{name}_label"].astype(int)
    )

    if not df[
        f"{name}_probability"
    ].between(0, 1).all():
        raise RuntimeError(
            f"{name}: probabilities must be between 0 and 1."
        )

    if not np.isfinite(
        df[f"{name}_probability"]
    ).all():
        raise RuntimeError(
            f"{name}: non-finite probabilities."
        )

    print(
        f"[PASS] {name}: {len(df)} records loaded."
    )

    print(
        f"[INFO] Probability column used: {probability_col}"
    )

    return df


# ============================================================
# 10. CROSS-MODEL OOF COMPARISON
# ============================================================

def cross_model_comparison(ecd):

    model1 = load_baseline(
        MODEL1_FILE,
        "model1"
    )

    model2 = load_baseline(
        MODEL2_FILE,
        "model2"
    )

    ecd_subset = ecd[
        [
            "patient_id",
            "label",
            "probability_positive",
            "error_type",
            "evidence_positive",
            "evidence_negative",
            "evidence_difference",
            "insufficiency",
            "conflict",
            "cohort",
        ]
    ].copy()

    ecd_subset = ecd_subset.rename(
        columns={
            "probability_positive": (
                "ecd_mil_probability"
            ),
            "error_type": "ecd_mil_error",
        }
    )

    merged = ecd_subset.merge(
        model1,
        on="patient_id",
        how="inner",
        validate="one_to_one"
    )

    merged = merged.merge(
        model2,
        on="patient_id",
        how="inner",
        validate="one_to_one"
    )

    if merged.empty:
        raise RuntimeError(
            "No common patients across the three models."
        )

    # Verify label alignment.
    labels_ecd = merged["label"].to_numpy()
    labels_model1 = merged["model1_label"].to_numpy()
    labels_model2 = merged["model2_label"].to_numpy()

    if not (
        np.array_equal(labels_ecd, labels_model1)
        and np.array_equal(labels_ecd, labels_model2)
    ):
        raise RuntimeError(
            "Cross-model patient-label alignment failed."
        )

    # Require all ECD OOF patients to be present.
    ecd_ids = set(ecd["patient_id"])
    common_ids = set(merged["patient_id"])

    if common_ids != ecd_ids:
        raise RuntimeError(
            "Not all ECD OOF patients are present in "
            "the Model 1 / Model 2 comparison. "
            f"ECD={len(ecd_ids)}, common={len(common_ids)}."
        )

    merged["model1_prediction"] = (
        merged["model1_probability"] >= THRESHOLD
    ).astype(int)

    merged["model2_prediction"] = (
        merged["model2_probability"] >= THRESHOLD
    ).astype(int)

    merged["ecd_mil_prediction"] = (
        merged["ecd_mil_probability"] >= THRESHOLD
    ).astype(int)

    merged["model1_correct"] = (
        merged["model1_prediction"] == merged["label"]
    )

    merged["model2_correct"] = (
        merged["model2_prediction"] == merged["label"]
    )

    merged["ecd_mil_correct"] = (
        merged["ecd_mil_prediction"] == merged["label"]
    )

    merged["model1_vs_ecd_probability_difference"] = (
        merged["model1_probability"]
        - merged["ecd_mil_probability"]
    )

    merged["model2_vs_ecd_probability_difference"] = (
        merged["model2_probability"]
        - merged["ecd_mil_probability"]
    )

    return merged


# ============================================================
# 11. TRUE POSITIVE VS FALSE NEGATIVE
# ============================================================

def tp_vs_fn_comparison(validation):

    positive_cases = validation[
        validation["label"] == 1
    ]

    tp = positive_cases[
        positive_cases["predicted_label"] == 1
    ]

    fn = positive_cases[
        positive_cases["predicted_label"] == 0
    ]

    fields = [
        "probability_positive",
        "evidence_positive",
        "evidence_negative",
        "evidence_difference",
        "positive_evidence_share_recomputed",
        "total_evidence",
        "insufficiency",
        "conflict",
        "raw_jsd",
        "attention_entropy",
    ]

    rows = []

    for field in fields:

        for group_name, group in [
            ("TRUE_POSITIVE", tp),
            ("FALSE_NEGATIVE", fn),
        ]:

            rows.append({
                "group": group_name,
                "field": field,
                **describe(group[field])
            })

    return pd.DataFrame(rows), tp, fn


# ============================================================
# 12. EVIDENCE DIRECTION COUNTS
# ============================================================

def direction_counts(validation):

    return (
        validation.groupby(
            [
                "label",
                "error_type",
                "evidence_direction"
            ],
            dropna=False
        )
        .size()
        .reset_index(name="count")
    )


# ============================================================
# 13. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-I — EVIDENCE DIRECTION AND PATIENT FAILURE")
    print("=" * 88)

    # --------------------------------------------------------
    # A. ECD OOF
    # --------------------------------------------------------

    print("\n[1/9] Loading ECD OOF predictions...")

    ecd_oof = load_ecd(
        ECD_OOF_FILE,
        "ECD_MIL_OOF"
    )

    if len(ecd_oof) != EXPECTED_OOF:
        raise RuntimeError(
            f"Expected {EXPECTED_OOF} ECD OOF records; "
            f"found {len(ecd_oof)}."
        )

    print("[PASS] ECD OOF records:", len(ecd_oof))
    print(
        "[INFO] Unique OOF patients:",
        ecd_oof["patient_id"].nunique()
    )

    # --------------------------------------------------------
    # B. Validation evidence
    # --------------------------------------------------------

    print(
        "\n[2/9] Loading and validating internal validation evidence..."
    )

    validation, alignment_diff = load_validation()

    if len(validation) != EXPECTED_VALIDATION:
        raise RuntimeError(
            f"Expected {EXPECTED_VALIDATION} validation records; "
            f"found {len(validation)}."
        )

    print("[PASS] Validation records:", len(validation))
    print(
        "[INFO] Unique validation patients:",
        validation["patient_id"].nunique()
    )

    print(
        "[INFO] Maximum probability difference:",
        alignment_diff
    )

    unknown_cohort_count = int(
        (validation["cohort"] == "UNKNOWN").sum()
    )

    print(
        "[INFO] UNKNOWN cohort records:",
        unknown_cohort_count
    )

    # --------------------------------------------------------
    # C. Class-wise evidence distributions
    # --------------------------------------------------------

    print(
        "\n[3/9] Computing class-wise evidence distributions..."
    )

    validation_distribution = class_evidence_summary(
        validation,
        "INTERNAL_VALIDATION"
    )

    oof_distribution = class_evidence_summary(
        ecd_oof,
        "OOF"
    )

    save_csv(
        validation_distribution,
        "step20k_i_validation_evidence_distributions.csv"
    )

    save_csv(
        oof_distribution,
        "step20k_i_oof_evidence_distributions.csv"
    )

    # --------------------------------------------------------
    # D. Fold-wise direction
    # --------------------------------------------------------

    print(
        "\n[4/9] Computing fold-wise evidence direction..."
    )

    fold_results = fold_direction_summary(validation)

    save_csv(
        fold_results,
        "step20k_i_fold_evidence_direction.csv"
    )

    # --------------------------------------------------------
    # E. Repeated patients
    # --------------------------------------------------------

    print(
        "\n[5/9] Investigating repeated patients..."
    )

    repeated = repeated_patient_analysis(validation)

    save_csv(
        repeated,
        "step20k_i_repeated_patient_evidence.csv"
    )

    # --------------------------------------------------------
    # F. Cohort analysis
    # --------------------------------------------------------

    print(
        "\n[6/9] Computing cohort-wise failure analysis..."
    )

    cohort_results = cohort_analysis(validation)

    save_csv(
        cohort_results,
        "step20k_i_cohort_failure_analysis.csv"
    )

    # --------------------------------------------------------
    # G. Uncertainty correlations
    # --------------------------------------------------------

    print(
        "\n[7/9] Computing uncertainty relationships..."
    )

    correlations = pd.concat(
        [
            uncertainty_correlations(
                validation,
                "INTERNAL_VALIDATION"
            ),
            uncertainty_correlations(
                ecd_oof,
                "OOF"
            ),
        ],
        ignore_index=True
    )

    save_csv(
        correlations,
        "step20k_i_uncertainty_correlations.csv"
    )

    # --------------------------------------------------------
    # H. Cross-model comparison
    # --------------------------------------------------------

    print(
        "\n[8/9] Comparing the three models on common OOF patients..."
    )

    cross_model = cross_model_comparison(ecd_oof)

    save_csv(
        cross_model,
        "step20k_i_cross_model_patient_comparison.csv"
    )

    # --------------------------------------------------------
    # I. TP vs FN and direction counts
    # --------------------------------------------------------

    print(
        "\n[9/9] Comparing true positives and false negatives..."
    )

    evidence_comparison, tp, fn = (
        tp_vs_fn_comparison(validation)
    )

    save_csv(
        evidence_comparison,
        "step20k_i_tp_vs_fn_evidence_comparison.csv"
    )

    direction_result = direction_counts(validation)

    save_csv(
        direction_result,
        "step20k_i_evidence_direction_counts.csv"
    )

    # --------------------------------------------------------
    # J. Summary
    # --------------------------------------------------------

    summary = {
        "step": "20K-I",
        "status": "COMPLETED",

        "internal_validation_records": int(
            len(validation)
        ),

        "internal_validation_unique_patients": int(
            validation["patient_id"].nunique()
        ),

        "internal_validation_true_positives": int(
            len(tp)
        ),

        "internal_validation_false_negatives": int(
            len(fn)
        ),

        "internal_validation_false_positives": int(
            (
                validation["error_type"]
                == "false_positive"
            ).sum()
        ),

        "oof_records": int(
            len(ecd_oof)
        ),

        "oof_unique_patients": int(
            ecd_oof["patient_id"].nunique()
        ),

        "oof_false_negatives": int(
            (
                ecd_oof["error_type"]
                == "false_negative"
            ).sum()
        ),

        "validation_probability_alignment": {
            "status": "PASS",
            "maximum_absolute_difference": alignment_diff,
        },

        "validation_unknown_cohort_records": (
            unknown_cohort_count
        ),

        "cross_model_common_patients": int(
            len(cross_model)
        ),

        "repeated_validation_patients": int(
            len(repeated)
        ),

        "threshold": THRESHOLD,
        "threshold_changed": False,
        "retraining_performed": False,
        "checkpoint_changed": False,
        "architecture_changed": False,

        "read_only": True,
        "clinical_claim": False,
        "source_label_confounding": True,

        "cohort_interpretation_note": (
            "UNKNOWN means cohort metadata was unavailable. "
            "No cohort was inferred from patient IDs."
        ),

        "outputs": [
            "step20k_i_validation_evidence_distributions.csv",
            "step20k_i_oof_evidence_distributions.csv",
            "step20k_i_fold_evidence_direction.csv",
            "step20k_i_repeated_patient_evidence.csv",
            "step20k_i_cohort_failure_analysis.csv",
            "step20k_i_uncertainty_correlations.csv",
            "step20k_i_cross_model_patient_comparison.csv",
            "step20k_i_tp_vs_fn_evidence_comparison.csv",
            "step20k_i_evidence_direction_counts.csv",
            "step20k_i_summary.json",
        ],
    }

    save_json(
        "step20k_i_summary.json",
        summary
    )

    # --------------------------------------------------------
    # K. Terminal report
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("STEP 20K-I — RESULTS")
    print("=" * 88)

    print("\nTRUE POSITIVE VS FALSE NEGATIVE")

    print(
        evidence_comparison.to_string(index=False)
    )

    print("\nFOLD-WISE EVIDENCE DIRECTION")

    print(
        fold_results.to_string(index=False)
    )

    print("\nREPEATED PATIENTS")

    if repeated.empty:
        print("No repeated patients found.")
    else:
        print(
            repeated.to_string(index=False)
        )

    print("\nCOHORT ANALYSIS")

    print(
        cohort_results.to_string(index=False)
    )

    print("\nCROSS-MODEL COMPARISON")

    print(
        cross_model[
            [
                "patient_id",
                "label",
                "ecd_mil_probability",
                "model1_probability",
                "model2_probability",
                "ecd_mil_correct",
                "model1_correct",
                "model2_correct",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("INTEGRITY SUMMARY")
    print("=" * 88)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nOutput directory:")
    print(OUTPUT)

    print(
        "\nSTATUS: STEP 20K-I ANALYSIS COMPLETED"
    )


if __name__ == "__main__":
    main()
