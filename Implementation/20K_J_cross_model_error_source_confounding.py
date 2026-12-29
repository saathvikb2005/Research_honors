from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


# ============================================================
# STEP 20K-J
# CROSS-MODEL ERROR AND SOURCE-CONFOUNDING INVESTIGATION
# READ-ONLY — NO RETRAINING
# ============================================================

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results" / "model_development"

ECD_FILE = (
    BASE
    / "step20h_ecd_mil_v2_retraining"
    / "ecd_mil_v2_oof_predictions.csv"
)

MODEL1_FILE = (
    BASE
    / "step10_oof_audit"
    / "all_122_oof_predictions.csv"
)

MODEL2_FILE = (
    BASE
    / "step19d_model2_training"
    / "all_122_oof_predictions.csv"
)

STEP20K_I_DIR = (
    BASE
    / "step20k_i_evidence_direction_patient_failure"
)

STEP20K_I_COMPARISON = (
    STEP20K_I_DIR
    / "step20k_i_cross_model_patient_comparison.csv"
)

OUTPUT = (
    BASE
    / "step20k_j_cross_model_error_source_confounding"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5
EXPECTED_PATIENTS = 122
EPS = 1e-12


# ============================================================
# 1. HELPERS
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


def validate_probability(series, description):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    if values.isna().any():
        raise RuntimeError(
            f"{description}: missing/non-numeric probabilities."
        )

    if not np.isfinite(values).all():
        raise RuntimeError(
            f"{description}: non-finite probabilities."
        )

    if not values.between(0, 1).all():
        raise RuntimeError(
            f"{description}: probabilities outside [0, 1]."
        )

    return values.astype(float)


def validate_labels(series, description):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    if values.isna().any():
        raise RuntimeError(
            f"{description}: missing/non-numeric labels."
        )

    if not set(values.unique()).issubset({0, 1}):
        raise RuntimeError(
            f"{description}: labels must be binary 0/1."
        )

    return values.astype(int)


def validate_patient_ids(series, description):

    values = (
        series.astype(str)
        .str.strip()
    )

    if values.eq("").any():
        raise RuntimeError(
            f"{description}: empty patient IDs."
        )

    if values.duplicated().any():
        duplicates = values[
            values.duplicated(keep=False)
        ].unique().tolist()

        raise RuntimeError(
            f"{description}: duplicate patient IDs: "
            f"{duplicates[:10]}"
        )

    return values


def normalize_cohort(series):

    values = (
        series.astype(str)
        .str.strip()
        .replace({
            "": "UNKNOWN",
            "nan": "UNKNOWN",
            "None": "UNKNOWN",
            "NaN": "UNKNOWN",
        })
    )

    return values


def save_csv(df, filename):

    path = OUTPUT / filename

    df.to_csv(
        path,
        index=False
    )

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
            "minimum": None,
            "maximum": None,
        }

    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "median": float(values.median()),
        "q25": float(values.quantile(0.25)),
        "q75": float(values.quantile(0.75)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


# ============================================================
# 2. LOAD AND NORMALIZE MODEL PREDICTIONS
# ============================================================

def load_model(
    path,
    model_name,
    probability_aliases
):

    if not path.exists():
        raise FileNotFoundError(path)

    raw = pd.read_csv(path)

    print(
        f"\n[INFO] Loading {model_name}: {path.name}"
    )

    print(
        "[INFO] Available columns:",
        list(raw.columns)
    )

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

    probability_col = find_column(
        raw,
        probability_aliases,
        True,
        "positive-class probability"
    )

    fold_col = find_column(
        raw,
        ["fold", "fold_number"],
        True,
        "fold"
    )

    cohort_col = find_column(
        raw,
        ["cohort", "dataset", "source"]
    )

    df = pd.DataFrame()

    df["patient_id"] = validate_patient_ids(
        raw[patient_col],
        model_name
    )

    df["label"] = validate_labels(
        raw[label_col],
        model_name
    )

    df["probability"] = validate_probability(
        raw[probability_col],
        model_name
    )

    df["fold"] = pd.to_numeric(
        raw[fold_col],
        errors="coerce"
    )

    if df["fold"].isna().any():
        raise RuntimeError(
            f"{model_name}: missing or invalid fold values."
        )

    if not np.allclose(
        df["fold"],
        np.round(df["fold"])
    ):
        raise RuntimeError(
            f"{model_name}: fold values must be integers."
        )

    df["fold"] = df["fold"].astype(int)

    if cohort_col is not None:
        df["cohort"] = normalize_cohort(
            raw[cohort_col]
        )
    else:
        df["cohort"] = "UNKNOWN"

    df["prediction"] = (
        df["probability"] >= THRESHOLD
    ).astype(int)

    df["correct"] = (
        df["prediction"] == df["label"]
    )

    df["error_type"] = np.select(
        [
            (df["label"] == 1)
            & (df["prediction"] == 0),

            (df["label"] == 0)
            & (df["prediction"] == 1),
        ],
        [
            "FALSE_NEGATIVE",
            "FALSE_POSITIVE",
        ],
        default="CORRECT"
    )

    print(
        f"[PASS] {model_name}: {len(df)} records."
    )

    print(
        f"[INFO] Probability column: {probability_col}"
    )

    print(
        f"[INFO] Fold column: {fold_col}"
    )

    print(
        f"[INFO] Cohort column: "
        f"{cohort_col if cohort_col else 'NOT AVAILABLE'}"
    )

    return df


# ============================================================
# 3. LOAD ALL THREE MODELS
# ============================================================

def load_all_models():

    ecd = load_model(
        ECD_FILE,
        "ECD_MIL",
        [
            "probability_positive",
            "positive_probability"
        ]
    )

    model1 = load_model(
        MODEL1_FILE,
        "MODEL1",
        [
            "probability_positive",
            "positive_probability",
            "probability",
            "prob"
        ]
    )

    model2 = load_model(
        MODEL2_FILE,
        "MODEL2",
        [
            "probability_positive",
            "positive_probability",
            "probability",
            "prob"
        ]
    )

    for name, df in [
        ("ECD_MIL", ecd),
        ("MODEL1", model1),
        ("MODEL2", model2),
    ]:

        if len(df) != EXPECTED_PATIENTS:
            raise RuntimeError(
                f"{name}: expected {EXPECTED_PATIENTS} "
                f"records, found {len(df)}."
            )

    print("\n[INFO] Checking common patient IDs...")

    id_sets = [
        set(ecd["patient_id"]),
        set(model1["patient_id"]),
        set(model2["patient_id"]),
    ]

    common_ids = (
        id_sets[0]
        & id_sets[1]
        & id_sets[2]
    )

    if len(common_ids) != EXPECTED_PATIENTS:
        raise RuntimeError(
            "The three models do not have exactly "
            f"{EXPECTED_PATIENTS} common patients. "
            f"Common patients: {len(common_ids)}"
        )

    print(
        f"[PASS] Common patients: {len(common_ids)}"
    )

    return ecd, model1, model2


# ============================================================
# 4. PATIENT-LEVEL CROSS-MODEL COMPARISON
# ============================================================

def build_patient_comparison(
    ecd,
    model1,
    model2
):

    ecd = ecd.rename(
        columns={
            "label": "ecd_label",
            "probability": "ecd_probability",
            "prediction": "ecd_prediction",
            "correct": "ecd_correct",
            "error_type": "ecd_error",
            "fold": "ecd_fold",
            "cohort": "ecd_cohort",
        }
    )

    model1 = model1.rename(
        columns={
            "label": "model1_label",
            "probability": "model1_probability",
            "prediction": "model1_prediction",
            "correct": "model1_correct",
            "error_type": "model1_error",
            "fold": "model1_fold",
            "cohort": "model1_cohort",
        }
    )

    model2 = model2.rename(
        columns={
            "label": "model2_label",
            "probability": "model2_probability",
            "prediction": "model2_prediction",
            "correct": "model2_correct",
            "error_type": "model2_error",
            "fold": "model2_fold",
            "cohort": "model2_cohort",
        }
    )

    merged = ecd.merge(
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

    if len(merged) != EXPECTED_PATIENTS:
        raise RuntimeError(
            "Unexpected merged patient count."
        )

    # --------------------------------------------------------
    # Label integrity.
    # --------------------------------------------------------

    label_match_1 = (
        merged["ecd_label"]
        == merged["model1_label"]
    )

    label_match_2 = (
        merged["ecd_label"]
        == merged["model2_label"]
    )

    if not label_match_1.all():
        raise RuntimeError(
            "ECD-MIL and Model 1 labels do not align."
        )

    if not label_match_2.all():
        raise RuntimeError(
            "ECD-MIL and Model 2 labels do not align."
        )

    merged["label"] = merged["ecd_label"]

    # --------------------------------------------------------
    # Cohort metadata comparison.
    # --------------------------------------------------------

    merged["cohort_metadata_match"] = (
        (merged["ecd_cohort"] == merged["model1_cohort"])
        & (merged["ecd_cohort"] == merged["model2_cohort"])
    )

    merged["cohort"] = merged["ecd_cohort"]

    # --------------------------------------------------------
    # Error-pattern classification.
    # --------------------------------------------------------

    def classify_pattern(row):

        correct = [
            bool(row["ecd_correct"]),
            bool(row["model1_correct"]),
            bool(row["model2_correct"]),
        ]

        if all(correct):
            return "ALL_THREE_CORRECT"

        if not any(correct):
            return "ALL_THREE_WRONG"

        if correct[0] and not correct[1] and not correct[2]:
            return "ECD_ONLY_CORRECT"

        if not correct[0] and correct[1] and correct[2]:
            return "ECD_ONLY_WRONG"

        if correct[0] and correct[1] and not correct[2]:
            return "ECD_MODEL1_CORRECT_MODEL2_WRONG"

        if correct[0] and not correct[1] and correct[2]:
            return "ECD_MODEL2_CORRECT_MODEL1_WRONG"

        if not correct[0] and correct[1] and not correct[2]:
            return "MODEL1_ONLY_CORRECT"

        if not correct[0] and not correct[1] and correct[2]:
            return "MODEL2_ONLY_CORRECT"

        return "UNCLASSIFIED"

    merged["error_pattern"] = merged.apply(
        classify_pattern,
        axis=1
    )

    merged["number_of_correct_models"] = (
        merged[
            [
                "ecd_correct",
                "model1_correct",
                "model2_correct"
            ]
        ]
        .sum(axis=1)
    )

    merged["ecd_vs_model1_probability_difference"] = (
        merged["ecd_probability"]
        - merged["model1_probability"]
    )

    merged["ecd_vs_model2_probability_difference"] = (
        merged["ecd_probability"]
        - merged["model2_probability"]
    )

    merged["model1_vs_model2_probability_difference"] = (
        merged["model1_probability"]
        - merged["model2_probability"]
    )

    return merged


# ============================================================
# 5. ERROR-PATTERN COUNTS
# ============================================================

def error_pattern_analysis(comparison):

    result = (
        comparison
        .groupby(
            [
                "label",
                "cohort",
                "error_pattern"
            ],
            dropna=False
        )
        .agg(
            patients=("patient_id", "count"),
            mean_ecd_probability=(
                "ecd_probability",
                "mean"
            ),
            mean_model1_probability=(
                "model1_probability",
                "mean"
            ),
            mean_model2_probability=(
                "model2_probability",
                "mean"
            )
        )
        .reset_index()
        .sort_values(
            [
                "label",
                "cohort",
                "patients"
            ],
            ascending=[True, True, False]
        )
    )

    return result


# ============================================================
# 6. MODEL PERFORMANCE BY OWN FOLD
# ============================================================

def fold_performance(model, model_name):

    rows = []

    for fold, group in model.groupby("fold"):

        tp = int(
            (
                (group["label"] == 1)
                & (group["prediction"] == 1)
            ).sum()
        )

        fn = int(
            (
                (group["label"] == 1)
                & (group["prediction"] == 0)
            ).sum()
        )

        tn = int(
            (
                (group["label"] == 0)
                & (group["prediction"] == 0)
            ).sum()
        )

        fp = int(
            (
                (group["label"] == 0)
                & (group["prediction"] == 1)
            ).sum()
        )

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else np.nan
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else np.nan
        )

        accuracy = (
            (tp + tn) / len(group)
            if len(group) > 0
            else np.nan
        )

        rows.append({
            "model": model_name,
            "fold": int(fold),
            "records": int(len(group)),
            "positive_records": int(
                (group["label"] == 1).sum()
            ),
            "negative_records": int(
                (group["label"] == 0).sum()
            ),
            "true_positives": tp,
            "false_negatives": fn,
            "true_negatives": tn,
            "false_positives": fp,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "accuracy": accuracy,
            "mean_probability": float(
                group["probability"].mean()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 7. MODEL ERROR SUMMARY BY COHORT
# ============================================================

def cohort_error_analysis(
    ecd,
    model1,
    model2
):

    model_frames = []

    for name, model in [
        ("ECD_MIL", ecd),
        ("MODEL1", model1),
        ("MODEL2", model2),
    ]:

        temp = model.copy()

        temp["model"] = name

        model_frames.append(temp)

    combined = pd.concat(
        model_frames,
        ignore_index=True
    )

    rows = []

    for (model_name, cohort), group in combined.groupby(
        ["model", "cohort"],
        dropna=False
    ):

        positive = group[
            group["label"] == 1
        ]

        negative = group[
            group["label"] == 0
        ]

        tp = int(
            (
                (positive["prediction"] == 1)
            ).sum()
        )

        fn = int(
            (
                (positive["prediction"] == 0)
            ).sum()
        )

        tn = int(
            (
                (negative["prediction"] == 0)
            ).sum()
        )

        fp = int(
            (
                (negative["prediction"] == 1)
            ).sum()
        )

        rows.append({
            "model": model_name,
            "cohort": cohort,
            "records": int(len(group)),
            "unique_patients": int(
                group["patient_id"].nunique()
            ),
            "positive_records": int(len(positive)),
            "negative_records": int(len(negative)),
            "true_positives": tp,
            "false_negatives": fn,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negative_rate": (
                fn / len(positive)
                if len(positive) > 0
                else np.nan
            ),
            "false_positive_rate": (
                fp / len(negative)
                if len(negative) > 0
                else np.nan
            ),
            "mean_positive_probability": (
                float(positive["probability"].mean())
                if len(positive) > 0
                else np.nan
            ),
            "mean_negative_probability": (
                float(negative["probability"].mean())
                if len(negative) > 0
                else np.nan
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 8. PROBABILITY DISTRIBUTION SUMMARY
# ============================================================

def probability_distribution_analysis(comparison):

    rows = []

    probability_fields = {
        "ECD_MIL": "ecd_probability",
        "MODEL1": "model1_probability",
        "MODEL2": "model2_probability",
    }

    for model_name, field in probability_fields.items():

        for (label, cohort), group in comparison.groupby(
            ["label", "cohort"],
            dropna=False
        ):

            stats = describe(group[field])

            rows.append({
                "model": model_name,
                "label": int(label),
                "cohort": cohort,
                **stats
            })

    return pd.DataFrame(rows)


# ============================================================
# 9. PAIRWISE PROBABILITY CORRELATIONS
# ============================================================

def probability_correlations(comparison):

    pairs = [
        (
            "ECD_MIL",
            "MODEL1",
            "ecd_probability",
            "model1_probability"
        ),
        (
            "ECD_MIL",
            "MODEL2",
            "ecd_probability",
            "model2_probability"
        ),
        (
            "MODEL1",
            "MODEL2",
            "model1_probability",
            "model2_probability"
        ),
    ]

    rows = []

    for name_a, name_b, col_a, col_b in pairs:

        valid = comparison[
            [col_a, col_b]
        ].dropna()

        if len(valid) < 3:
            pearson = np.nan
            spearman = np.nan
        else:
            pearson = valid[col_a].corr(
                valid[col_b],
                method="pearson"
            )

            spearman = valid[col_a].corr(
                valid[col_b],
                method="spearman"
            )

        rows.append({
            "model_a": name_a,
            "model_b": name_b,
            "n": int(len(valid)),
            "pearson_correlation": pearson,
            "spearman_correlation": spearman,
        })

    return pd.DataFrame(rows)


# ============================================================
# 10. COHORT-LABEL CONTINGENCY
# ============================================================

def cohort_label_analysis(comparison):

    contingency = pd.crosstab(
        comparison["cohort"],
        comparison["label"],
        margins=False
    ).reset_index()

    # Explicitly assess whether each observed cohort maps
    # to only one label and each label maps to one cohort.
    known = comparison[
        comparison["cohort"] != "UNKNOWN"
    ].copy()

    cohort_label_counts = (
        known.groupby("cohort")["label"]
        .nunique()
    )

    label_cohort_counts = (
        known.groupby("label")["cohort"]
        .nunique()
    )

    cohort_maps_to_single_label = bool(
        len(cohort_label_counts) > 0
        and (cohort_label_counts == 1).all()
    )

    label_maps_to_single_cohort = bool(
        len(label_cohort_counts) > 0
        and (label_cohort_counts == 1).all()
    )

    perfect_source_label_separation = (
        cohort_maps_to_single_label
        and label_maps_to_single_cohort
    )

    diagnostics = {
        "known_cohort_records": int(len(known)),
        "unknown_cohort_records": int(
            (comparison["cohort"] == "UNKNOWN").sum()
        ),
        "observed_cohorts": sorted(
            known["cohort"].unique().tolist()
        ),
        "observed_labels": sorted(
            known["label"].unique().tolist()
        ),
        "each_cohort_maps_to_single_label": (
            cohort_maps_to_single_label
        ),
        "each_label_maps_to_single_cohort": (
            label_maps_to_single_cohort
        ),
        "perfect_source_label_separation": (
            perfect_source_label_separation
        ),
    }

    return contingency, diagnostics


# ============================================================
# 11. VERIFY STEP 20K-I CROSS-MODEL OUTPUT
# ============================================================

def verify_step20k_i(comparison):

    if not STEP20K_I_COMPARISON.exists():
        print(
            "[WARNING] Step 20K-I comparison file not found. "
            "Skipping secondary consistency check."
        )

        return {
            "status": "NOT_AVAILABLE"
        }

    previous = pd.read_csv(
        STEP20K_I_COMPARISON
    )

    required = [
        "patient_id",
        "ecd_mil_probability",
        "model1_probability",
        "model2_probability",
    ]

    missing = [
        col for col in required
        if col not in previous.columns
    ]

    if missing:
        raise RuntimeError(
            "Step 20K-I comparison is missing columns: "
            f"{missing}"
        )

    previous["patient_id"] = (
        previous["patient_id"]
        .astype(str)
        .str.strip()
    )

    current = comparison[
        [
            "patient_id",
            "ecd_probability",
            "model1_probability",
            "model2_probability",
        ]
    ].copy()

    check = current.merge(
        previous[required],
        on="patient_id",
        how="inner",
        validate="one_to_one"
    )

    if len(check) != EXPECTED_PATIENTS:
        raise RuntimeError(
            "Step 20K-I consistency check does not contain "
            "all 122 patients."
        )

    comparisons = [
        (
            "ecd_probability",
            "ecd_mil_probability"
        ),
        (
            "model1_probability_x",
            "model1_probability_y"
        ),
        (
            "model2_probability_x",
            "model2_probability_y"
        ),
    ]

    # Merge suffixes are explicit for the baseline columns.
    # The ECD fields have different names.
    max_differences = {}

    for left, right in comparisons:

        if left not in check.columns or right not in check.columns:
            continue

        difference = np.abs(
            pd.to_numeric(check[left], errors="coerce")
            - pd.to_numeric(check[right], errors="coerce")
        )

        max_differences[left] = float(
            difference.max()
        )

    passed = all(
        value <= 1e-10
        for value in max_differences.values()
    )

    if not passed:
        raise RuntimeError(
            "Current predictions do not match the "
            "completed Step 20K-I comparison."
        )

    print(
        "[PASS] Step 20K-I prediction consistency verified."
    )

    return {
        "status": "PASS",
        "patients_checked": int(len(check)),
        "maximum_absolute_differences": max_differences,
    }


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 88)
    print(
        "STEP 20K-J — CROSS-MODEL ERROR AND "
        "SOURCE-CONFOUNDING INVESTIGATION"
    )
    print("=" * 88)

    print("\n[1/9] Loading three model prediction files...")

    ecd, model1, model2 = load_all_models()

    print("\n[2/9] Building patient-level comparison...")

    comparison = build_patient_comparison(
        ecd,
        model1,
        model2
    )

    print(
        "[PASS] Patient-level comparison:",
        len(comparison)
    )

    print(
        "[INFO] Cohort metadata mismatches:",
        int(
            (~comparison["cohort_metadata_match"]).sum()
        )
    )

    print("\n[3/9] Checking Step 20K-I consistency...")

    consistency = verify_step20k_i(
        comparison
    )

    print("\n[4/9] Computing patient error patterns...")

    patient_columns = [
        "patient_id",
        "label",
        "cohort",
        "ecd_fold",
        "model1_fold",
        "model2_fold",
        "ecd_probability",
        "model1_probability",
        "model2_probability",
        "ecd_prediction",
        "model1_prediction",
        "model2_prediction",
        "ecd_correct",
        "model1_correct",
        "model2_correct",
        "ecd_error",
        "model1_error",
        "model2_error",
        "error_pattern",
        "number_of_correct_models",
        "cohort_metadata_match",
        "ecd_vs_model1_probability_difference",
        "ecd_vs_model2_probability_difference",
        "model1_vs_model2_probability_difference",
    ]

    patient_patterns = comparison[
        patient_columns
    ].copy()

    save_csv(
        patient_patterns,
        "step20k_j_patient_error_patterns.csv"
    )

    pattern_counts = error_pattern_analysis(
        comparison
    )

    save_csv(
        pattern_counts,
        "step20k_j_error_pattern_counts.csv"
    )

    print("\n[5/9] Computing model performance by fold...")

    fold_results = pd.concat(
        [
            fold_performance(ecd, "ECD_MIL"),
            fold_performance(model1, "MODEL1"),
            fold_performance(model2, "MODEL2"),
        ],
        ignore_index=True
    )

    save_csv(
        fold_results,
        "step20k_j_model_performance_by_fold.csv"
    )

    print("\n[6/9] Computing model errors by cohort...")

    cohort_errors = cohort_error_analysis(
        ecd,
        model1,
        model2
    )

    save_csv(
        cohort_errors,
        "step20k_j_model_errors_by_cohort.csv"
    )

    print("\n[7/9] Computing probability distributions...")

    probability_summary = (
        probability_distribution_analysis(
            comparison
        )
    )

    save_csv(
        probability_summary,
        "step20k_j_probability_distribution_summary.csv"
    )

    correlations = probability_correlations(
        comparison
    )

    save_csv(
        correlations,
        "step20k_j_pairwise_probability_correlations.csv"
    )

    print("\n[8/9] Investigating source-label confounding...")

    contingency, confounding = cohort_label_analysis(
        comparison
    )

    save_csv(
        contingency,
        "step20k_j_cohort_label_contingency.csv"
    )

    print(
        "[INFO] Perfect source-label separation:",
        confounding["perfect_source_label_separation"]
    )

    print("\n[9/9] Creating integrity summary...")

    pattern_counts_total = (
        comparison["error_pattern"]
        .value_counts()
        .to_dict()
    )

    summary = {

        "step": "20K-J",
        "status": "COMPLETED",

        "read_only": True,
        "threshold": THRESHOLD,
        "threshold_changed": False,
        "retraining_performed": False,
        "checkpoint_changed": False,
        "architecture_changed": False,

        "expected_patients": EXPECTED_PATIENTS,
        "common_patients": int(len(comparison)),

        "label_alignment": "PASS",

        "cohort_metadata_mismatches": int(
            (~comparison["cohort_metadata_match"]).sum()
        ),

        "error_pattern_counts": {
            str(key): int(value)
            for key, value in pattern_counts_total.items()
        },

        "model_error_counts": {
            "ECD_MIL": int(
                (~comparison["ecd_correct"]).sum()
            ),
            "MODEL1": int(
                (~comparison["model1_correct"]).sum()
            ),
            "MODEL2": int(
                (~comparison["model2_correct"]).sum()
            ),
        },

        "ecd_only_wrong_patients": int(
            (
                comparison["error_pattern"]
                == "ECD_ONLY_WRONG"
            ).sum()
        ),

        "all_three_wrong_patients": int(
            (
                comparison["error_pattern"]
                == "ALL_THREE_WRONG"
            ).sum()
        ),

        "all_three_correct_patients": int(
            (
                comparison["error_pattern"]
                == "ALL_THREE_CORRECT"
            ).sum()
        ),

        "cohort_label_diagnostics": confounding,

        "step20k_i_consistency": consistency,

        "source_label_confounding": (
            confounding[
                "perfect_source_label_separation"
            ]
        ),

        "clinical_claim": False,

        "interpretation_note": (
            "Cross-model differences are descriptive. "
            "Source-label separation limits interpretation "
            "of apparent cohort-wise performance. "
            "No clinical generalization is established."
        ),

        "outputs": [
            "step20k_j_patient_error_patterns.csv",
            "step20k_j_error_pattern_counts.csv",
            "step20k_j_model_performance_by_fold.csv",
            "step20k_j_model_errors_by_cohort.csv",
            "step20k_j_probability_distribution_summary.csv",
            "step20k_j_pairwise_probability_correlations.csv",
            "step20k_j_cohort_label_contingency.csv",
            "step20k_j_summary.json",
        ],
    }

    save_json(
        "step20k_j_summary.json",
        summary
    )

    # --------------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("PATIENT ERROR PATTERN COUNTS")
    print("=" * 88)

    print(
        pattern_counts.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("MODEL PERFORMANCE BY FOLD")
    print("=" * 88)

    print(
        fold_results.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("MODEL ERRORS BY COHORT")
    print("=" * 88)

    print(
        cohort_errors.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("PAIRWISE PROBABILITY CORRELATIONS")
    print("=" * 88)

    print(
        correlations.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("COHORT-LABEL CONTINGENCY")
    print("=" * 88)

    print(
        contingency.to_string(index=False)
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
        "\nSTATUS: STEP 20K-J ANALYSIS COMPLETED"
    )


if __name__ == "__main__":
    main()