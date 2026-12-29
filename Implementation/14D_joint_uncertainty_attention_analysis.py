
"""
STEP 14D: JOINT UNCERTAINTY-ATTENTION ANALYSIS

Purpose:
1. Integrate MSD external prediction and attention metrics.
2. Analyse associations between predictive uncertainty and attention.
3. Compare false-negative case with remaining patients.
4. Identify high-attention-dispersion/high-predictive-uncertainty cases.
5. Generate CSV reports, plots and a JSON summary.

No model retraining or preprocessing is performed.
Existing results are read-only.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr, mannwhitneyu

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP13B = (
    ROOT / "results" / "model_development"
    / "step13b_msd_external_inference"
)

STEP14B = (
    ROOT / "results" / "model_development"
    / "step14b_patient_uncertainty_case_audit"
)

STEP14C = (
    ROOT / "results" / "model_development"
    / "step14c_attention_distribution_analysis"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step14d_joint_uncertainty_attention_analysis"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


PREDICTION_FILE = (
    STEP13B / "msd_49_patient_ensemble_predictions.csv"
)

UNCERTAINTY_CASE_FILE = (
    STEP14B / "12_patient_level_case_audit.csv"
)

ATTENTION_FILE = (
    STEP14C / "patient_attention_summary.csv"
)

ATTENTION_CASE_FILE = (
    STEP14C / "12_case_attention_analysis.csv"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

FALSE_NEGATIVE_PATIENT = "pancreas_054"

# Exploratory threshold:
# Patients at or above the 75th percentile are considered
# relatively high on the corresponding metric.
HIGH_PERCENTILE = 0.75

CORRELATION_PAIRS = [
    (
        "mean_attention_entropy",
        "combined_predictive_entropy",
        "Attention entropy vs predictive entropy"
    ),
    (
        "mean_cross_fold_jsd",
        "between_model_variance",
        "Attention JSD vs between-model variance"
    ),
    (
        "mean_top5_attention_mass",
        "combined_predictive_variance",
        "Top-5 attention mass vs predictive variance"
    ),
    (
        "mean_attention_entropy",
        "between_model_variance",
        "Attention entropy vs between-model variance"
    ),
    (
        "mean_normalized_attention_entropy",
        "combined_mutual_information",
        "Normalized attention entropy vs mutual information"
    ),
    (
        "mean_cross_fold_jsd",
        "combined_predictive_entropy",
        "Attention JSD vs predictive entropy"
    ),
]


# ============================================================
# 3. UTILITY FUNCTIONS
# ============================================================

def validate_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )


def load_csv(path):
    validate_file(path)
    return pd.read_csv(path)


def validate_columns(df, required, filename):
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"{filename}: Missing required columns: {missing}"
        )


def numeric_columns(df, columns):
    for col in columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )
    return df


def safe_correlation(x, y):
    """
    Pearson and Spearman correlations.
    Returns NaN when insufficient valid observations
    or either variable has zero variance.
    """

    valid = pd.DataFrame({
        "x": x,
        "y": y
    }).replace([np.inf, -np.inf], np.nan).dropna()

    n = len(valid)

    result = {
        "n": n,
        "pearson_r": np.nan,
        "pearson_p": np.nan,
        "spearman_rho": np.nan,
        "spearman_p": np.nan
    }

    if n < 3:
        return result

    if valid["x"].nunique() < 2:
        return result

    if valid["y"].nunique() < 2:
        return result

    pr = pearsonr(valid["x"], valid["y"])
    sr = spearmanr(valid["x"], valid["y"])

    result.update({
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue)
    })

    return result


def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 4. LOAD INPUT FILES
# ============================================================

print("=" * 75)
print("STEP 14D: JOINT UNCERTAINTY-ATTENTION ANALYSIS")
print("=" * 75)

pred = load_csv(PREDICTION_FILE)
attention = load_csv(ATTENTION_FILE)
uncertainty_cases = load_csv(UNCERTAINTY_CASE_FILE)
attention_cases = load_csv(ATTENTION_CASE_FILE)

validate_columns(
    pred,
    [
        "patient_id",
        "ensemble_probability",
        "ensemble_prediction",
        "between_model_variance",
        "within_model_mc_variance",
        "combined_predictive_variance",
        "combined_predictive_entropy",
        "combined_mutual_information"
    ],
    "Prediction file"
)

validate_columns(
    attention,
    [
        "patient_id",
        "mean_attention_entropy",
        "mean_normalized_attention_entropy",
        "mean_effective_attention_slices",
        "mean_top1_attention_mass",
        "mean_top5_attention_mass",
        "mean_cross_fold_jsd",
        "maximum_cross_fold_jsd"
    ],
    "Attention file"
)

validate_columns(
    uncertainty_cases,
    ["patient_id", "between_to_within_ratio"],
    "Uncertainty case file"
)

validate_columns(
    attention_cases,
    ["patient_id", "mean_attention_entropy"],
    "Attention case file"
)

print(f"\nPrediction patients: {len(pred)}")
print(f"Attention patients: {len(attention)}")
print(f"Uncertainty disagreement cases: {len(uncertainty_cases)}")
print(f"Attention disagreement cases: {len(attention_cases)}")


# ============================================================
# 5. CHECK PATIENT ALIGNMENT
# ============================================================

if pred["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in prediction file.")

if attention["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in attention file.")

prediction_ids = set(pred["patient_id"])
attention_ids = set(attention["patient_id"])

if prediction_ids != attention_ids:
    raise ValueError(
        "Patient IDs do not match between prediction and attention files."
    )

print("\nPatient alignment: PASS")

merged = pd.merge(
    pred,
    attention,
    on="patient_id",
    how="inner",
    validate="one_to_one",
    suffixes=("_prediction", "_attention")
)

if len(merged) != 49:
    raise ValueError(
        f"Expected 49 merged patients, obtained {len(merged)}"
    )


# ============================================================
# 6. NUMERIC VALIDATION
# ============================================================

analysis_columns = [
    "ensemble_probability",
    "between_model_variance",
    "within_model_mc_variance",
    "combined_predictive_variance",
    "combined_predictive_entropy",
    "combined_mutual_information",
    "mean_attention_entropy",
    "mean_normalized_attention_entropy",
    "mean_effective_attention_slices",
    "mean_top1_attention_mass",
    "mean_top5_attention_mass",
    "mean_cross_fold_jsd",
    "maximum_cross_fold_jsd"
]

merged = numeric_columns(merged, analysis_columns)

if merged[analysis_columns].isna().any().any():
    missing_counts = merged[analysis_columns].isna().sum()
    raise ValueError(
        "Missing numeric values detected:\n"
        + missing_counts[missing_counts > 0].to_string()
    )

if not np.isfinite(
    merged[analysis_columns].to_numpy(dtype=float)
).all():
    raise ValueError("Non-finite values found in analysis metrics.")

merged = merged.sort_values("patient_id").reset_index(drop=True)


# ============================================================
# 7. SAVE INTEGRATED PATIENT TABLE
# ============================================================

merged_file = OUTPUT / "integrated_49_patient_analysis.csv"

merged.to_csv(merged_file, index=False)

print("\nIntegrated dataset created.")
print(f"Patients: {len(merged)}")


# ============================================================
# 8. CORRELATION ANALYSIS
# ============================================================

correlation_rows = []

for x_col, y_col, description in CORRELATION_PAIRS:

    result = safe_correlation(
        merged[x_col],
        merged[y_col]
    )

    correlation_rows.append({
        "analysis": description,
        "x_variable": x_col,
        "y_variable": y_col,
        **result
    })

    print(f"\n{description}")
    print(f"  Pearson r: {result['pearson_r']:.5f}")
    print(f"  Spearman rho: {result['spearman_rho']:.5f}")
    print(f"  Valid patients: {result['n']}")


correlations = pd.DataFrame(correlation_rows)

correlation_file = OUTPUT / "joint_correlation_analysis.csv"

correlations.to_csv(correlation_file, index=False)


# ============================================================
# 9. CORRELATION SCATTER PLOTS
# ============================================================

plot_definitions = [
    (
        "mean_attention_entropy",
        "combined_predictive_entropy",
        "Attention entropy",
        "Predictive entropy",
        "attention_entropy_vs_predictive_entropy.png"
    ),
    (
        "mean_cross_fold_jsd",
        "between_model_variance",
        "Cross-fold attention JSD",
        "Between-model variance",
        "attention_jsd_vs_between_model_variance.png"
    ),
    (
        "mean_top5_attention_mass",
        "combined_predictive_variance",
        "Top-5 attention mass",
        "Combined predictive variance",
        "top5_attention_mass_vs_predictive_variance.png"
    ),
    (
        "mean_attention_entropy",
        "between_model_variance",
        "Attention entropy",
        "Between-model variance",
        "attention_entropy_vs_between_model_variance.png"
    ),
    (
        "mean_normalized_attention_entropy",
        "combined_mutual_information",
        "Normalized attention entropy",
        "Predictive mutual information",
        "normalized_attention_entropy_vs_mutual_information.png"
    ),
    (
        "mean_cross_fold_jsd",
        "combined_predictive_entropy",
        "Cross-fold attention JSD",
        "Predictive entropy",
        "attention_jsd_vs_predictive_entropy.png"
    )
]

for x_col, y_col, x_label, y_label, filename in plot_definitions:

    plt.figure(figsize=(8, 6))

    plt.scatter(
        merged[x_col],
        merged[y_col],
        alpha=0.75
    )

    fn = merged[
        merged["patient_id"] == FALSE_NEGATIVE_PATIENT
    ]

    if len(fn) == 1:
        plt.scatter(
            fn[x_col].iloc[0],
            fn[y_col].iloc[0],
            marker="X",
            s=140,
            label="False-negative case"
        )

        plt.legend()

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(f"{x_label} vs {y_label}")
    plt.grid(alpha=0.25)

    save_plot(OUTPUT / filename)


# ============================================================
# 10. HIGH-HIGH UNCERTAINTY AND ATTENTION ANALYSIS
# ============================================================

attention_threshold = merged[
    "mean_attention_entropy"
].quantile(HIGH_PERCENTILE)

uncertainty_threshold = merged[
    "combined_predictive_entropy"
].quantile(HIGH_PERCENTILE)

merged["high_attention_dispersion"] = (
    merged["mean_attention_entropy"] >= attention_threshold
)

merged["high_predictive_uncertainty"] = (
    merged["combined_predictive_entropy"] >= uncertainty_threshold
)

merged["high_high_flag"] = (
    merged["high_attention_dispersion"]
    & merged["high_predictive_uncertainty"]
)

high_high = merged[
    merged["high_high_flag"]
].copy()

high_high = high_high.sort_values(
    "combined_predictive_entropy",
    ascending=False
)

high_high_file = OUTPUT / "high_attention_high_uncertainty_cases.csv"

high_high.to_csv(high_high_file, index=False)

print("\nHIGH-HIGH ANALYSIS")
print(f"Attention entropy threshold: {attention_threshold:.6f}")
print(f"Predictive entropy threshold: {uncertainty_threshold:.6f}")
print(f"High-high patients: {len(high_high)}")

if len(high_high) > 0:
    print(
        high_high[
            [
                "patient_id",
                "mean_attention_entropy",
                "combined_predictive_entropy",
                "mean_cross_fold_jsd",
                "between_model_variance"
            ]
        ].to_string(index=False)
    )


# ============================================================
# 11. DISAGREEMENT CASE INTEGRATION
# ============================================================

case_merged = pd.merge(
    uncertainty_cases,
    attention_cases,
    on="patient_id",
    how="inner",
    suffixes=("_uncertainty", "_attention"),
    validate="one_to_one"
)

if len(case_merged) != 12:
    raise ValueError(
        f"Expected 12 matched disagreement cases, got {len(case_merged)}"
    )

case_merged_file = OUTPUT / "integrated_12_disagreement_cases.csv"

case_merged.to_csv(case_merged_file, index=False)

print("\nDisagreement cases integrated: 12")


# ============================================================
# 12. FALSE-NEGATIVE CASE COMPARISON
# ============================================================

false_negative = merged[
    merged["patient_id"] == FALSE_NEGATIVE_PATIENT
].copy()

if len(false_negative) != 1:
    raise ValueError(
        f"Expected one false-negative patient: {FALSE_NEGATIVE_PATIENT}"
    )

remaining = merged[
    merged["patient_id"] != FALSE_NEGATIVE_PATIENT
].copy()

comparison_metrics = [
    "mean_attention_entropy",
    "mean_normalized_attention_entropy",
    "mean_effective_attention_slices",
    "mean_top5_attention_mass",
    "mean_cross_fold_jsd",
    "between_model_variance",
    "within_model_mc_variance",
    "combined_predictive_variance",
    "combined_predictive_entropy",
    "combined_mutual_information"
]

comparison_rows = []

for metric in comparison_metrics:

    fn_value = float(false_negative[metric].iloc[0])

    remaining_values = remaining[metric].dropna()

    comparison_rows.append({
        "metric": metric,
        "false_negative_value": fn_value,
        "remaining_mean": float(remaining_values.mean()),
        "remaining_median": float(remaining_values.median()),
        "remaining_std": float(remaining_values.std()),
        "difference_from_remaining_mean": (
            fn_value - float(remaining_values.mean())
        )
    })

comparison = pd.DataFrame(comparison_rows)

comparison_file = OUTPUT / "false_negative_vs_remaining_patients.csv"

comparison.to_csv(comparison_file, index=False)


# ============================================================
# 13. EXPLORATORY GROUP COMPARISON
# ============================================================

# Compare the 12 disagreement cases with the other 37 patients.
# Mann-Whitney U is descriptive/exploratory here.

disagreement_ids = set(uncertainty_cases["patient_id"])

merged["disagreement_case"] = merged["patient_id"].isin(
    disagreement_ids
)

group_rows = []

for metric in comparison_metrics:

    group_a = merged.loc[
        merged["disagreement_case"], metric
    ].dropna()

    group_b = merged.loc[
        ~merged["disagreement_case"], metric
    ].dropna()

    p_value = np.nan

    if len(group_a) >= 2 and len(group_b) >= 2:
        test = mannwhitneyu(
            group_a,
            group_b,
            alternative="two-sided"
        )
        p_value = float(test.pvalue)

    group_rows.append({
        "metric": metric,
        "disagreement_n": len(group_a),
        "other_n": len(group_b),
        "disagreement_mean": float(group_a.mean()),
        "other_mean": float(group_b.mean()),
        "disagreement_median": float(group_a.median()),
        "other_median": float(group_b.median()),
        "mann_whitney_p": p_value
    })

group_comparison = pd.DataFrame(group_rows)

group_file = OUTPUT / "disagreement_vs_other_patients.csv"

group_comparison.to_csv(group_file, index=False)


# ============================================================
# 14. FALSE-NEGATIVE POSITION IN DISTRIBUTIONS
# ============================================================

fn_percentile_rows = []

for metric in comparison_metrics:

    values = merged[metric].to_numpy(dtype=float)
    fn_value = float(false_negative[metric].iloc[0])

    percentile = (
        np.sum(values <= fn_value) / len(values)
    ) * 100.0

    fn_percentile_rows.append({
        "metric": metric,
        "false_negative_value": fn_value,
        "cohort_percentile": percentile
    })

fn_percentiles = pd.DataFrame(fn_percentile_rows)

fn_percentiles.to_csv(
    OUTPUT / "false_negative_cohort_percentiles.csv",
    index=False
)


# ============================================================
# 15. SUMMARY PLOT: ATTENTION VS UNCERTAINTY
# ============================================================

plt.figure(figsize=(9, 7))

normal = merged[
    merged["patient_id"] != FALSE_NEGATIVE_PATIENT
]

plt.scatter(
    normal["mean_attention_entropy"],
    normal["combined_predictive_entropy"],
    alpha=0.65,
    label="Other patients"
)

plt.scatter(
    false_negative["mean_attention_entropy"],
    false_negative["combined_predictive_entropy"],
    marker="X",
    s=180,
    label="False-negative: pancreas_054"
)

plt.axvline(
    attention_threshold,
    linestyle="--",
    alpha=0.7,
    label="75th percentile attention entropy"
)

plt.axhline(
    uncertainty_threshold,
    linestyle=":",
    alpha=0.7,
    label="75th percentile predictive entropy"
)

plt.xlabel("Mean attention entropy")
plt.ylabel("Combined predictive entropy")
plt.title("Joint Attention Dispersion and Predictive Uncertainty")
plt.legend()
plt.grid(alpha=0.25)

save_plot(
    OUTPUT / "joint_attention_uncertainty_quadrant.png"
)


# ============================================================
# 16. SUMMARY JSON
# ============================================================

fn_record = false_negative.iloc[0]

summary = {
    "step": "14D",
    "analysis": "Joint uncertainty-attention analysis",
    "status": "PASS",
    "patients": int(len(merged)),
    "disagreement_cases": int(len(case_merged)),
    "false_negative_patient": FALSE_NEGATIVE_PATIENT,

    "high_high_definition": {
        "attention_metric": "mean_attention_entropy",
        "uncertainty_metric": "combined_predictive_entropy",
        "percentile_threshold": HIGH_PERCENTILE,
        "attention_threshold": float(attention_threshold),
        "predictive_uncertainty_threshold": float(
            uncertainty_threshold
        ),
        "high_high_patient_count": int(len(high_high)),
        "high_high_patient_ids": high_high[
            "patient_id"
        ].tolist()
    },

    "false_negative_metrics": {
        metric: float(fn_record[metric])
        for metric in comparison_metrics
    },

    "correlation_results": correlations.replace(
        {np.nan: None}
    ).to_dict(orient="records"),

    "scientific_limitations": [
        "Correlations are exploratory associations, not causal relationships.",
        "The external MSD cohort contains positive cases only.",
        "The five fold models have overlapping training sets and are correlated.",
        "Attention weights are not causal explanations or tumour localization.",
        "Attention entropy is not predictive confidence.",
        "The false-negative comparison is based on one patient.",
        "High-high thresholds are empirical cohort-relative thresholds.",
        "Current primary cohort has complete source-label confounding."
    ]
}

summary_file = OUTPUT / "step14d_summary.json"

with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(
        summary,
        f,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 17. FINAL VALIDATION
# ============================================================

expected_files = [
    merged_file,
    correlation_file,
    high_high_file,
    case_merged_file,
    comparison_file,
    group_file,
    summary_file,
    OUTPUT / "joint_attention_uncertainty_quadrant.png"
]

missing_outputs = [
    str(path)
    for path in expected_files
    if not path.exists()
]

if missing_outputs:
    raise RuntimeError(
        "Output validation failed:\n"
        + "\n".join(missing_outputs)
    )

print("\n" + "=" * 75)
print("STEP 14D FINAL SUMMARY")
print("=" * 75)

print(f"Patients analysed: {len(merged)}")
print(f"Disagreement cases: {len(case_merged)}")
print(f"False-negative case: {FALSE_NEGATIVE_PATIENT}")
print(f"High-high cases: {len(high_high)}")

print("\nCORRELATION SUMMARY")

print(
    correlations[
        [
            "analysis",
            "pearson_r",
            "spearman_rho",
            "spearman_p"
        ]
    ].to_string(index=False)
)

print("\nFALSE-NEGATIVE COMPARISON")

print(
    comparison[
        [
            "metric",
            "false_negative_value",
            "remaining_mean"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("STEP 14D: PASS")
print("=" * 75)

print(f"Output directory: {OUTPUT}")
print("All required output files validated.")

