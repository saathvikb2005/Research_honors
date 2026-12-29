
"""
STEP 14E: STATISTICAL ROBUSTNESS AND SENSITIVITY ANALYSIS

Analyses:
1. Benjamini-Hochberg correction for six Spearman tests.
2. Correlation sensitivity after excluding pancreas_054.
3. Leave-one-patient-out influence analysis.
4. Bootstrap 95% confidence intervals for Spearman correlations.
5. Exploratory robustness classification.

Inputs are read-only.
No model retraining or preprocessing.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "results" / "model_development"
    / "step14d_joint_uncertainty_attention_analysis"
    / "integrated_49_patient_analysis.csv"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step14e_statistical_robustness_analysis"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FALSE_NEGATIVE_PATIENT = "pancreas_054"

BOOTSTRAP_ITERATIONS = 5000
RANDOM_SEED = 42
FDR_ALPHA = 0.05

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
# 2. UTILITY FUNCTIONS
# ============================================================

def validate_file(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )


def safe_spearman(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan, np.nan

    if np.unique(x).size < 2:
        return np.nan, np.nan

    if np.unique(y).size < 2:
        return np.nan, np.nan

    result = spearmanr(x, y)

    return float(result.statistic), float(result.pvalue)


def safe_pearson(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan, np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan

    result = pearsonr(x, y)

    return float(result.statistic), float(result.pvalue)


def benjamini_hochberg(p_values):

    """
    Benjamini-Hochberg false discovery rate correction.

    Returns adjusted p-values in original order.
    """

    p = np.asarray(p_values, dtype=float)

    adjusted = np.full(len(p), np.nan)

    valid_indices = np.where(np.isfinite(p))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p[valid_indices]

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    m = len(sorted_p)

    ranked_adjusted = (
        sorted_p * m / np.arange(1, m + 1)
    )

    ranked_adjusted = np.minimum.accumulate(
        ranked_adjusted[::-1]
    )[::-1]

    ranked_adjusted = np.clip(
        ranked_adjusted, 0, 1
    )

    restored = np.empty(m)

    restored[order] = ranked_adjusted

    adjusted[valid_indices] = restored

    return adjusted


def bootstrap_spearman(
    x,
    y,
    iterations,
    rng
):

    """
    Patient-level paired bootstrap.

    Samples patient rows with replacement.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    n = len(x)

    estimates = []

    for _ in range(iterations):

        indices = rng.integers(
            0, n, size=n
        )

        xb = x[indices]
        yb = y[indices]

        rho, _ = safe_spearman(xb, yb)

        if np.isfinite(rho):
            estimates.append(rho)

    estimates = np.asarray(estimates)

    if len(estimates) == 0:
        return {
            "bootstrap_valid": 0,
            "bootstrap_mean": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan
        }

    return {
        "bootstrap_valid": int(len(estimates)),
        "bootstrap_mean": float(np.mean(estimates)),
        "ci_lower": float(
            np.percentile(estimates, 2.5)
        ),
        "ci_upper": float(
            np.percentile(estimates, 97.5)
        )
    }


def classify_strength(rho):

    if not np.isfinite(rho):
        return "NOT_ESTIMABLE"

    magnitude = abs(rho)

    if magnitude < 0.20:
        return "VERY_WEAK"

    if magnitude < 0.40:
        return "WEAK"

    if magnitude < 0.60:
        return "MODERATE"

    if magnitude < 0.80:
        return "STRONG"

    return "VERY_STRONG"


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 75)
print("STEP 14E: STATISTICAL ROBUSTNESS ANALYSIS")
print("=" * 75)

validate_file(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "patient_id",
    "mean_attention_entropy",
    "mean_normalized_attention_entropy",
    "mean_top5_attention_mass",
    "mean_cross_fold_jsd",
    "between_model_variance",
    "combined_predictive_variance",
    "combined_predictive_entropy",
    "combined_mutual_information"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

if df["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs found.")

numeric_columns = required_columns[1:]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

if df[numeric_columns].isna().any().any():
    raise ValueError(
        "Missing numeric values in required analysis columns."
    )

if not np.isfinite(
    df[numeric_columns].to_numpy(dtype=float)
).all():
    raise ValueError("Non-finite numeric values detected.")

if len(df) != 49:
    raise ValueError(
        f"Expected 49 patients, found {len(df)}"
    )

if FALSE_NEGATIVE_PATIENT not in set(df["patient_id"]):
    raise ValueError(
        "False-negative patient not found."
    )

print(f"\nPatients loaded: {len(df)}")
print("Input validation: PASS")


# ============================================================
# 4. FULL COHORT CORRELATIONS
# ============================================================

full_rows = []

for x_col, y_col, description in CORRELATION_PAIRS:

    rho, p_value = safe_spearman(
        df[x_col],
        df[y_col]
    )

    pearson_r, pearson_p = safe_pearson(
        df[x_col],
        df[y_col]
    )

    full_rows.append({
        "analysis": description,
        "x_variable": x_col,
        "y_variable": y_col,
        "n": len(df),
        "spearman_rho": rho,
        "spearman_p": p_value,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p
    })


full_results = pd.DataFrame(full_rows)

full_results["spearman_q_bh"] = (
    benjamini_hochberg(
        full_results["spearman_p"].to_numpy()
    )
)

full_results["significant_after_bh"] = (
    full_results["spearman_q_bh"] < FDR_ALPHA
)

full_results["strength"] = (
    full_results["spearman_rho"].apply(
        classify_strength
    )
)

full_file = OUTPUT / "full_cohort_correlations_bh.csv"

full_results.to_csv(
    full_file,
    index=False
)


# ============================================================
# 5. FALSE-NEGATIVE EXCLUSION ANALYSIS
# ============================================================

reduced = df[
    df["patient_id"] != FALSE_NEGATIVE_PATIENT
].copy()

if len(reduced) != 48:
    raise ValueError(
        "Expected 48 patients after false-negative exclusion."
    )

reduced_rows = []

for x_col, y_col, description in CORRELATION_PAIRS:

    rho, p_value = safe_spearman(
        reduced[x_col],
        reduced[y_col]
    )

    full_rho = full_results.loc[
        full_results["analysis"] == description,
        "spearman_rho"
    ].iloc[0]

    reduced_rows.append({
        "analysis": description,
        "n": len(reduced),
        "full_cohort_rho": full_rho,
        "excluding_false_negative_rho": rho,
        "change_in_rho": rho - full_rho,
        "excluding_false_negative_p": p_value,
        "direction_preserved": (
            np.sign(rho) == np.sign(full_rho)
        )
    })


reduced_results = pd.DataFrame(reduced_rows)

reduced_results.to_csv(
    OUTPUT / "false_negative_exclusion_sensitivity.csv",
    index=False
)


# ============================================================
# 6. LEAVE-ONE-PATIENT-OUT ANALYSIS
# ============================================================

loo_rows = []

for x_col, y_col, description in CORRELATION_PAIRS:

    for patient_id in df["patient_id"]:

        subset = df[
            df["patient_id"] != patient_id
        ]

        rho, _ = safe_spearman(
            subset[x_col],
            subset[y_col]
        )

        full_rho = full_results.loc[
            full_results["analysis"] == description,
            "spearman_rho"
        ].iloc[0]

        loo_rows.append({
            "analysis": description,
            "excluded_patient": patient_id,
            "full_cohort_rho": full_rho,
            "leave_one_out_rho": rho,
            "absolute_rho_change": abs(
                rho - full_rho
            ),
            "direction_preserved": (
                np.sign(rho) == np.sign(full_rho)
            )
        })


loo = pd.DataFrame(loo_rows)

loo.to_csv(
    OUTPUT / "leave_one_patient_out_correlations.csv",
    index=False
)


influence_rows = []

for description in full_results["analysis"]:

    subset = loo[
        loo["analysis"] == description
    ]

    full_rho = full_results.loc[
        full_results["analysis"] == description,
        "spearman_rho"
    ].iloc[0]

    largest = subset.loc[
        subset["absolute_rho_change"].idxmax()
    ]

    influence_rows.append({
        "analysis": description,
        "full_cohort_rho": full_rho,
        "minimum_leave_one_out_rho": subset[
            "leave_one_out_rho"
        ].min(),
        "maximum_leave_one_out_rho": subset[
            "leave_one_out_rho"
        ].max(),
        "maximum_absolute_rho_change": largest[
            "absolute_rho_change"
        ],
        "most_influential_patient": largest[
            "excluded_patient"
        ],
        "all_directions_preserved": bool(
            subset["direction_preserved"].all()
        )
    })


influence_summary = pd.DataFrame(influence_rows)

influence_summary.to_csv(
    OUTPUT / "leave_one_out_influence_summary.csv",
    index=False
)


# ============================================================
# 7. BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

print("\nStarting bootstrap analysis...")
print(f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}")

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_rows = []

for index, (x_col, y_col, description) in enumerate(
    CORRELATION_PAIRS,
    start=1
):

    print(
        f"Bootstrap {index}/{len(CORRELATION_PAIRS)}: "
        f"{description}"
    )

    full_bootstrap = bootstrap_spearman(
        df[x_col],
        df[y_col],
        BOOTSTRAP_ITERATIONS,
        rng
    )

    reduced_bootstrap = bootstrap_spearman(
        reduced[x_col],
        reduced[y_col],
        BOOTSTRAP_ITERATIONS,
        rng
    )

    bootstrap_rows.append({
        "analysis": description,
        "full_n": len(df),
        "full_cohort_rho": full_results.loc[
            full_results["analysis"] == description,
            "spearman_rho"
        ].iloc[0],
        "full_bootstrap_mean": full_bootstrap[
            "bootstrap_mean"
        ],
        "full_ci_lower": full_bootstrap[
            "ci_lower"
        ],
        "full_ci_upper": full_bootstrap[
            "ci_upper"
        ],
        "full_bootstrap_valid": full_bootstrap[
            "bootstrap_valid"
        ],
        "reduced_n": len(reduced),
        "reduced_cohort_rho": reduced_results.loc[
            reduced_results["analysis"] == description,
            "excluding_false_negative_rho"
        ].iloc[0],
        "reduced_bootstrap_mean": reduced_bootstrap[
            "bootstrap_mean"
        ],
        "reduced_ci_lower": reduced_bootstrap[
            "ci_lower"
        ],
        "reduced_ci_upper": reduced_bootstrap[
            "ci_upper"
        ],
        "reduced_bootstrap_valid": reduced_bootstrap[
            "bootstrap_valid"
        ]
    })


bootstrap_results = pd.DataFrame(bootstrap_rows)

bootstrap_results.to_csv(
    OUTPUT / "bootstrap_spearman_confidence_intervals.csv",
    index=False
)


# ============================================================
# 8. ROBUSTNESS CLASSIFICATION
# ============================================================

robustness_rows = []

for _, row in full_results.iterrows():

    description = row["analysis"]

    reduced_row = reduced_results[
        reduced_results["analysis"] == description
    ].iloc[0]

    influence_row = influence_summary[
        influence_summary["analysis"] == description
    ].iloc[0]

    bootstrap_row = bootstrap_results[
        bootstrap_results["analysis"] == description
    ].iloc[0]

    full_significant = bool(
        row["significant_after_bh"]
    )

    direction_preserved = bool(
        reduced_row["direction_preserved"]
    )

    loo_direction_preserved = bool(
        influence_row["all_directions_preserved"]
    )

    full_ci_excludes_zero = bool(
        bootstrap_row["full_ci_lower"] > 0
        or bootstrap_row["full_ci_upper"] < 0
    )

    reduced_ci_excludes_zero = bool(
        bootstrap_row["reduced_ci_lower"] > 0
        or bootstrap_row["reduced_ci_upper"] < 0
    )

    robustness_rows.append({
        "analysis": description,
        "full_bh_significant": full_significant,
        "direction_preserved_without_fn": direction_preserved,
        "direction_preserved_all_loo": loo_direction_preserved,
        "full_bootstrap_ci_excludes_zero": (
            full_ci_excludes_zero
        ),
        "reduced_bootstrap_ci_excludes_zero": (
            reduced_ci_excludes_zero
        ),
        "maximum_loo_rho_change": influence_row[
            "maximum_absolute_rho_change"
        ],
        "robustness_indicators_met": sum([
            full_significant,
            direction_preserved,
            loo_direction_preserved,
            full_ci_excludes_zero,
            reduced_ci_excludes_zero
        ])
    })


robustness = pd.DataFrame(robustness_rows)

robustness.to_csv(
    OUTPUT / "robustness_classification.csv",
    index=False
)


# ============================================================
# 9. BOOTSTRAP CONFIDENCE INTERVAL PLOT
# ============================================================

plot_df = bootstrap_results.copy()

positions = np.arange(len(plot_df))

lower_error = (
    plot_df["full_cohort_rho"]
    - plot_df["full_ci_lower"]
).to_numpy()

upper_error = (
    plot_df["full_ci_upper"]
    - plot_df["full_cohort_rho"]
).to_numpy()

plt.figure(figsize=(10, 7))

plt.errorbar(
    plot_df["full_cohort_rho"],
    positions,
    xerr=np.vstack([
        lower_error,
        upper_error
    ]),
    fmt="o",
    capsize=4
)

plt.axvline(
    0,
    linestyle="--",
    alpha=0.7
)

plt.yticks(
    positions,
    plot_df["analysis"]
)

plt.xlabel("Spearman correlation (rho)")
plt.title(
    "Bootstrap 95% Confidence Intervals "
    "for Attention–Uncertainty Correlations"
)

plt.grid(axis="x", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT / "bootstrap_correlation_confidence_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 10. LEAVE-ONE-OUT INFLUENCE PLOT
# ============================================================

plot_influence = influence_summary.copy()

plt.figure(figsize=(10, 6))

plt.barh(
    plot_influence["analysis"],
    plot_influence["maximum_absolute_rho_change"]
)

plt.xlabel("Maximum absolute change in Spearman rho")
plt.title(
    "Leave-One-Patient-Out Correlation Sensitivity"
)

plt.grid(axis="x", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT / "leave_one_out_influence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 11. SUMMARY JSON
# ============================================================

summary = {
    "step": "14E",
    "analysis": "Statistical robustness and sensitivity analysis",
    "status": "PASS",
    "patients": int(len(df)),
    "patients_after_false_negative_exclusion": int(
        len(reduced)
    ),
    "false_negative_patient_excluded": (
        FALSE_NEGATIVE_PATIENT
    ),
    "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
    "random_seed": RANDOM_SEED,
    "fdr_method": "Benjamini-Hochberg",
    "fdr_alpha": FDR_ALPHA,
    "correlation_tests": int(len(full_results)),
    "bh_significant_count": int(
        full_results["significant_after_bh"].sum()
    ),
    "results": full_results.replace(
        {np.nan: None}
    ).to_dict(orient="records"),
    "false_negative_exclusion": (
        reduced_results.replace(
            {np.nan: None}
        ).to_dict(orient="records")
    ),
    "influence_summary": (
        influence_summary.replace(
            {np.nan: None}
        ).to_dict(orient="records")
    ),
    "bootstrap": (
        bootstrap_results.replace(
            {np.nan: None}
        ).to_dict(orient="records")
    ),
    "robustness": (
        robustness.replace(
            {np.nan: None}
        ).to_dict(orient="records")
    ),
    "scientific_limitations": [
        "The MSD external cohort contains 49 positive cases only.",
        "The five fold models have overlapping training sets.",
        "Bootstrap intervals assume patient-level resampling is appropriate.",
        "The false-negative exclusion analysis removes only one patient.",
        "Leave-one-out stability does not establish external reproducibility.",
        "Benjamini-Hochberg correction addresses the six specified tests only.",
        "Correlations are exploratory associations, not causal relationships.",
        "The primary cohort has complete source-label confounding.",
        "No clinical or domain-shift detection claim is established."
    ]
}

summary_file = OUTPUT / "step14e_summary.json"

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 12. OUTPUT VALIDATION
# ============================================================

expected_files = [
    "full_cohort_correlations_bh.csv",
    "false_negative_exclusion_sensitivity.csv",
    "leave_one_patient_out_correlations.csv",
    "leave_one_out_influence_summary.csv",
    "bootstrap_spearman_confidence_intervals.csv",
    "robustness_classification.csv",
    "bootstrap_correlation_confidence_intervals.png",
    "leave_one_out_influence.png",
    "step14e_summary.json"
]

missing_outputs = [
    filename
    for filename in expected_files
    if not (OUTPUT / filename).exists()
]

if missing_outputs:

    raise RuntimeError(
        "Missing output files:\n"
        + "\n".join(missing_outputs)
    )


# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("STEP 14E FINAL SUMMARY")
print("=" * 75)

print(f"Patients: {len(df)}")

print(
    f"Patients after excluding false negative: {len(reduced)}"
)

print("\nBENJAMINI-HOCHBERG CORRECTION")

print(
    full_results[
        [
            "analysis",
            "spearman_rho",
            "spearman_p",
            "spearman_q_bh",
            "significant_after_bh"
        ]
    ].to_string(index=False)
)

print("\nFALSE-NEGATIVE EXCLUSION")

print(
    reduced_results[
        [
            "analysis",
            "full_cohort_rho",
            "excluding_false_negative_rho",
            "direction_preserved"
        ]
    ].to_string(index=False)
)

print("\nLEAVE-ONE-OUT INFLUENCE")

print(
    influence_summary[
        [
            "analysis",
            "maximum_absolute_rho_change",
            "most_influential_patient",
            "all_directions_preserved"
        ]
    ].to_string(index=False)
)

print("\nBOOTSTRAP CONFIDENCE INTERVALS")

print(
    bootstrap_results[
        [
            "analysis",
            "full_cohort_rho",
            "full_ci_lower",
            "full_ci_upper",
            "reduced_ci_lower",
            "reduced_ci_upper"
        ]
    ].to_string(index=False)
)

print("\nROBUSTNESS INDICATORS")

print(
    robustness[
        [
            "analysis",
            "robustness_indicators_met",
            "full_bh_significant",
            "direction_preserved_without_fn",
            "direction_preserved_all_loo"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("STEP 14E: PASS")
print("=" * 75)

print(f"Output directory: {OUTPUT}")
print("All required output files validated.")
