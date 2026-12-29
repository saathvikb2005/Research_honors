
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# STEP 14A: EXTERNAL COHORT UNCERTAINTY ANALYSIS
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step13b_msd_external_inference"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step14a_external_uncertainty_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_FILE = INPUT_DIR / "msd_49_patient_ensemble_predictions.csv"
FOLD_FILE = INPUT_DIR / "msd_245_fold_model_predictions.csv"
SUMMARY_FILE = INPUT_DIR / "msd_external_uncertainty_summary.csv"
SENSITIVITY_FILE = INPUT_DIR / "msd_fold_wise_sensitivity.csv"

UNCERTAINTY_COLUMNS = [
    "between_model_variance",
    "within_model_mc_variance",
    "combined_predictive_variance",
    "combined_predictive_std",
    "combined_predictive_entropy",
    "combined_expected_entropy",
    "combined_mutual_information",
]

# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 75)
print("STEP 14A: EXTERNAL COHORT UNCERTAINTY ANALYSIS")
print("=" * 75)

required_files = [
    PATIENT_FILE,
    FOLD_FILE,
    SUMMARY_FILE,
    SENSITIVITY_FILE,
]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(f"Missing required file: {file}")

patients = pd.read_csv(PATIENT_FILE)
folds = pd.read_csv(FOLD_FILE)
source_summary = pd.read_csv(SUMMARY_FILE)
fold_sensitivity = pd.read_csv(SENSITIVITY_FILE)

print(f"\nPatient records: {len(patients)}")
print(f"Fold-model records: {len(folds)}")

# ============================================================
# 2. DATA VALIDATION
# ============================================================

required_patient_columns = [
    "patient_id",
    "label",
    "ensemble_probability",
    "ensemble_prediction",
    "fold_positive_predictions",
    "fold_negative_predictions",
] + UNCERTAINTY_COLUMNS

missing = [
    c for c in required_patient_columns
    if c not in patients.columns
]

if missing:
    raise ValueError(f"Missing patient columns: {missing}")

if len(patients) != 49:
    raise ValueError(f"Expected 49 patients, found {len(patients)}")

if len(folds) != 245:
    raise ValueError(f"Expected 245 fold predictions, found {len(folds)}")

if patients["patient_id"].nunique() != 49:
    raise ValueError("Duplicate patient IDs detected.")

if folds["patient_id"].nunique() != 49:
    raise ValueError("Fold file does not contain 49 unique patients.")

if not (patients["label"] == 1).all():
    raise ValueError("Expected positive-only MSD cohort.")

if not folds.groupby("patient_id")["fold"].nunique().eq(5).all():
    raise ValueError("Every patient must have predictions from five folds.")

if not np.isfinite(
    patients["ensemble_probability"].to_numpy(dtype=float)
).all():
    raise ValueError("Non-finite ensemble probabilities detected.")

if not patients["ensemble_probability"].between(0, 1).all():
    raise ValueError("Probabilities outside [0,1].")

if not (
    patients["fold_positive_predictions"]
    + patients["fold_negative_predictions"]
).eq(5).all():
    raise ValueError("Fold agreement counts do not sum to five.")

# Verify ensemble probability against fold MC means.
fold_means = (
    folds.pivot(
        index="patient_id",
        columns="fold",
        values="mc_mean_probability"
    )
)

if fold_means.shape != (49, 5):
    raise ValueError("Unexpected fold probability matrix shape.")

calculated_ensemble = fold_means.mean(axis=1)

comparison = patients.set_index("patient_id")[
    "ensemble_probability"
].sort_index()

calculated_ensemble = calculated_ensemble.sort_index()

max_ensemble_difference = float(
    np.max(np.abs(
        comparison.to_numpy()
        - calculated_ensemble.to_numpy()
    ))
)

if max_ensemble_difference > 1e-5:
    raise ValueError(
        "Ensemble probabilities do not match fold-level predictions."
    )

print("\nDATA VALIDATION: PASS")
print(f"Unique patients: {patients['patient_id'].nunique()}")
print(f"Fold records: {len(folds)}")
print(f"Maximum ensemble probability difference: "
      f"{max_ensemble_difference:.10f}")

# ============================================================
# 3. BASIC PATIENT-LEVEL ANALYSIS
# ============================================================

patients["false_negative"] = (
    patients["ensemble_prediction"] == 0
).astype(int)

patients["fold_disagreement_count"] = np.minimum(
    patients["fold_positive_predictions"],
    patients["fold_negative_predictions"]
)

patients["probability_distance_from_0_5"] = np.abs(
    patients["ensemble_probability"] - 0.5
)

patients["ensemble_confidence"] = np.maximum(
    patients["ensemble_probability"],
    1 - patients["ensemble_probability"]
)

false_negatives = patients[
    patients["false_negative"] == 1
].copy()

disagreement_cases = patients[
    patients["fold_positive_predictions"] < 5
].copy()

print("\nPATIENT-LEVEL RESULTS")
print("-" * 75)
print(f"Total positive cases: {len(patients)}")
print(f"Positive predictions: {(patients['ensemble_prediction'] == 1).sum()}")
print(f"Negative predictions: {len(false_negatives)}")
print(f"Cases with unanimous model agreement: "
      f"{(patients['fold_positive_predictions'] == 5).sum()}")
print(f"Cases with model disagreement: {len(disagreement_cases)}")

# ============================================================
# 4. FALSE-NEGATIVE INVESTIGATION
# ============================================================

fn_columns = [
    "patient_id",
    "ensemble_probability",
    "fold_positive_predictions",
    "fold_negative_predictions",
] + UNCERTAINTY_COLUMNS

false_negative_report = false_negatives[fn_columns].copy()

false_negative_report.to_csv(
    OUTPUT_DIR / "false_negative_case_analysis.csv",
    index=False
)

print("\nFALSE-NEGATIVE CASE")
if len(false_negatives):
    print(
        false_negative_report.to_string(index=False)
    )
else:
    print("No false-negative cases.")

# ============================================================
# 5. MODEL DISAGREEMENT ANALYSIS
# ============================================================

disagreement_columns = [
    "patient_id",
    "ensemble_probability",
    "fold_positive_predictions",
    "fold_negative_predictions",
    "between_model_variance",
    "within_model_mc_variance",
    "combined_predictive_variance",
    "combined_predictive_entropy",
    "combined_mutual_information",
]

disagreement_report = disagreement_cases[
    disagreement_columns
].sort_values(
    "between_model_variance",
    ascending=False
)

disagreement_report.to_csv(
    OUTPUT_DIR / "model_disagreement_cases.csv",
    index=False
)

print("\nMODEL DISAGREEMENT CASES")
print(disagreement_report.to_string(index=False))

# ============================================================
# 6. UNCERTAINTY RANKING
# ============================================================

ranking_rows = []

for column in UNCERTAINTY_COLUMNS:
    ordered = patients.sort_values(
        column,
        ascending=False
    ).reset_index(drop=True)

    for rank, row in enumerate(
        ordered.itertuples(index=False),
        start=1
    ):
        ranking_rows.append({
            "uncertainty_measure": column,
            "rank": rank,
            "patient_id": row.patient_id,
            "uncertainty_value": getattr(row, column),
            "false_negative": row.false_negative,
            "ensemble_probability": row.ensemble_probability,
            "fold_positive_predictions": row.fold_positive_predictions,
        })

ranking_df = pd.DataFrame(ranking_rows)

ranking_df.to_csv(
    OUTPUT_DIR / "patient_uncertainty_rankings.csv",
    index=False
)

# ============================================================
# 7. CORRELATION ANALYSIS
# ============================================================

correlation_rows = []

for column in UNCERTAINTY_COLUMNS:
    rho, p_value = spearmanr(
        patients[column],
        patients["ensemble_probability"]
    )

    correlation_rows.append({
        "uncertainty_measure": column,
        "spearman_rho_with_probability": float(rho),
        "p_value": float(p_value),
    })

correlations = pd.DataFrame(correlation_rows)

correlations.to_csv(
    OUTPUT_DIR / "uncertainty_probability_correlations.csv",
    index=False
)

print("\nUNCERTAINTY VS ENSEMBLE PROBABILITY")
print(correlations.to_string(index=False))

# ============================================================
# 8. SELECTIVE PREDICTION ANALYSIS
# ============================================================

# All 49 cases are positive.
# Retaining a case means the model does not abstain.
# Risk = false-negative fraction among retained cases.
#
# This is positive-case selective risk only.
# It is NOT overall diagnostic risk.

coverage_targets = [
    1.00,
    0.95,
    0.90,
    0.80,
    0.70,
    0.60,
    0.50,
    0.40,
    0.30,
]

selective_rows = []

for uncertainty in UNCERTAINTY_COLUMNS:

    ordered = patients.sort_values(
        uncertainty,
        ascending=True
    ).reset_index(drop=True)

    for target_coverage in coverage_targets:

        retained_count = max(
            1,
            int(np.ceil(target_coverage * len(ordered)))
        )

        retained = ordered.iloc[:retained_count]

        actual_coverage = retained_count / len(ordered)

        false_negatives_retained = int(
            retained["false_negative"].sum()
        )

        selective_risk = (
            false_negatives_retained / retained_count
        )

        selective_sensitivity = 1 - selective_risk

        selective_rows.append({
            "uncertainty_measure": uncertainty,
            "target_coverage": target_coverage,
            "actual_coverage": actual_coverage,
            "retained_patients": retained_count,
            "abstained_patients": len(ordered) - retained_count,
            "false_negatives_retained": false_negatives_retained,
            "positive_case_selective_risk": selective_risk,
            "positive_case_sensitivity": selective_sensitivity,
        })

selective_df = pd.DataFrame(selective_rows)

selective_df.to_csv(
    OUTPUT_DIR / "selective_prediction_analysis.csv",
    index=False
)

print("\nSELECTIVE PREDICTION RESULTS")
print(selective_df.to_string(index=False))

# ============================================================
# 9. UNCERTAINTY DISTRIBUTION SUMMARY
# ============================================================

distribution_rows = []

for column in UNCERTAINTY_COLUMNS:

    values = patients[column].astype(float)

    distribution_rows.append({
        "measure": column,
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "minimum": values.min(),
        "maximum": values.max(),
        "q75": values.quantile(0.75),
        "q90": values.quantile(0.90),
        "q95": values.quantile(0.95),
    })

distribution_df = pd.DataFrame(distribution_rows)

distribution_df.to_csv(
    OUTPUT_DIR / "uncertainty_distribution_summary.csv",
    index=False
)

# ============================================================
# 10. PLOT: ENSEMBLE PROBABILITY VS UNCERTAINTY
# ============================================================

plot_columns = [
    "between_model_variance",
    "within_model_mc_variance",
    "combined_predictive_variance",
    "combined_predictive_entropy",
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

for ax, column in zip(axes.flat, plot_columns):

    ax.scatter(
        patients["ensemble_probability"],
        patients[column],
        alpha=0.75
    )

    if len(false_negatives):
        ax.scatter(
            false_negatives["ensemble_probability"],
            false_negatives[column],
            marker="x",
            s=100,
            label="False negative"
        )
        ax.legend()

    ax.set_xlabel("Ensemble probability")
    ax.set_ylabel(column.replace("_", " ").title())
    ax.set_title(column.replace("_", " ").title())
    ax.grid(alpha=0.25)

fig.suptitle(
    "MSD External Cohort: Probability and Uncertainty",
    fontsize=14
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "probability_vs_uncertainty.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 11. PLOT: SELECTIVE RISK-COVERAGE CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(10, 7))

for uncertainty in UNCERTAINTY_COLUMNS:

    subset = selective_df[
        selective_df["uncertainty_measure"] == uncertainty
    ].sort_values("actual_coverage")

    ax.plot(
        subset["actual_coverage"] * 100,
        subset["positive_case_selective_risk"] * 100,
        marker="o",
        label=uncertainty.replace("_", " ")
    )

ax.set_xlabel("Retained positive-case coverage (%)")
ax.set_ylabel("False-negative risk among retained cases (%)")
ax.set_title(
    "Selective Risk-Coverage Analysis: MSD Positive-Only Cohort"
)

ax.grid(alpha=0.3)
ax.legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "selective_risk_coverage.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 12. PLOT: UNCERTAINTY DISTRIBUTIONS
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8)
)

for ax, column in zip(axes.flat, plot_columns):

    ax.hist(
        patients[column],
        bins=15,
        edgecolor="black"
    )

    ax.set_title(column.replace("_", " ").title())
    ax.set_xlabel("Uncertainty")
    ax.set_ylabel("Number of patients")
    ax.grid(alpha=0.2)

fig.suptitle(
    "Uncertainty Distribution Across 49 MSD Cases",
    fontsize=14
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "uncertainty_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 13. EXPORT COMPLETE PATIENT-LEVEL ANALYSIS
# ============================================================

patient_export = patients.copy()

patient_export.to_csv(
    OUTPUT_DIR / "complete_patient_uncertainty_analysis.csv",
    index=False
)

# ============================================================
# 14. SUMMARY JSON
# ============================================================

summary = {
    "step": "14A",
    "status": "PASS",
    "cohort": "MSD positive-only external cohort",
    "total_patients": int(len(patients)),
    "positive_cases": int((patients["label"] == 1).sum()),
    "ensemble_positive_predictions": int(
        (patients["ensemble_prediction"] == 1).sum()
    ),
    "ensemble_false_negatives": int(
        patients["false_negative"].sum()
    ),
    "ensemble_sensitivity": float(
        (patients["ensemble_prediction"] == 1).mean()
    ),
    "unanimous_positive_model_agreement": int(
        (patients["fold_positive_predictions"] == 5).sum()
    ),
    "model_disagreement_cases": int(len(disagreement_cases)),
    "mean_ensemble_probability": float(
        patients["ensemble_probability"].mean()
    ),
    "median_ensemble_probability": float(
        patients["ensemble_probability"].median()
    ),
    "maximum_ensemble_reconstruction_difference":
        max_ensemble_difference,
    "uncertainty_columns": UNCERTAINTY_COLUMNS,
    "methodological_limitations": [
        "Positive-only cohort; specificity and ROC-AUC cannot be estimated.",
        "Selective risk is false-negative risk among retained positive cases.",
        "MSD class 2 represents cancer/mass and is not necessarily pathology-confirmed PDAC.",
        "Five fold models have overlapping training sets and are correlated.",
        "Uncertainty analysis does not establish distribution-shift detection.",
        "No clinical calibration claim is made."
    ]
}

with open(
    OUTPUT_DIR / "step14a_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

# ============================================================
# 15. FINAL REPORT
# ============================================================

report_lines = [
    "STEP 14A: EXTERNAL UNCERTAINTY ANALYSIS",
    "=" * 65,
    "",
    f"Patients: {len(patients)}",
    f"Positive predictions: {(patients['ensemble_prediction'] == 1).sum()}",
    f"False negatives: {len(false_negatives)}",
    f"Unanimous agreement: "
    f"{(patients['fold_positive_predictions'] == 5).sum()}",
    f"Model disagreement: {len(disagreement_cases)}",
    "",
    "FALSE-NEGATIVE CASES",
    "-" * 65,
]

if len(false_negatives):
    for _, row in false_negatives.iterrows():
        report_lines.append(
            f"{row['patient_id']} | "
            f"Probability={row['ensemble_probability']:.6f} | "
            f"Between-model variance={row['between_model_variance']:.6f} | "
            f"Combined entropy={row['combined_predictive_entropy']:.6f}"
        )
else:
    report_lines.append("None")

report_lines.extend([
    "",
    "INTERPRETATION LIMITATIONS",
    "-" * 65,
    "This is a positive-only external cohort.",
    "Selective risk measures false-negative risk among retained cases.",
    "No external specificity or ROC-AUC is estimated.",
    "The results do not establish PDAC-specific diagnostic validity.",
    "The source-label confounding in the primary cohort remains unresolved.",
    "",
    "STEP 14A: PASS"
])

with open(
    OUTPUT_DIR / "step14a_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(report_lines))

print("\n" + "=" * 75)
print("STEP 14A FINAL SUMMARY")
print("=" * 75)

print(f"Patients analysed: {len(patients)}")
print(f"False negatives: {len(false_negatives)}")
print(f"Model disagreement cases: {len(disagreement_cases)}")
print(
    "Unanimous agreement:",
    (patients["fold_positive_predictions"] == 5).sum()
)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(f"  {file.name}")

print("\nSTEP 14A: PASS")
print(f"Output directory: {OUTPUT_DIR}")