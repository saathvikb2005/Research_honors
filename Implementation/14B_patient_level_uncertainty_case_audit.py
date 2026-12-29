
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# STEP 14B: PATIENT-LEVEL UNCERTAINTY CASE AUDIT
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

STEP13_DIR = (
    ROOT / "results" / "model_development"
    / "step13b_msd_external_inference"
)

STEP14A_DIR = (
    ROOT / "results" / "model_development"
    / "step14a_external_uncertainty_analysis"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step14b_patient_uncertainty_case_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_FILE = STEP14A_DIR / "complete_patient_uncertainty_analysis.csv"
FOLD_FILE = STEP13_DIR / "msd_245_fold_model_predictions.csv"

# ============================================================
# 1. LOAD AND VALIDATE
# ============================================================

print("=" * 75)
print("STEP 14B: PATIENT-LEVEL UNCERTAINTY CASE AUDIT")
print("=" * 75)

patients = pd.read_csv(PATIENT_FILE)
folds = pd.read_csv(FOLD_FILE)

assert len(patients) == 49, "Expected 49 patient records."
assert len(folds) == 245, "Expected 245 fold-model records."

assert patients["patient_id"].is_unique
assert folds.groupby("patient_id")["fold"].nunique().eq(5).all()

assert set(patients["patient_id"]) == set(folds["patient_id"])

print(f"\nPatients loaded: {len(patients)}")
print(f"Fold records loaded: {len(folds)}")
print("Data validation: PASS")

# ============================================================
# 2. IDENTIFY DISAGREEMENT CASES
# ============================================================

disagreement = patients[
    patients["fold_positive_predictions"] < 5
].copy()

disagreement = disagreement.sort_values(
    "between_model_variance",
    ascending=False
)

if len(disagreement) != 12:
    raise ValueError(
        f"Expected 12 disagreement cases, found {len(disagreement)}"
    )

disagreement_ids = disagreement["patient_id"].tolist()

# ============================================================
# 3. EXTRACT FOLD-LEVEL PREDICTIONS
# ============================================================

fold_cases = folds[
    folds["patient_id"].isin(disagreement_ids)
].copy()

fold_cases = fold_cases.sort_values(
    ["patient_id", "fold"]
)

fold_cases["probability_difference"] = (
    fold_cases["mc_mean_probability"]
    - fold_cases["deterministic_probability"]
).abs()

fold_cases["prediction_changed_by_mc"] = (
    (fold_cases["deterministic_probability"] >= 0.5)
    !=
    (fold_cases["mc_mean_probability"] >= 0.5)
)

fold_cases.to_csv(
    OUTPUT_DIR / "12_cases_fold_level_predictions.csv",
    index=False
)

# ============================================================
# 4. BUILD PATIENT-LEVEL CASE AUDIT
# ============================================================

case_rows = []

for _, patient in disagreement.iterrows():

    patient_id = patient["patient_id"]

    group = fold_cases[
        fold_cases["patient_id"] == patient_id
    ].sort_values("fold")

    if len(group) != 5:
        raise ValueError(
            f"{patient_id}: expected five fold records."
        )

    probabilities = group[
        "mc_mean_probability"
    ].to_numpy(dtype=float)

    deterministic = group[
        "deterministic_probability"
    ].to_numpy(dtype=float)

    mc_variances = group[
        "mc_variance"
    ].to_numpy(dtype=float)

    case_rows.append({
        "patient_id": patient_id,
        "ensemble_probability": patient["ensemble_probability"],
        "ensemble_prediction": patient["ensemble_prediction"],
        "fold_positive_predictions":
            patient["fold_positive_predictions"],
        "fold_negative_predictions":
            patient["fold_negative_predictions"],

        "fold_probability_min": probabilities.min(),
        "fold_probability_max": probabilities.max(),
        "fold_probability_range":
            probabilities.max() - probabilities.min(),

        "fold_probability_mean": probabilities.mean(),
        "fold_probability_std": probabilities.std(ddof=1),

        "between_model_variance":
            patient["between_model_variance"],

        "within_model_mc_variance":
            patient["within_model_mc_variance"],

        "combined_predictive_variance":
            patient["combined_predictive_variance"],

        "combined_predictive_entropy":
            patient["combined_predictive_entropy"],

        "combined_mutual_information":
            patient["combined_mutual_information"],

        "mean_absolute_deterministic_mc_difference":
            np.mean(np.abs(probabilities - deterministic)),

        "maximum_absolute_deterministic_mc_difference":
            np.max(np.abs(probabilities - deterministic)),

        "folds_with_deterministic_mc_class_change":
            int(group["prediction_changed_by_mc"].sum()),

        "mean_fold_mc_variance": mc_variances.mean(),
        "maximum_fold_mc_variance": mc_variances.max(),

        "fold_1_probability": probabilities[0],
        "fold_2_probability": probabilities[1],
        "fold_3_probability": probabilities[2],
        "fold_4_probability": probabilities[3],
        "fold_5_probability": probabilities[4],
    })

case_audit = pd.DataFrame(case_rows)

case_audit = case_audit.sort_values(
    "between_model_variance",
    ascending=False
)

case_audit.to_csv(
    OUTPUT_DIR / "12_patient_level_case_audit.csv",
    index=False
)

# ============================================================
# 5. IDENTIFY THE FALSE NEGATIVE
# ============================================================

false_negative = patients[
    patients["ensemble_prediction"] == 0
].copy()

false_negative_ids = false_negative["patient_id"].tolist()

# ============================================================
# 6. COMPARE BETWEEN-MODEL AND WITHIN-MODEL UNCERTAINTY
# ============================================================

case_audit["between_to_within_ratio"] = (
    case_audit["between_model_variance"]
    /
    case_audit["within_model_mc_variance"].replace(0, np.nan)
)

case_audit.to_csv(
    OUTPUT_DIR / "12_patient_level_case_audit.csv",
    index=False
)

uncertainty_comparison = case_audit[
    [
        "patient_id",
        "between_model_variance",
        "within_model_mc_variance",
        "between_to_within_ratio",
        "fold_probability_range",
        "fold_probability_std",
        "maximum_fold_mc_variance",
    ]
].copy()

uncertainty_comparison.to_csv(
    OUTPUT_DIR / "between_within_uncertainty_comparison.csv",
    index=False
)

# ============================================================
# 7. IDENTIFY THE MOST VARIABLE FOLD MODEL
# ============================================================

fold_variability = (
    fold_cases.groupby("fold")
    .agg(
        disagreement_cases=("patient_id", "nunique"),
        mean_mc_variance=("mc_variance", "mean"),
        median_mc_variance=("mc_variance", "median"),
        maximum_mc_variance=("mc_variance", "max"),
        mean_probability=("mc_mean_probability", "mean"),
        mean_deterministic_probability=(
            "deterministic_probability", "mean"
        ),
        class_changes=("prediction_changed_by_mc", "sum"),
    )
    .reset_index()
)

fold_variability.to_csv(
    OUTPUT_DIR / "fold_model_variability_summary.csv",
    index=False
)

# ============================================================
# 8. CREATE A COMPLETE FOLD PROBABILITY MATRIX
# ============================================================

probability_matrix = fold_cases.pivot(
    index="patient_id",
    columns="fold",
    values="mc_mean_probability"
)

probability_matrix = probability_matrix.reindex(
    disagreement_ids
)

probability_matrix.columns = [
    f"fold_{int(c)}" for c in probability_matrix.columns
]

probability_matrix.to_csv(
    OUTPUT_DIR / "disagreement_fold_probability_matrix.csv"
)

# ============================================================
# 9. VISUALIZATION: FIVE MODEL PROBABILITIES
# ============================================================

fig, ax = plt.subplots(figsize=(14, 8))

x = np.arange(len(case_audit))

for fold_number in range(1, 6):

    ax.scatter(
        x,
        case_audit[f"fold_{fold_number}_probability"],
        label=f"Fold {fold_number}",
        s=65
    )

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1,
    label="Decision threshold"
)

ax.set_xticks(x)
ax.set_xticklabels(
    case_audit["patient_id"],
    rotation=65,
    ha="right"
)

ax.set_ylabel("MC mean probability")
ax.set_xlabel("Patient")
ax.set_title(
    "Fold-Level Probability Disagreement Across 12 MSD Cases"
)

ax.set_ylim(-0.03, 1.03)
ax.grid(alpha=0.25)
ax.legend(ncol=3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "fold_probability_disagreement.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 10. VISUALIZATION: BETWEEN VS WITHIN MODEL UNCERTAINTY
# ============================================================

fig, ax = plt.subplots(figsize=(10, 7))

ax.scatter(
    case_audit["within_model_mc_variance"],
    case_audit["between_model_variance"],
    s=90
)

for _, row in case_audit.iterrows():

    ax.annotate(
        row["patient_id"],
        (
            row["within_model_mc_variance"],
            row["between_model_variance"]
        ),
        fontsize=8,
        xytext=(4, 4),
        textcoords="offset points"
    )

ax.set_xlabel("Within-model MC variance")
ax.set_ylabel("Between-model variance")
ax.set_title(
    "Between-Model vs Within-Model Uncertainty"
)

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "between_vs_within_uncertainty.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 11. FALSE-NEGATIVE FOLD PROFILE
# ============================================================

fn_fold_profile = folds[
    folds["patient_id"].isin(false_negative_ids)
].copy()

fn_fold_profile.to_csv(
    OUTPUT_DIR / "false_negative_fold_profile.csv",
    index=False
)

# ============================================================
# 12. GENERATE SUMMARY
# ============================================================

summary = {
    "step": "14B",
    "status": "PASS",
    "total_external_patients": int(len(patients)),
    "disagreement_cases": int(len(disagreement)),
    "false_negative_cases": false_negative_ids,
    "most_uncertain_patient": str(
        case_audit.iloc[0]["patient_id"]
    ),
    "most_uncertain_between_model_variance": float(
        case_audit.iloc[0]["between_model_variance"]
    ),
    "most_uncertain_within_model_mc_variance": float(
        case_audit.iloc[0]["within_model_mc_variance"]
    ),
    "mean_between_model_variance_disagreement_cases": float(
        case_audit["between_model_variance"].mean()
    ),
    "mean_within_model_mc_variance_disagreement_cases": float(
        case_audit["within_model_mc_variance"].mean()
    ),
    "fold_model_variability": fold_variability.to_dict(
        orient="records"
    ),
    "limitations": [
        "The analysis is restricted to 12 disagreement cases.",
        "The external cohort contains positive cases only.",
        "Fold models have overlapping training sets.",
        "MC dropout variance is an approximate uncertainty measure.",
        "No image-level causal explanation is established.",
        "No distribution-shift detection claim is established."
    ]
}

with open(
    OUTPUT_DIR / "step14b_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

# ============================================================
# 13. TERMINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("STEP 14B FINAL RESULTS")
print("=" * 75)

print(f"\nDisagreement cases: {len(case_audit)}")
print(f"False-negative cases: {false_negative_ids}")

print("\nPATIENT-LEVEL CASE AUDIT")
print(
    case_audit[
        [
            "patient_id",
            "ensemble_probability",
            "fold_probability_min",
            "fold_probability_max",
            "between_model_variance",
            "within_model_mc_variance",
            "between_to_within_ratio",
        ]
    ].to_string(index=False)
)

print("\nFOLD MODEL VARIABILITY")
print(fold_variability.to_string(index=False))

print("\nOUTPUT FILES")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(" ", file.name)

print("\nSTEP 14B: PASS")
print(f"Output directory: {OUTPUT_DIR}")
