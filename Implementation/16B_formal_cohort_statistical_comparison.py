from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import kruskal, mannwhitneyu


# ============================================================
# STEP 16B: FORMAL COHORT STATISTICAL COMPARISON
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT
    / "results"
    / "cohort_phase"
    / "script44"
    / "image_properties_case_report.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "cohort_phase"
    / "step16b_formal_statistical_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COHORTS = [
    "CPTAC-PDA",
    "MSD",
    "TCIA-Pancreas-CT",
]

FEATURES = [
    "sampled_median",
    "sampled_p01",
    "sampled_p99",
    "spacing_x_mm",
    "spacing_z_mm",
    "volume_depth",
]


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("STEP 16B: FORMAL COHORT STATISTICAL COMPARISON")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input report not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "patient_id",
    "cohort",
    "status",
    "sampled_median",
    "sampled_p01",
    "sampled_p99",
    "voxel_spacing_mm",
    "image_shape",
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

df = df[df["status"] == "PASS"].copy()

df = df[df["cohort"].isin(COHORTS)].copy()

print("\nLoaded records:", len(df))

print("\nCohort counts:")
print(df["cohort"].value_counts().to_string())


# ============================================================
# 2. EXTRACT GEOMETRY FEATURES
# ============================================================

def parse_spacing(value, axis):
    if pd.isna(value):
        return np.nan

    parts = str(value).split(";")

    if len(parts) != 3:
        return np.nan

    try:
        return float(parts[axis])
    except (ValueError, TypeError):
        return np.nan


def parse_depth(value):
    if pd.isna(value):
        return np.nan

    parts = str(value).lower().split("x")

    if len(parts) != 3:
        return np.nan

    try:
        return float(parts[2])
    except (ValueError, TypeError):
        return np.nan


df["spacing_x_mm"] = df["voxel_spacing_mm"].apply(
    lambda x: parse_spacing(x, 0)
)

df["spacing_z_mm"] = df["voxel_spacing_mm"].apply(
    lambda x: parse_spacing(x, 2)
)

df["volume_depth"] = df["image_shape"].apply(
    parse_depth
)

for feature in FEATURES:
    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

print("\nFeature availability:")

print(
    df.groupby("cohort")[FEATURES]
    .count()
    .to_string()
)


# ============================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS")
print("=" * 70)

descriptive_rows = []

for feature in FEATURES:

    for cohort in COHORTS:

        values = df.loc[
            df["cohort"] == cohort,
            feature
        ].dropna()

        if len(values) == 0:
            continue

        descriptive_rows.append({

            "feature": feature,
            "cohort": cohort,
            "n": len(values),

            "mean": values.mean(),
            "std": values.std(),

            "median": values.median(),

            "q1": values.quantile(0.25),
            "q3": values.quantile(0.75),

            "iqr": (
                values.quantile(0.75)
                - values.quantile(0.25)
            ),

            "minimum": values.min(),
            "maximum": values.max(),

        })


descriptive = pd.DataFrame(descriptive_rows)

descriptive.to_csv(
    OUTPUT_DIR / "descriptive_statistics.csv",
    index=False
)

print(
    descriptive.round(4).to_string(index=False)
)


# ============================================================
# 4. KRUSKAL-WALLIS TEST
# ============================================================

print("\n" + "=" * 70)
print("KRUSKAL-WALLIS THREE-COHORT TEST")
print("=" * 70)

kw_results = []

for feature in FEATURES:

    groups = []

    for cohort in COHORTS:

        values = df.loc[
            df["cohort"] == cohort,
            feature
        ].dropna().values

        groups.append(values)

    valid_groups = [
        group for group in groups
        if len(group) > 0
    ]

    if len(valid_groups) < 2:
        continue

    if len(set(
        np.concatenate(valid_groups)
    )) < 2:

        statistic = 0.0
        p_value = 1.0

    else:

        result = kruskal(*valid_groups)

        statistic = result.statistic
        p_value = result.pvalue

    total_n = sum(
        len(group) for group in valid_groups
    )

    k = len(valid_groups)

    # Kruskal-Wallis epsilon-squared effect size
    epsilon_squared = (
        (statistic - k + 1)
        / (total_n - k)
        if total_n > k else np.nan
    )

    kw_results.append({

        "feature": feature,
        "groups": k,
        "total_n": total_n,
        "H_statistic": statistic,
        "p_value": p_value,
        "epsilon_squared": epsilon_squared,

    })


kw_df = pd.DataFrame(kw_results)

kw_df.to_csv(
    OUTPUT_DIR / "kruskal_wallis_results.csv",
    index=False
)

print(
    kw_df.round(6).to_string(index=False)
)


# ============================================================
# 5. BENJAMINI-HOCHBERG CORRECTION
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    n = len(p_values)

    if n == 0:
        return np.array([])

    order = np.argsort(p_values)

    ranked = p_values[order]

    adjusted = ranked * n / np.arange(
        1, n + 1
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0,
        1
    )

    output = np.empty(n)

    output[order] = adjusted

    return output


kw_df["p_adjusted_bh"] = benjamini_hochberg(
    kw_df["p_value"].values
)

kw_df["significant_bh_0.05"] = (
    kw_df["p_adjusted_bh"] < 0.05
)

kw_df.to_csv(
    OUTPUT_DIR / "kruskal_wallis_results.csv",
    index=False
)


# ============================================================
# 6. PAIRWISE MANN-WHITNEY TESTS
# ============================================================

print("\n" + "=" * 70)
print("PAIRWISE MANN-WHITNEY U TESTS")
print("=" * 70)

pairs = [
    ("CPTAC-PDA", "MSD"),
    ("CPTAC-PDA", "TCIA-Pancreas-CT"),
    ("MSD", "TCIA-Pancreas-CT"),
]

pairwise_rows = []

for feature in FEATURES:

    for group_a, group_b in pairs:

        a = df.loc[
            df["cohort"] == group_a,
            feature
        ].dropna().values

        b = df.loc[
            df["cohort"] == group_b,
            feature
        ].dropna().values

        if len(a) < 2 or len(b) < 2:
            continue

        result = mannwhitneyu(
            a,
            b,
            alternative="two-sided",
            method="auto"
        )

        u_statistic = result.statistic

        # Rank-biserial correlation
        rank_biserial = (
            2 * u_statistic / (len(a) * len(b))
        ) - 1

        pairwise_rows.append({

            "feature": feature,
            "group_a": group_a,
            "group_b": group_b,

            "n_a": len(a),
            "n_b": len(b),

            "median_a": np.median(a),
            "median_b": np.median(b),

            "U_statistic": u_statistic,
            "p_value": result.pvalue,

            "rank_biserial_correlation": rank_biserial,

        })


pairwise_df = pd.DataFrame(pairwise_rows)

if not pairwise_df.empty:

    # Correct across all 18 pairwise feature tests
    pairwise_df["p_adjusted_bh"] = (
        benjamini_hochberg(
            pairwise_df["p_value"].values
        )
    )

    pairwise_df["significant_bh_0.05"] = (
        pairwise_df["p_adjusted_bh"] < 0.05
    )

pairwise_df.to_csv(
    OUTPUT_DIR / "pairwise_mann_whitney_results.csv",
    index=False
)

print(
    pairwise_df.round(6).to_string(index=False)
)


# ============================================================
# 7. PRIMARY CPTAC VS TCIA COMPARISON
# ============================================================

primary = pairwise_df[
    (
        pairwise_df["group_a"] == "CPTAC-PDA"
    )
    &
    (
        pairwise_df["group_b"] == "TCIA-Pancreas-CT"
    )
].copy()

primary.to_csv(
    OUTPUT_DIR / "primary_cptac_vs_tcia_results.csv",
    index=False
)


# ============================================================
# 8. GENERATE BOXPLOTS
# ============================================================

print("\nGenerating boxplots...")

for feature in FEATURES:

    plot_data = []

    labels = []

    for cohort in COHORTS:

        values = df.loc[
            df["cohort"] == cohort,
            feature
        ].dropna().values

        if len(values) > 0:

            plot_data.append(values)

            labels.append(cohort)

    if not plot_data:
        continue

    plt.figure(figsize=(9, 5))

    plt.boxplot(
        plot_data,
        tick_labels=labels,
        showmeans=True
    )

    plt.title(
        f"Cohort Comparison: {feature}"
    )

    plt.ylabel(feature)

    plt.xticks(rotation=15)

    plt.grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{feature}_boxplot.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 9. SAVE ANALYSIS SUMMARY
# ============================================================

summary = {

    "step": "16B",

    "input_file": str(INPUT_FILE),

    "cohorts": COHORTS,

    "features": FEATURES,

    "total_cases": int(len(df)),

    "cohort_counts": {
        str(k): int(v)
        for k, v in df["cohort"].value_counts().items()
    },

    "statistical_tests": {

        "overall": "Kruskal-Wallis",

        "pairwise": "Mann-Whitney U",

        "multiple_testing": (
            "Benjamini-Hochberg correction"
        ),

        "effect_size": (
            "Rank-biserial correlation and "
            "Kruskal-Wallis epsilon-squared"
        ),

    },

    "limitations": [

        "Observational cohort comparison",

        "Source and label are completely confounded "
        "between CPTAC and TCIA",

        "Image-property differences do not establish "
        "causal influence on model predictions",

        "Sampled intensity values are not independently "
        "verified calibrated HU measurements",

        "NIfTI and DICOM geometry conventions require "
        "careful interpretation",

        "Statistical significance does not establish "
        "clinical or model-level significance",

    ],

    "output_directory": str(OUTPUT_DIR),

}

with open(
    OUTPUT_DIR / "step16b_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# 10. COMPLETION
# ============================================================

print("\n" + "=" * 70)

print("STEP 16B COMPLETED")

print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):

    print(
        f"{file.name:45s} "
        f"{file.stat().st_size:,} bytes"
    )

print("\nInterpretation reminder:")
print(
    "Statistical cohort differences do not prove "
    "that the model learned source-specific features."
)

print("\nSTEP 16B: PASS")