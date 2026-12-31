from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# ============================================================
# STEP22F — PHYSICAL GEOMETRY HARMONIZATION ASSESSMENT
# Read-only audit. Does not modify source data or model outputs.
# ============================================================

ROOT = Path.cwd()

STEP22C_FILE = (
    ROOT / "results" / "preprocessing" /
    "step22c_physical_geometry_orientation_audit" /
    "step22c_patient_physical_geometry.csv"
)

STEP22E_C_FILE = (
    ROOT / "results" / "model_development" /
    "step22e_c_cohort_inplane_geometry_audit" /
    "step22e_c_patient_geometry.csv"
)

OUT = (
    ROOT / "results" / "model_development" /
    "step22f_physical_geometry_harmonization_assessment"
)
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 5000

# ------------------------------------------------------------
# 1. Load and validate
# ------------------------------------------------------------

for file in [STEP22C_FILE, STEP22E_C_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Required file not found: {file}")

physical = pd.read_csv(STEP22C_FILE)
nifti_detail = pd.read_csv(STEP22E_C_FILE)

required_physical = [
    "patient_id", "cohort", "label", "source_type",
    "spacing_x", "spacing_y", "spacing_z",
    "original_fov_x_mm", "original_fov_y_mm",
    "effective_pixel_spacing_x_after_resize_mm",
    "effective_pixel_spacing_y_after_resize_mm",
    "axis_codes", "axis0_direction_label",
    "axis1_direction_label", "axis2_direction_label",
    "status"
]

required_nifti = [
    "patient_id", "inplane_spacing_ratio",
    "inplane_x_spacing_mm", "inplane_y_spacing_mm",
    "slice_spacing_mm", "physical_fov_x_mm",
    "physical_fov_y_mm", "physical_aspect_ratio"
]

for col in required_physical:
    if col not in physical.columns:
        raise ValueError(f"Missing Step22C column: {col}")

for col in required_nifti:
    if col not in nifti_detail.columns:
        raise ValueError(f"Missing Step22E-C column: {col}")

if physical["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in Step22C.")

if nifti_detail["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in Step22E-C.")

if len(physical) != 122:
    raise ValueError(f"Expected 122 Step22C records, found {len(physical)}.")

# ------------------------------------------------------------
# 2. Merge patient-level geometry
# ------------------------------------------------------------

detail_cols = [
    "patient_id",
    "inplane_spacing_ratio",
    "inplane_x_spacing_mm",
    "inplane_y_spacing_mm",
    "slice_spacing_mm",
    "physical_fov_x_mm",
    "physical_fov_y_mm",
    "physical_aspect_ratio"
]

merged = physical.merge(
    nifti_detail[detail_cols],
    on="patient_id",
    how="left",
    validate="one_to_one"
)

# Step22E-C provides the more detailed NIfTI in-plane audit.
# For DICOM patients, calculate spacing ratio from Step22C.
merged["inplane_spacing_ratio_final"] = np.nan

is_nifti = merged["source_type"].astype(str).str.upper().eq("NIFTI")
is_dicom = merged["source_type"].astype(str).str.upper().eq("DICOM")

merged.loc[is_nifti, "inplane_spacing_ratio_final"] = (
    merged.loc[is_nifti, "inplane_spacing_ratio"]
)

sx = pd.to_numeric(merged["spacing_x"], errors="coerce")
sy = pd.to_numeric(merged["spacing_y"], errors="coerce")

dicom_ratio = np.maximum(sx, sy) / np.minimum(sx, sy)

merged.loc[is_dicom, "inplane_spacing_ratio_final"] = (
    dicom_ratio[is_dicom]
)

# Use detailed NIfTI values where available; Step22C values otherwise.
merged["slice_spacing_mm_final"] = pd.to_numeric(
    merged["spacing_z"], errors="coerce"
)
merged.loc[is_nifti, "slice_spacing_mm_final"] = (
    merged.loc[is_nifti, "slice_spacing_mm"]
)

# ------------------------------------------------------------
# 3. Numeric conversion
# ------------------------------------------------------------

metric_columns = [
    "original_fov_x_mm",
    "original_fov_y_mm",
    "effective_pixel_spacing_x_after_resize_mm",
    "effective_pixel_spacing_y_after_resize_mm",
    "spacing_x", "spacing_y",
    "slice_spacing_mm_final",
    "inplane_spacing_ratio_final"
]

for col in metric_columns:
    merged[col] = pd.to_numeric(merged[col], errors="coerce")

merged["mean_fov_mm"] = (
    merged["original_fov_x_mm"] +
    merged["original_fov_y_mm"]
) / 2

merged["mean_effective_spacing_mm"] = (
    merged["effective_pixel_spacing_x_after_resize_mm"] +
    merged["effective_pixel_spacing_y_after_resize_mm"]
) / 2

merged["fov_aspect_ratio"] = (
    merged["original_fov_x_mm"] /
    merged["original_fov_y_mm"]
)

merged["anisotropy_over_1_10"] = (
    merged["inplane_spacing_ratio_final"] > 1.10
)

merged["anisotropy_over_1_20"] = (
    merged["inplane_spacing_ratio_final"] > 1.20
)

# ------------------------------------------------------------
# 4. Integrity and cohort checks
# ------------------------------------------------------------

expected_counts = {
    "CPTAC-PDA": 42,
    "TCIA-Pancreas-CT": 80
}

cohort_counts = merged["cohort"].value_counts().to_dict()

for cohort, expected in expected_counts.items():
    actual = cohort_counts.get(cohort, 0)
    if actual != expected:
        raise ValueError(
            f"{cohort}: expected {expected}, found {actual}"
        )

if merged["patient_id"].nunique() != 122:
    raise ValueError("Patient-level uniqueness check failed.")

if merged["status"].astype(str).str.upper().ne("PASS").any():
    raise ValueError("Some Step22C geometry records did not PASS.")

# ------------------------------------------------------------
# 5. Descriptive statistics
# ------------------------------------------------------------

comparison_metrics = [
    "original_fov_x_mm",
    "original_fov_y_mm",
    "mean_fov_mm",
    "effective_pixel_spacing_x_after_resize_mm",
    "effective_pixel_spacing_y_after_resize_mm",
    "mean_effective_spacing_mm",
    "slice_spacing_mm_final",
    "inplane_spacing_ratio_final",
    "fov_aspect_ratio"
]

summary_rows = []

for cohort in expected_counts:
    subset = merged[merged["cohort"] == cohort]

    for metric in comparison_metrics:
        values = subset[metric].dropna().astype(float)

        summary_rows.append({
            "cohort": cohort,
            "metric": metric,
            "n": int(values.count()),
            "mean": float(values.mean()) if len(values) else None,
            "std": float(values.std()) if len(values) > 1 else None,
            "median": float(values.median()) if len(values) else None,
            "q1": float(values.quantile(0.25)) if len(values) else None,
            "q3": float(values.quantile(0.75)) if len(values) else None,
            "minimum": float(values.min()) if len(values) else None,
            "maximum": float(values.max()) if len(values) else None
        })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT / "step22f_cohort_descriptive_statistics.csv",
                  index=False)

# ------------------------------------------------------------
# 6. Between-cohort statistical comparison
# ------------------------------------------------------------

def cliffs_delta(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if len(a) == 0 or len(b) == 0:
        return None

    greater = sum(np.sum(a_i > b) for a_i in a)
    less = sum(np.sum(a_i < b) for a_i in a)

    return float((greater - less) / (len(a) * len(b)))


def bootstrap_median_difference(a, b, iterations=5000):
    rng = np.random.default_rng(RANDOM_SEED)
    differences = []

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    for _ in range(iterations):
        sample_a = rng.choice(a, size=len(a), replace=True)
        sample_b = rng.choice(b, size=len(b), replace=True)

        differences.append(
            np.median(sample_b) - np.median(sample_a)
        )

    return (
        float(np.median(differences)),
        float(np.percentile(differences, 2.5)),
        float(np.percentile(differences, 97.5))
    )


test_rows = []

for metric in comparison_metrics:
    a = merged.loc[
        merged["cohort"] == "CPTAC-PDA", metric
    ].dropna().astype(float).values

    b = merged.loc[
        merged["cohort"] == "TCIA-Pancreas-CT", metric
    ].dropna().astype(float).values

    if len(a) < 2 or len(b) < 2:
        continue

    test = mannwhitneyu(a, b, alternative="two-sided")

    median_diff, ci_low, ci_high = bootstrap_median_difference(
        a, b, BOOTSTRAP_ITERATIONS
    )

    test_rows.append({
        "metric": metric,
        "CPTAC_n": len(a),
        "TCIA_n": len(b),
        "CPTAC_median": float(np.median(a)),
        "TCIA_median": float(np.median(b)),
        "TCIA_minus_CPTAC_median_difference": median_diff,
        "bootstrap_95CI_lower": ci_low,
        "bootstrap_95CI_upper": ci_high,
        "mann_whitney_U": float(test.statistic),
        "mann_whitney_p": float(test.pvalue),
        "cliffs_delta_TCIA_vs_CPTAC": cliffs_delta(b, a)
    })

tests_df = pd.DataFrame(test_rows)

# Benjamini-Hochberg correction
if len(tests_df):
    p = tests_df["mann_whitney_p"].values
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running_min = 1.0

    for rank_index in range(len(p) - 1, -1, -1):
        original_index = order[rank_index]
        rank = rank_index + 1
        value = p[original_index] * len(p) / rank
        running_min = min(running_min, value)
        adjusted[original_index] = min(running_min, 1.0)

    tests_df["p_bh_adjusted"] = adjusted

tests_df.to_csv(
    OUT / "step22f_between_cohort_statistical_tests.csv",
    index=False
)

# ------------------------------------------------------------
# 7. Distribution overlap
# ------------------------------------------------------------

overlap_rows = []

for metric in comparison_metrics:
    a = merged.loc[
        merged["cohort"] == "CPTAC-PDA", metric
    ].dropna().astype(float)

    b = merged.loc[
        merged["cohort"] == "TCIA-Pancreas-CT", metric
    ].dropna().astype(float)

    if len(a) == 0 or len(b) == 0:
        continue

    low = max(a.min(), b.min())
    high = min(a.max(), b.max())

    overlap_rows.append({
        "metric": metric,
        "CPTAC_min": float(a.min()),
        "CPTAC_max": float(a.max()),
        "TCIA_min": float(b.min()),
        "TCIA_max": float(b.max()),
        "ranges_overlap": bool(low <= high),
        "overlap_lower": float(low) if low <= high else None,
        "overlap_upper": float(high) if low <= high else None
    })

overlap_df = pd.DataFrame(overlap_rows)
overlap_df.to_csv(
    OUT / "step22f_cohort_range_overlap.csv",
    index=False
)

# ------------------------------------------------------------
# 8. Patient-level review flags
# ------------------------------------------------------------

merged["review_flags"] = ""

for idx, row in merged.iterrows():
    flags = []

    ratio = row["inplane_spacing_ratio_final"]

    if pd.notna(ratio) and ratio > 1.20:
        flags.append("HIGH_INPLANE_ANISOTROPY")
    elif pd.notna(ratio) and ratio > 1.10:
        flags.append("MODERATE_INPLANE_ANISOTROPY")

    fov_ratio = row["fov_aspect_ratio"]

    if pd.notna(fov_ratio) and (
        fov_ratio > 1.10 or fov_ratio < 1 / 1.10
    ):
        flags.append("FOV_ASPECT_RATIO_REVIEW")

    if (
        pd.isna(row["mean_fov_mm"]) or
        pd.isna(row["mean_effective_spacing_mm"]) or
        pd.isna(row["slice_spacing_mm_final"])
    ):
        flags.append("MISSING_PHYSICAL_MEASUREMENT")

    merged.at[idx, "review_flags"] = (
        ";".join(flags) if flags else "NONE"
    )

merged.to_csv(
    OUT / "step22f_patient_level_geometry.csv",
    index=False
)

review_df = merged[merged["review_flags"] != "NONE"].copy()

review_df.to_csv(
    OUT / "step22f_patient_review_cases.csv",
    index=False
)

# ------------------------------------------------------------
# 9. Orientation and source-type distribution
# ------------------------------------------------------------

orientation_table = pd.crosstab(
    merged["cohort"],
    merged["axis_codes"].fillna("MISSING")
)

orientation_table.to_csv(
    OUT / "step22f_orientation_distribution.csv"
)

source_table = pd.crosstab(
    merged["cohort"],
    merged["source_type"].fillna("MISSING")
)

source_table.to_csv(
    OUT / "step22f_source_type_distribution.csv"
)

# ------------------------------------------------------------
# 10. Summary JSON and report
# ------------------------------------------------------------

anisotropy_summary = {}

for cohort in expected_counts:
    subset = merged[merged["cohort"] == cohort]

    anisotropy_summary[cohort] = {
        "patients": int(len(subset)),
        "ratio_over_1_10": int(
            (subset["inplane_spacing_ratio_final"] > 1.10).sum()
        ),
        "ratio_over_1_20": int(
            (subset["inplane_spacing_ratio_final"] > 1.20).sum()
        ),
        "maximum_ratio": float(
            subset["inplane_spacing_ratio_final"].max()
        )
    }

summary = {
    "step": "22F",
    "title": "Physical Geometry Harmonization Assessment",
    "status": "COMPLETED",
    "patients": int(len(merged)),
    "unique_patients": int(merged["patient_id"].nunique()),
    "cohort_counts": cohort_counts,
    "anisotropy_summary": anisotropy_summary,
    "review_cases": int(len(review_df)),
    "source_data_modified": False,
    "patient_bags_modified": False,
    "checkpoints_modified": False,
    "models_retrained": False,
    "interpretation_limitations": [
        "Equal 224x224 tensor dimensions do not establish equal physical scale.",
        "Range overlap is descriptive and does not establish distribution equivalence.",
        "Geometry differences cannot be attributed solely to cohort source or disease.",
        "Cohort and label are completely confounded in the current primary dataset.",
        "This audit does not establish anatomical correctness or clinical validity.",
        "No geometry harmonization or image resampling was performed."
    ]
}

with open(OUT / "step22f_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

report = []

report.append("STEP22F — PHYSICAL GEOMETRY HARMONIZATION ASSESSMENT")
report.append("=" * 65)
report.append(f"Patients audited: {len(merged)}")
report.append(f"Unique patients: {merged['patient_id'].nunique()}")
report.append(f"Cohort counts: {cohort_counts}")

report.append("\nCOHORT ANISOTROPY")
for cohort, values in anisotropy_summary.items():
    report.append(
        f"{cohort}: {values['patients']} patients; "
        f"ratio >1.10: {values['ratio_over_1_10']}; "
        f"ratio >1.20: {values['ratio_over_1_20']}; "
        f"maximum ratio: {values['maximum_ratio']:.4f}"
    )

report.append("\nBETWEEN-COHORT STATISTICAL COMPARISONS")
for _, row in tests_df.iterrows():
    report.append(
        f"{row['metric']}: "
        f"CPTAC median={row['CPTAC_median']:.5f}; "
        f"TCIA median={row['TCIA_median']:.5f}; "
        f"TCIA-CPTAC median difference="
        f"{row['TCIA_minus_CPTAC_median_difference']:.5f}; "
        f"95% bootstrap CI="
        f"[{row['bootstrap_95CI_lower']:.5f}, "
        f"{row['bootstrap_95CI_upper']:.5f}]; "
        f"BH-adjusted p={row['p_bh_adjusted']:.6g}"
    )

report.append("\nPATIENT REVIEW")
report.append(f"Patients with review flags: {len(review_df)}")

report.append("\nLIMITATIONS")
for item in summary["interpretation_limitations"]:
    report.append(f"- {item}")

report.append("\nMODIFICATION STATUS")
report.append("Source data modified: NO")
report.append("Patient bags modified: NO")
report.append("Checkpoints modified: NO")
report.append("Models retrained: NO")

report_path = OUT / "step22f_report.txt"
report_path.write_text("\n".join(report), encoding="utf-8")

print("\n" + "\n".join(report))

print("\nOUTPUT DIRECTORY:")
print(OUT)

print("\nGENERATED FILES:")
for file in sorted(OUT.iterdir()):
    print(file.name)