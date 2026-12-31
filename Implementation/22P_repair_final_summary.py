
from pathlib import Path
import json
import pandas as pd

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")
OUT = ROOT / "results" / "model_development" / "step22p_full_cohort_physical_space_harmonization"

results_path = OUT / "step22p_patient_harmonization_results.csv"
errors_path = OUT / "step22p_errors.csv"

# --------------------------------------------------
# 1. Load patient results
# --------------------------------------------------
if not results_path.exists():
    raise FileNotFoundError(f"Patient results not found: {results_path}")

results = pd.read_csv(results_path)

if results.empty:
    raise ValueError("Patient results CSV is empty. Do not proceed.")

print("\nPATIENT RESULTS")
print("Rows:", len(results))
print("Columns:", results.columns.tolist())

# --------------------------------------------------
# 2. Load errors safely
# --------------------------------------------------
error_columns = ["patient_id", "cohort", "error"]

if errors_path.exists() and errors_path.stat().st_size > 0:
    try:
        errors = pd.read_csv(errors_path)
    except pd.errors.EmptyDataError:
        errors = pd.DataFrame(columns=error_columns)
else:
    errors = pd.DataFrame(columns=error_columns)

print("\nERROR AUDIT")
print("Error records:", len(errors))

# --------------------------------------------------
# 3. Identify result columns
# --------------------------------------------------
print("\nAVAILABLE RESULT COLUMNS:")
for col in results.columns:
    print("-", col)

# --------------------------------------------------
# 4. Cohort summary
# --------------------------------------------------
if "cohort" not in results.columns:
    raise KeyError(
        "The patient results file has no 'cohort' column. "
        "Review the printed column names before proceeding."
    )

cohort_summary = (
    results.groupby("cohort", dropna=False)
    .size()
    .reset_index(name="patient_count")
)

# Add PASS/FAIL counts if status column exists
status_col = next(
    (c for c in ["status", "Status", "result", "Result"] if c in results.columns),
    None
)

if status_col:
    status_summary = (
        results.groupby(["cohort", status_col], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    cohort_summary = cohort_summary.merge(
        status_summary, on="cohort", how="left"
    )

cohort_summary.to_csv(OUT / "step22p_cohort_summary.csv", index=False)

# --------------------------------------------------
# 5. Intensity audit
# --------------------------------------------------
intensity_candidates = [
    "ct_min", "ct_max", "ct_mean", "ct_std",
    "intensity_min", "intensity_max",
    "intensity_mean", "intensity_std"
]

intensity_cols = [c for c in intensity_candidates if c in results.columns]

if intensity_cols:
    intensity_audit = results.groupby("cohort")[intensity_cols].agg(
        ["min", "max", "mean"]
    )
    intensity_audit.to_csv(OUT / "step22p_intensity_audit.csv")
else:
    intensity_audit = pd.DataFrame()
    print("\nNo recognized intensity columns found; skipping intensity aggregation.")

# --------------------------------------------------
# 6. Summary JSON
# --------------------------------------------------
summary = {
    "total_patient_records": int(len(results)),
    "cohort_counts": {
        str(k): int(v)
        for k, v in results["cohort"].value_counts(dropna=False).items()
    },
    "error_records": int(len(errors)),
    "status_column": status_col,
    "status_counts": (
        {str(k): int(v) for k, v in results[status_col].value_counts(dropna=False).items()}
        if status_col else {}
    ),
    "intensity_columns_found": intensity_cols,
    "patient_results_file": str(results_path),
    "errors_file": str(errors_path)
}

with open(OUT / "step22p_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 60)
print("STEP 22P SUMMARY REPAIR COMPLETED")
print("=" * 60)
print(json.dumps(summary, indent=4))

print("\nCOHORT SUMMARY")
print(cohort_summary.to_string(index=False))

print("\nGenerated files:")
print(OUT / "step22p_cohort_summary.csv")
print(OUT / "step22p_intensity_audit.csv")
print(OUT / "step22p_summary.json")