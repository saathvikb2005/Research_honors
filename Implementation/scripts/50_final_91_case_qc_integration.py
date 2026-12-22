"""
Script 50: Final 91-case QC integration.

Combines:
    Script 45 - CT/mask geometry and label integrity
    Script 48 - Full-cohort 3D anatomical consistency
    Script 49 - Targeted visual review

Creates:
    script50_final_91_case_qc.csv
    script50_qc_summary.csv
    script50_review_flags.csv
    script50_summary.txt

No cases are automatically excluded.
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 1. PATHS
# ============================================================

BASE = Path(
    r"D:\RESEARCH HONORS\Implementation\results\cohort_phase"
)

OUT = BASE / "script50"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "geometry": BASE / "script45" /
        "nifti_ct_mask_geometry_case_report.csv",

    "labels": BASE / "script45" /
        "nifti_mask_label_integrity_report.csv",

    "anatomy": BASE / "script48" /
        "script48_full_cohort_case_report.csv",

    "cohort_summary": BASE / "script48" /
        "script48_cohort_summary.csv",

    "visual_review": BASE / "script49" /
        "script49_case_review_summary.csv",

    "review_priority": BASE / "script49" /
        "script49_visual_review_priority.csv",
}


# ============================================================
# 2. LOAD AND VALIDATE INPUT FILES
# ============================================================

print("\n" + "=" * 65)
print("SCRIPT 50 - FINAL 91-CASE QC INTEGRATION")
print("=" * 65)

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Required input missing: {path}"
        )

    print(f"[FOUND] {name}: {path.name}")


geometry = pd.read_csv(FILES["geometry"])
labels = pd.read_csv(FILES["labels"])
anatomy = pd.read_csv(FILES["anatomy"])
cohort_summary = pd.read_csv(FILES["cohort_summary"])
visual = pd.read_csv(FILES["visual_review"])
priority = pd.read_csv(FILES["review_priority"])


# Normalize identifier whitespace, preserving case.
for df in [geometry, anatomy, visual, priority, labels]:
    if "patient_id" in df.columns:
        df["patient_id"] = df["patient_id"].astype(str).str.strip()


# ============================================================
# 3. BASIC DATASET VALIDATION
# ============================================================

print("\n[1/8] Validating report dimensions...")

assert len(geometry) == 91, (
    f"Expected 91 geometry records, found {len(geometry)}"
)

assert len(anatomy) == 91, (
    f"Expected 91 anatomy records, found {len(anatomy)}"
)

assert geometry["patient_id"].is_unique, (
    "Duplicate patient IDs in geometry report"
)

assert anatomy["patient_id"].is_unique, (
    "Duplicate patient IDs in anatomy report"
)

assert set(geometry["patient_id"]) == set(anatomy["patient_id"]), (
    "Patient IDs differ between Script45 and Script48"
)

print("[PASS] 91 unique cases in both reports.")
print("[PASS] Patient IDs match.")


# ============================================================
# 4. AGGREGATE MASK LABEL INTEGRITY
# ============================================================

print("\n[2/8] Checking mask label integrity...")

label_results = []

for patient_id, group in labels.groupby("patient_id"):

    result = {
        "patient_id": patient_id,
        "pancreas_labels_valid": False,
        "tumor_labels_valid": False,
        "pancreas_foreground_count": 0,
        "tumor_foreground_count": 0,
        "label_integrity_pass": False,
    }

    for mask_type in ["pancreas", "tumor"]:

        subset = group[group["mask_type"] == mask_type]

        values = set(
            pd.to_numeric(
                subset["label_value"],
                errors="coerce"
            ).dropna().astype(int)
        )

        foreground = subset[
            pd.to_numeric(
                subset["label_value"],
                errors="coerce"
            ) == 1
        ]

        foreground_count = int(
            pd.to_numeric(
                foreground["voxel_count"],
                errors="coerce"
            ).fillna(0).sum()
        )

        valid = values == {0, 1} and foreground_count > 0

        result[f"{mask_type}_labels_valid"] = valid
        result[f"{mask_type}_foreground_count"] = foreground_count

    result["label_integrity_pass"] = (
        result["pancreas_labels_valid"]
        and result["tumor_labels_valid"]
    )

    label_results.append(result)


label_qc = pd.DataFrame(label_results)

assert len(label_qc) == 91, (
    f"Expected 91 label records, found {len(label_qc)}"
)

print(
    "[RESULT] Label integrity PASS:",
    int(label_qc["label_integrity_pass"].sum())
)

print(
    "[RESULT] Label integrity REVIEW:",
    int((~label_qc["label_integrity_pass"]).sum())
)


# ============================================================
# 5. MERGE SCRIPT45 AND SCRIPT48
# ============================================================

print("\n[3/8] Merging geometry and anatomical reports...")

final = geometry.merge(
    anatomy,
    on="patient_id",
    how="outer",
    suffixes=("_s45", "_s48"),
    validate="one_to_one"
)

assert len(final) == 91, (
    f"Unexpected merged row count: {len(final)}"
)

# Merge label integrity.
final = final.merge(
    label_qc,
    on="patient_id",
    how="left",
    validate="one_to_one"
)

# Retain a single cohort field.
if "cohort_s45" in final.columns:
    final["cohort"] = final["cohort_s45"].fillna(
        final.get("cohort_s48")
    )

# Rename selected columns for clarity.
rename_map = {
    "status_s45": "geometry_status",
    "status_s48": "anatomy_status",
    "review_status": "anatomy_review_status",
    "tumor_containment": "tumor_containment_3d",
    "tumor_slices_without_pancreas":
        "tumor_slices_without_pancreas",
}

final.rename(
    columns={
        k: v for k, v in rename_map.items()
        if k in final.columns
    },
    inplace=True
)

print("[PASS] Consolidated 91 patient records.")


# ============================================================
# 6. ATTACH SCRIPT49 VISUAL REVIEW
# ============================================================

print("\n[4/8] Attaching targeted visual review results...")

visual_columns = [
    "patient_id",
    "script48_tumour_containment",
    "tumour_positive_slices",
    "slice_overlays_created",
    "status",
]

visual_subset = visual[
    [c for c in visual_columns if c in visual.columns]
].copy()

visual_subset.rename(
    columns={
        "status": "script49_processing_status",
        "script48_tumour_containment":
            "script49_reference_containment",
        "tumour_positive_slices":
            "script49_tumour_positive_slices",
        "slice_overlays_created":
            "script49_overlays_created",
    },
    inplace=True
)

final = final.merge(
    visual_subset,
    on="patient_id",
    how="left",
    validate="one_to_one"
)

priority_subset = priority.copy()

priority_subset.rename(
    columns={
        "mean_slice_containment":
            "script49_mean_slice_containment",
        "min_slice_containment":
            "script49_min_slice_containment",
        "slices_with_zero_containment":
            "script49_zero_containment_slices",
        "total_outside_tumour_voxels":
            "script49_outside_tumour_voxels",
    },
    inplace=True
)

priority_columns = [
    "patient_id",
    "script49_mean_slice_containment",
    "script49_min_slice_containment",
    "script49_zero_containment_slices",
    "script49_outside_tumour_voxels",
]

final = final.merge(
    priority_subset[
        [c for c in priority_columns if c in priority_subset.columns]
    ],
    on="patient_id",
    how="left",
    validate="one_to_one"
)

final["script49_targeted_review"] = (
    final["script49_processing_status"].notna()
)

final["script49_priority_review"] = (
    final["script49_mean_slice_containment"].notna()
)

print(
    "[RESULT] Targeted cases:",
    int(final["script49_targeted_review"].sum())
)

print(
    "[RESULT] Priority cases:",
    int(final["script49_priority_review"].sum())
)


# ============================================================
# 7. GENERATE QC FLAGS
# ============================================================

print("\n[5/8] Generating transparent review flags...")

def as_bool(series):
    return series.astype(str).str.strip().str.lower().eq("true")


geometry_pass = (
    final["geometry_status"].astype(str).str.upper() == "PASS"
)

anatomy_pass = (
    final["anatomy_status"].astype(str).str.upper() == "PASS"
)

label_pass = final["label_integrity_pass"].fillna(False)

same_grid = as_bool(final["tumor_pancreas_same_grid"])

pancreas_shape_match = as_bool(
    final["pancreas_shape_match_ct"]
)

tumor_shape_match = as_bool(
    final["tumor_shape_match_ct"]
)

pancreas_affine_match = as_bool(
    final["pancreas_affine_match_ct"]
)

tumor_affine_match = as_bool(
    final["tumor_affine_match_ct"]
)

pancreas_empty = as_bool(final["pancreas_mask_empty"])
tumor_empty = as_bool(final["tumor_mask_empty"])

final["geometry_integrity_pass"] = (
    geometry_pass
    & same_grid
    & pancreas_shape_match
    & tumor_shape_match
    & pancreas_affine_match
    & tumor_affine_match
    & ~pancreas_empty
    & ~tumor_empty
)

containment = pd.to_numeric(
    final["tumor_containment_3d"],
    errors="coerce"
)

zero_slices = pd.to_numeric(
    final["script49_zero_containment_slices"],
    errors="coerce"
).fillna(0)

slices_without_pancreas = pd.to_numeric(
    final["tumor_slices_without_pancreas"],
    errors="coerce"
).fillna(0)

final["low_3d_containment_flag"] = containment < 0.80

final["zero_containment_slice_flag"] = zero_slices > 0

final["tumor_slices_without_pancreas_flag"] = (
    slices_without_pancreas > 0
)

final["review_required"] = (
    ~final["geometry_integrity_pass"]
    | ~label_pass
    | ~anatomy_pass
    | final["low_3d_containment_flag"].fillna(False)
    | final["zero_containment_slice_flag"]
    | final["tumor_slices_without_pancreas_flag"]
)

def make_review_reasons(row):

    reasons = []

    if not row["geometry_integrity_pass"]:
        reasons.append("GEOMETRY_OR_MASK_INTEGRITY")

    if not row["label_integrity_pass"]:
        reasons.append("MASK_LABEL_INTEGRITY")

    if str(row["anatomy_status"]).upper() != "PASS":
        reasons.append("ANATOMICAL_PROCESSING_STATUS")

    if pd.notna(row["tumor_containment_3d"]):
        if float(row["tumor_containment_3d"]) < 0.80:
            reasons.append("LOW_TUMOR_PANCREAS_CONTAINMENT")

    if row["script49_zero_containment_slices"] is not None:
        if pd.notna(row["script49_zero_containment_slices"]):
            if float(row["script49_zero_containment_slices"]) > 0:
                reasons.append("ZERO_CONTAINMENT_SLICES")

    if pd.notna(row["tumor_slices_without_pancreas"]):
        if float(row["tumor_slices_without_pancreas"]) > 0:
            reasons.append("TUMOR_POSITIVE_SLICES_WITHOUT_PANCREAS")

    return ";".join(reasons)


final["review_reasons_script50"] = final.apply(
    make_review_reasons,
    axis=1
)

# This is a QC disposition, not a clinical diagnosis.
final["script50_qc_disposition"] = np.where(
    final["review_required"],
    "RETAIN_PENDING_REVIEW",
    "RETAIN_QC_PASS"
)

print(
    "[RESULT] Cases requiring review:",
    int(final["review_required"].sum())
)

print(
    "[RESULT] Cases passing current QC rules:",
    int((~final["review_required"]).sum())
)


# ============================================================
# 8. CREATE SUMMARY REPORTS
# ============================================================

print("\n[6/8] Creating cohort summary...")

summary_rows = []

for cohort, group in final.groupby("cohort"):

    c = pd.to_numeric(
        group["tumor_containment_3d"],
        errors="coerce"
    )

    summary_rows.append({
        "cohort": cohort,
        "cases": len(group),
        "geometry_pass": int(
            group["geometry_integrity_pass"].sum()
        ),
        "label_integrity_pass": int(
            group["label_integrity_pass"].sum()
        ),
        "anatomy_processing_pass": int(
            (
                group["anatomy_status"].astype(str).str.upper()
                == "PASS"
            ).sum()
        ),
        "mean_tumor_containment": c.mean(),
        "median_tumor_containment": c.median(),
        "cases_below_80_percent": int((c < 0.80).sum()),
        "cases_requiring_review": int(
            group["review_required"].sum()
        ),
        "targeted_visual_reviews": int(
            group["script49_targeted_review"].sum()
        ),
        "priority_visual_reviews": int(
            group["script49_priority_review"].sum()
        ),
    })


summary = pd.DataFrame(summary_rows)


# ============================================================
# 9. EXPORT
# ============================================================

print("\n[7/8] Exporting reports...")

final_path = OUT / "script50_final_91_case_qc.csv"
summary_path = OUT / "script50_qc_summary.csv"
flags_path = OUT / "script50_review_flags.csv"
text_path = OUT / "script50_summary.txt"

final.to_csv(final_path, index=False)

summary.to_csv(summary_path, index=False)

final.loc[
    final["review_required"]
].to_csv(flags_path, index=False)


# ============================================================
# 10. HUMAN-READABLE SUMMARY
# ============================================================

print("\n[8/8] Writing final summary...")

lines = [
    "SCRIPT 50 - FINAL 91-CASE QC INTEGRATION",
    "=" * 65,
    "",
    f"Total cases: {len(final)}",
    f"Geometry integrity PASS: {int(final['geometry_integrity_pass'].sum())}",
    f"Label integrity PASS: {int(final['label_integrity_pass'].sum())}",
    f"Cases requiring review: {int(final['review_required'].sum())}",
    f"Cases retained pending review: {int((final['script50_qc_disposition'] == 'RETAIN_PENDING_REVIEW').sum())}",
    "",
    "COHORT SUMMARY",
    "-" * 65,
    summary.to_string(index=False),
    "",
    "IMPORTANT INTERPRETATION",
    "-" * 65,
    "1. No cases were automatically excluded.",
    "2. Geometry PASS does not establish clinical annotation validity.",
    "3. Tumour-pancreas containment is a screening metric, not a",
    "   definitive clinical criterion.",
    "4. Low containment and zero-containment slices require review.",
    "5. Final inclusion decisions require documented manual review.",
    "",
    "OUTPUT FILES",
    "-" * 65,
    str(final_path),
    str(summary_path),
    str(flags_path),
]

text_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)


# ============================================================
# FINAL CONSOLE REPORT
# ============================================================

print("\n" + "=" * 65)
print("SCRIPT 50 COMPLETED")
print("=" * 65)

print(f"Total cases: {len(final)}")
print(f"Geometry PASS: {int(final['geometry_integrity_pass'].sum())}")
print(f"Label integrity PASS: {int(final['label_integrity_pass'].sum())}")
print(f"Cases requiring review: {int(final['review_required'].sum())}")

print("\nCOHORT SUMMARY:")
print(summary.to_string(index=False))

print("\nOUTPUT DIRECTORY:")
print(OUT)

print("\nNo cases were automatically excluded.")