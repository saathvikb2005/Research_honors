
from pathlib import Path
from datetime import datetime
import json
import re
import pandas as pd


# =========================================================
# SCRIPT 70: COHORT INDEPENDENCE & EVALUATION READINESS
# =========================================================

BASE = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    BASE / "results" / "cohort_phase" /
    "script43" / "integrated_cohort_manifest_v2.csv"
)

SCRIPT53_DIR = (
    BASE / "results" / "cohort_phase" /
    "script53_corrected"
)

OUT = (
    BASE / "results" / "cohort_phase" /
    "script70_cohort_independence_audit"
)

OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df, candidates):
    lookup = {norm(c): c for c in df.columns}

    for candidate in candidates:
        if norm(candidate) in lookup:
            return lookup[norm(candidate)]

    return None


def read_csv(path):
    return pd.read_csv(path, low_memory=False)


def json_safe(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def save_report(lines):
    (OUT / "script70_audit_report.txt").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ---------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------

print("=" * 76)
print("SCRIPT 70 - COHORT INDEPENDENCE & EVALUATION READINESS")
print("=" * 76)

if not MANIFEST.exists():
    raise FileNotFoundError(
        f"Integrated cohort manifest not found: {MANIFEST}"
    )

if not SCRIPT53_DIR.exists():
    raise FileNotFoundError(
        f"Script 53 directory not found: {SCRIPT53_DIR}"
    )

manifest = read_csv(MANIFEST)

print("\nManifest loaded:", MANIFEST)
print("Manifest shape:", manifest.shape)
print("Manifest columns:", list(manifest.columns))


# ---------------------------------------------------------
# IDENTIFY MANIFEST COLUMNS
# ---------------------------------------------------------

id_col = find_column(
    manifest,
    ["patient_id", "case_id", "subject_id", "patient", "case"]
)

cohort_col = find_column(
    manifest,
    ["cohort", "dataset", "source_cohort", "group"]
)

label_col = find_column(
    manifest,
    ["label", "target", "class", "diagnosis", "pdac_label"]
)

split_col = find_column(
    manifest,
    ["split_group", "evaluation_group", "analysis_group", "role"]
)

if id_col is None:
    raise RuntimeError(
        "Could not identify patient/case ID column. "
        "Inspect the manifest columns printed above."
    )

if cohort_col is None:
    raise RuntimeError(
        "Could not identify cohort/source column. "
        "Inspect the manifest columns printed above."
    )

if label_col is None:
    raise RuntimeError(
        "Could not identify label column. "
        "Inspect the manifest columns printed above."
    )


# ---------------------------------------------------------
# MANIFEST BASIC AUDIT
# ---------------------------------------------------------

df = manifest.copy()

df[id_col] = df[id_col].astype(str).str.strip()
df[cohort_col] = df[cohort_col].astype(str).str.strip()

df["_label_numeric"] = pd.to_numeric(
    df[label_col], errors="coerce"
)

total_rows = len(df)
unique_ids = df[id_col].nunique()
duplicate_rows = int(df[id_col].duplicated(keep=False).sum())
duplicate_ids = int(df.loc[
    df[id_col].duplicated(keep=False), id_col
].nunique())

missing_ids = int(
    df[id_col].isna().sum() +
    (df[id_col].str.lower().isin(["", "nan", "none"])).sum()
)

missing_labels = int(df["_label_numeric"].isna().sum())

cohort_counts = (
    df[cohort_col].value_counts(dropna=False)
    .to_dict()
)

label_counts = (
    df["_label_numeric"].value_counts(dropna=False)
    .sort_index()
    .to_dict()
)

print("\nBASIC COHORT AUDIT")
print("Rows:", total_rows)
print("Unique patient IDs:", unique_ids)
print("Duplicate patient IDs:", duplicate_ids)
print("Rows participating in duplicate IDs:", duplicate_rows)
print("Missing IDs:", missing_ids)
print("Missing labels:", missing_labels)
print("Cohort counts:", cohort_counts)
print("Label counts:", label_counts)


# ---------------------------------------------------------
# COHORT x LABEL CROSS-TABULATION
# ---------------------------------------------------------

cross_tab = pd.crosstab(
    df[cohort_col],
    df["_label_numeric"],
    dropna=False
)

cross_tab.to_csv(
    OUT / "script70_cohort_label_crosstab.csv"
)

print("\nCOHORT x LABEL")
print(cross_tab.to_string())


# ---------------------------------------------------------
# EXPECTED COHORT STRUCTURE CHECK
# ---------------------------------------------------------

cohort_normalized = df[cohort_col].map(norm)

cohort_rules = {
    "CPTAC": cohort_normalized.str.contains("cptac", na=False),
    "MSD": cohort_normalized.str.contains("msd", na=False),
    "TCIA_PANCREAS_CT": (
        cohort_normalized.str.contains("tcia", na=False)
        & ~cohort_normalized.str.contains("cptac", na=False)
    )
}

cohort_summary = {}

for name, mask in cohort_rules.items():
    subset = df.loc[mask]

    cohort_summary[name] = {
        "cases": int(len(subset)),
        "unique_patients": int(subset[id_col].nunique()),
        "label_distribution": {
            str(k): int(v)
            for k, v in subset["_label_numeric"]
            .value_counts(dropna=False).items()
        }
    }

print("\nEXPECTED COHORT STRUCTURE")
for name, values in cohort_summary.items():
    print(name, values)


# ---------------------------------------------------------
# PRIMARY / EXTERNAL EVALUATION GROUPS
# ---------------------------------------------------------

if split_col is not None:
    group_counts = (
        df[split_col].value_counts(dropna=False).to_dict()
    )
else:
    group_counts = None

# Use known cohort names to construct the expected groups.
is_cptac = cohort_rules["CPTAC"]
is_msd = cohort_rules["MSD"]
is_tcia = cohort_rules["TCIA_PANCREAS_CT"]

primary_mask = is_cptac | is_tcia
external_mask = is_msd

primary = df.loc[primary_mask].copy()
external = df.loc[external_mask].copy()

primary_cross = pd.crosstab(
    primary[cohort_col],
    primary["_label_numeric"],
    dropna=False
)

external_cross = pd.crosstab(
    external[cohort_col],
    external["_label_numeric"],
    dropna=False
)

primary_cross.to_csv(
    OUT / "script70_primary_cohort_label_distribution.csv"
)

external_cross.to_csv(
    OUT / "script70_external_cohort_label_distribution.csv"
)

print("\nPRIMARY COHORT")
print("Cases:", len(primary))
print("Unique patients:", primary[id_col].nunique())
print(primary_cross.to_string())

print("\nEXTERNAL COHORT")
print("Cases:", len(external))
print("Unique patients:", external[id_col].nunique())
print(external_cross.to_string())


# ---------------------------------------------------------
# SOURCE-LABEL CONFOUNDING AUDIT
# ---------------------------------------------------------

source_label_table = pd.crosstab(
    df[cohort_col],
    df["_label_numeric"],
    dropna=False
)

source_label_audit = {
    "source_column": cohort_col,
    "label_column": label_col,
    "source_label_table": {
        str(index): {
            str(col): int(value)
            for col, value in row.items()
        }
        for index, row in source_label_table.iterrows()
    },
    "interpretation": (
        "Source-label confounding is present if disease labels "
        "are separated by source cohort. The model may learn "
        "source-specific acquisition or preprocessing signals."
    )
}


# ---------------------------------------------------------
# PATIENT-LEVEL OVERLAP AUDIT
# ---------------------------------------------------------

cohort_id_sets = {}

for name, mask in cohort_rules.items():
    cohort_id_sets[name] = set(
        df.loc[mask, id_col].astype(str)
    )

overlap_records = []

names = list(cohort_id_sets.keys())

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a = names[i]
        b = names[j]

        overlap = cohort_id_sets[a] & cohort_id_sets[b]

        overlap_records.append({
            "cohort_a": a,
            "cohort_b": b,
            "overlap_count": len(overlap),
            "overlapping_ids": ";".join(sorted(overlap))
        })

overlap_df = pd.DataFrame(overlap_records)

overlap_df.to_csv(
    OUT / "script70_cross_cohort_patient_overlap.csv",
    index=False
)


# ---------------------------------------------------------
# SCRIPT 53 OUTPUT INVENTORY
# ---------------------------------------------------------

csv_files = sorted(SCRIPT53_DIR.glob("*.csv"))

inventory_records = []

for path in csv_files:
    try:
        sample = pd.read_csv(
            path,
            nrows=5,
            low_memory=False
        )

        columns = list(sample.columns)

        inventory_records.append({
            "file": path.name,
            "columns": ";".join(map(str, columns)),
            "contains_patient_id": (
                find_column(
                    sample,
                    ["patient_id", "case_id", "subject_id",
                     "patient", "case"]
                ) is not None
            ),
            "contains_fold": (
                find_column(
                    sample,
                    ["fold", "fold_id", "cv_fold"]
                ) is not None
            ),
            "contains_split": (
                find_column(
                    sample,
                    ["split", "partition", "set"]
                ) is not None
            ),
            "read_status": "PASS"
        })

    except Exception as exc:
        inventory_records.append({
            "file": path.name,
            "columns": "",
            "contains_patient_id": False,
            "contains_fold": False,
            "contains_split": False,
            "read_status": f"ERROR: {exc}"
        })

inventory_df = pd.DataFrame(inventory_records)

inventory_df.to_csv(
    OUT / "script70_script53_output_inventory.csv",
    index=False
)


# ---------------------------------------------------------
# DISCOVER FOLD ASSIGNMENT CSV
# ---------------------------------------------------------

fold_candidates = []

for path in csv_files:
    try:
        sample = pd.read_csv(
            path,
            nrows=10,
            low_memory=False
        )

        candidate_id = find_column(
            sample,
            ["patient_id", "case_id", "subject_id", "patient", "case"]
        )

        candidate_fold = find_column(
            sample,
            ["fold", "fold_id", "cv_fold"]
        )

        if candidate_id and candidate_fold:
            fold_candidates.append(path)

    except Exception:
        pass


fold_audit = {
    "candidate_files": [p.name for p in fold_candidates],
    "audited_file": None,
    "rows": None,
    "unique_patients": None,
    "fold_counts": None,
    "patient_fold_assignment_issues": None,
    "patients_tested_once": None,
    "status": "NOT_AUDITED"
}

if len(fold_candidates) == 1:

    fold_path = fold_candidates[0]
    fold_df = read_csv(fold_path)

    fold_id_col = find_column(
        fold_df,
        ["patient_id", "case_id", "subject_id", "patient", "case"]
    )

    fold_col = find_column(
        fold_df,
        ["fold", "fold_id", "cv_fold"]
    )

    fold_audit["audited_file"] = fold_path.name
    fold_audit["rows"] = len(fold_df)
    fold_audit["unique_patients"] = int(
        fold_df[fold_id_col].nunique()
    )

    fold_audit["fold_counts"] = {
        str(k): int(v)
        for k, v in fold_df[fold_col]
        .value_counts(dropna=False).items()
    }

    assignments_per_patient = (
        fold_df.groupby(fold_id_col)[fold_col]
        .nunique()
    )

    duplicate_assignment_rows = int(
        fold_df.duplicated(
            subset=[fold_id_col, fold_col]
        ).sum()
    )

    fold_audit["patient_fold_assignment_issues"] = int(
        (assignments_per_patient > 1).sum()
    )

    fold_audit["duplicate_patient_fold_rows"] = (
        duplicate_assignment_rows
    )

    # If there is a role column, identify test assignments.
    role_col = find_column(
        fold_df,
        ["role", "partition", "split", "subset"]
    )

    if role_col is not None:
        test_mask = (
            fold_df[role_col].astype(str).str.lower()
            .str.contains("test", na=False)
        )

        test_counts = (
            fold_df.loc[test_mask]
            .groupby(fold_id_col).size()
        )

        fold_audit["test_rows"] = int(test_mask.sum())
        fold_audit["patients_tested_once"] = int(
            (test_counts == 1).sum()
        )
        fold_audit["patients_tested_more_than_once"] = int(
            (test_counts > 1).sum()
        )

    fold_audit["status"] = "AUDITED"

elif len(fold_candidates) > 1:
    fold_audit["status"] = "MULTIPLE_CANDIDATES_REVIEW_REQUIRED"


# ---------------------------------------------------------
# EVALUATION METRIC VALIDITY
# ---------------------------------------------------------

metric_guidance = {
    "primary_cohort": {
        "sensitivity": "Computable if positive cases are evaluated.",
        "specificity": "Computable if negative cases are evaluated.",
        "f1_score": "Computable if both classes are represented.",
        "roc_auc": "Computable if both classes are represented.",
        "pr_auc": "Computable if both classes are represented.",
        "brier_score": "Computable with binary outcomes and probabilities.",
        "ece": "Computable with binary outcomes and probabilities.",
        "selective_risk": "Computable with patient-level predictions and outcomes.",
        "coverage": "Computable from the acceptance/abstention rule."
    },
    "external_msd_positive_only": {
        "sensitivity": "Potentially estimable for the defined positive cohort.",
        "specificity": "NOT estimable: no external negative cases.",
        "roc_auc": "NOT estimable as a binary discrimination metric without negatives.",
        "pr_auc": "Not a valid balanced external discrimination assessment.",
        "brier_score": "Possible only if labels and predicted probabilities are valid and comparable.",
        "ece": "Possible to calculate, but positive-only calibration is incomplete and prevalence-dependent.",
        "selective_risk": "Positive-case error or miss rate can be examined with careful definition.",
        "coverage": "Can be reported for positive cases, clearly labelled as positive-only coverage."
    }
}


# ---------------------------------------------------------
# AUDIT CHECKS
# ---------------------------------------------------------

checks = []

def add_check(name, condition, detail):
    checks.append({
        "check": name,
        "status": "PASS" if condition else "REVIEW",
        "detail": detail
    })


add_check(
    "Expected total cohort size",
    total_rows == 171,
    f"Observed {total_rows}; expected 171."
)

add_check(
    "Unique patient IDs",
    unique_ids == total_rows,
    f"Rows={total_rows}; unique IDs={unique_ids}."
)

add_check(
    "No missing patient IDs",
    missing_ids == 0,
    f"Missing/blank IDs: {missing_ids}."
)

add_check(
    "No missing labels",
    missing_labels == 0,
    f"Missing/non-numeric labels: {missing_labels}."
)

add_check(
    "Primary cohort size",
    len(primary) == 122,
    f"Observed {len(primary)}; expected 122."
)

add_check(
    "External cohort size",
    len(external) == 49,
    f"Observed {len(external)}; expected 49."
)

add_check(
    "No cross-cohort patient overlap",
    all(
        item["overlap_count"] == 0
        for item in overlap_records
    ),
    "Pairwise ID overlap checked across named cohorts."
)

add_check(
    "Fold assignment candidate identified",
    len(fold_candidates) == 1,
    f"Candidate files: {[p.name for p in fold_candidates]}"
)


checks_df = pd.DataFrame(checks)

checks_df.to_csv(
    OUT / "script70_audit_checks.csv",
    index=False
)


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

summary = {
    "script": 70,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "manifest": str(MANIFEST),
    "manifest_rows": total_rows,
    "unique_patient_ids": unique_ids,
    "duplicate_patient_ids": duplicate_ids,
    "missing_patient_ids": missing_ids,
    "missing_labels": missing_labels,
    "cohort_counts": cohort_counts,
    "label_counts": {
        str(k): int(v)
        for k, v in label_counts.items()
    },
    "cohort_summary": cohort_summary,
    "primary_cases": len(primary),
    "external_cases": len(external),
    "primary_label_distribution": {
        str(k): int(v)
        for k, v in primary["_label_numeric"]
        .value_counts(dropna=False).items()
    },
    "external_label_distribution": {
        str(k): int(v)
        for k, v in external["_label_numeric"]
        .value_counts(dropna=False).items()
    },
    "source_label_confounding": source_label_audit,
    "cross_cohort_overlap": overlap_records,
    "fold_audit": fold_audit,
    "metric_guidance": metric_guidance,
    "checks": checks
}

with open(
    OUT / "script70_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, default=json_safe)


# ---------------------------------------------------------
# HUMAN-READABLE REPORT
# ---------------------------------------------------------

lines = [
    "SCRIPT 70 - COHORT INDEPENDENCE & EVALUATION READINESS",
    "=" * 72,
    f"Generated: {summary['generated_at']}",
    "",
    "1. MANIFEST",
    "-" * 72,
    f"Rows: {total_rows}",
    f"Unique patient IDs: {unique_ids}",
    f"Duplicate patient IDs: {duplicate_ids}",
    f"Missing IDs: {missing_ids}",
    f"Missing labels: {missing_labels}",
    "",
    "2. COHORT COUNTS",
    "-" * 72,
]

for name, count in cohort_counts.items():
    lines.append(f"{name}: {count}")

lines += [
    "",
    "3. LABEL COUNTS",
    "-" * 72,
]

for name, count in label_counts.items():
    lines.append(f"{name}: {count}")

lines += [
    "",
    "4. PRIMARY AND EXTERNAL GROUPS",
    "-" * 72,
    f"Primary cohort cases: {len(primary)}",
    f"External cohort cases: {len(external)}",
    "",
    "5. SOURCE-LABEL CROSS-TABULATION",
    "-" * 72,
    source_label_table.to_string(),
    "",
    "6. CROSS-COHORT PATIENT OVERLAP",
    "-" * 72,
]

for item in overlap_records:
    lines.append(
        f"{item['cohort_a']} vs {item['cohort_b']}: "
        f"{item['overlap_count']} overlapping IDs"
    )

lines += [
    "",
    "7. FOLD AUDIT",
    "-" * 72,
    json.dumps(fold_audit, indent=2),
    "",
    "8. EVALUATION METRIC LIMITATIONS",
    "-" * 72,
    "External MSD is positive-only.",
    "External specificity cannot be estimated.",
    "External binary ROC-AUC cannot be estimated.",
    "Positive-only external calibration must be interpreted cautiously.",
    "",
    "9. AUDIT CHECKS",
    "-" * 72,
]

for item in checks:
    lines.append(
        f"{item['status']}: {item['check']} - {item['detail']}"
    )

lines += [
    "",
    "10. SCIENTIFIC LIMITATIONS",
    "-" * 72,
    "The primary positive cohort is CPTAC-PDA.",
    "The primary negative cohort is TCIA-Pancreas-CT.",
    "Source and label are therefore confounded in the primary cohort.",
    "Patient-level splitting does not remove source-label confounding.",
    "MSD positive-only evaluation cannot establish external specificity.",
    "No patient was excluded or modified by this audit.",
]

save_report(lines)

print("\n" + "\n".join(lines))
print("\nOutput directory:")
print(OUT)

review_count = int(
    (checks_df["status"] == "REVIEW").sum()
)

if review_count == 0:
    print("\nSCRIPT 70 COMPLETED - STRUCTURAL CHECKS PASS")
else:
    print(
        f"\nSCRIPT 70 COMPLETED - "
        f"{review_count} CHECK(S) REQUIRE REVIEW"
    )
