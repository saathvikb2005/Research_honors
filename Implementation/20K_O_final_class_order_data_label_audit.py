
from pathlib import Path
import json
import re
import traceback

import numpy as np
import pandas as pd


# ============================================================
# STEP 20K-O
# FINAL CLASS-ORDER AND DATA-LABEL AUDIT
#
# READ-ONLY:
# - Does not modify source code
# - Does not modify patient bags
# - Does not load or modify checkpoints
# - Does not start training
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

BAG_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step06_primary_cohort_v2"
    / "patient_bags"
)

ARCHITECTURE_FILE = ROOT / "20A_ecd_mil_resnet18.py"
TRAINING_FILE = ROOT / "20H_train_ecd_mil_v2_optimized.py"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20k_o_final_class_order_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_PATIENTS = 122

EXPECTED_COHORT_LABELS = {
    "CPTAC-PDA": 1,
    "TCIA-Pancreas-CT": 0,
}

EXPECTED_COHORT_COUNTS = {
    "CPTAC-PDA": 42,
    "TCIA-Pancreas-CT": 80,
}


# ============================================================
# HELPERS
# ============================================================

def print_section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def inspect_source(path, source_name):
    if not path.is_file():
        raise FileNotFoundError(
            f"{source_name} not found: {path}"
        )

    source = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = source.splitlines()

    checks = []

    def add_check(name, passed, evidence):
        checks.append({
            "source": source_name,
            "check": name,
            "status": "FOUND" if passed else "NOT_FOUND",
            "evidence": evidence,
        })

    # Evidence channel interpretation
    add_check(
        "evidence channel 0 assigned positive",
        "evidence_positive = evidence[:, 0]" in source,
        "evidence_positive = evidence[:, 0]",
    )

    add_check(
        "evidence channel 1 assigned negative",
        "evidence_negative = evidence[:, 1]" in source,
        "evidence_negative = evidence[:, 1]",
    )

    # Alpha construction
    alpha_pattern = re.compile(
        r"alpha\s*=\s*torch\.stack\s*\(\s*\["
        r"\s*1\.0\s*\+\s*patient_positive\s*,"
        r"\s*1\.0\s*\+\s*patient_negative",
        re.MULTILINE,
    )

    reversed_alpha_pattern = re.compile(
        r"alpha\s*=\s*torch\.stack\s*\(\s*\["
        r"\s*1\.0\s*\+\s*patient_negative\s*,"
        r"\s*1\.0\s*\+\s*patient_positive",
        re.MULTILINE,
    )

    add_check(
        "alpha order is [positive, negative]",
        bool(alpha_pattern.search(source)),
        "alpha = [1 + patient_positive, 1 + patient_negative]",
    )

    add_check(
        "alpha order is [negative, positive]",
        bool(reversed_alpha_pattern.search(source)),
        "alpha = [1 + patient_negative, 1 + patient_positive]",
    )

    # Label encoding
    add_check(
        "one-hot label encoding",
        "F.one_hot" in source,
        "F.one_hot usage detected",
    )

    # Probability interpretation
    add_check(
        "probability index 1 used as positive",
        "probability[1].item()" in source,
        "probability[1].item() usage detected",
    )

    # Alpha export naming
    add_check(
        "alpha index 0 exported as negative",
        '"alpha_negative"' in source
        and re.search(
            r'"alpha_negative"\s*:\s*float\s*\(\s*alpha\[0\]',
            source,
        ) is not None,
        "alpha_negative = alpha[0]",
    )

    add_check(
        "alpha index 1 exported as positive",
        '"alpha_positive"' in source
        and re.search(
            r'"alpha_positive"\s*:\s*float\s*\(\s*alpha\[1\]',
            source,
        ) is not None,
        "alpha_positive = alpha[1]",
    )

    return source, checks, lines


# ============================================================
# 1. VERIFY INPUT PATHS
# ============================================================

print_section("STEP 20K-O — INPUT VALIDATION")

for path in [
    BAG_DIR,
    ARCHITECTURE_FILE,
    TRAINING_FILE,
]:
    print(
        f"{'FOUND' if path.exists() else 'MISSING'} : {path}"
    )

if not BAG_DIR.is_dir():
    raise FileNotFoundError(
        f"Patient bag directory not found: {BAG_DIR}"
    )


# ============================================================
# 2. AUDIT ACTUAL PATIENT BAG LABELS
# ============================================================

print_section("PATIENT BAG LABEL AUDIT")

bag_files = sorted(BAG_DIR.rglob("*.npz"))

print("NPZ files discovered:", len(bag_files))

records = []
errors = []

required_keys = {
    "images",
    "label",
    "patient_id",
    "cohort",
}

for path in bag_files:

    try:
        with np.load(
            path,
            allow_pickle=False,
        ) as data:

            missing = required_keys - set(data.files)

            if missing:
                errors.append({
                    "file": str(path),
                    "error": f"Missing keys: {sorted(missing)}",
                })
                continue

            patient_id = str(
                np.asarray(data["patient_id"]).item()
            )

            cohort = str(
                np.asarray(data["cohort"]).item()
            )

            label = int(
                np.asarray(data["label"]).item()
            )

            image_shape = tuple(data["images"].shape)

            records.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "label": label,
                "image_count": image_shape[0],
                "image_shape": str(image_shape),
                "file_path": str(path),
            })

    except Exception as exc:
        errors.append({
            "file": str(path),
            "error": repr(exc),
        })


bags_df = pd.DataFrame(records)

if bags_df.empty:
    raise RuntimeError(
        "No valid patient bags could be read."
    )

bags_df.to_csv(
    OUTPUT_DIR / "patient_bag_label_inventory.csv",
    index=False,
)

print("\nValid patient bags:", len(bags_df))
print("Unique patient IDs:", bags_df["patient_id"].nunique())
print("Read errors:", len(errors))

print("\nCOHORT COUNTS")
print(
    bags_df["cohort"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nLABEL COUNTS")
print(
    bags_df["label"]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

print("\nCOHORT × LABEL TABLE")
cohort_label_table = pd.crosstab(
    bags_df["cohort"],
    bags_df["label"],
)

print(cohort_label_table.to_string())

cohort_label_table.to_csv(
    OUTPUT_DIR / "cohort_label_contingency.csv"
)


# ============================================================
# 3. CHECK PATIENT AND LABEL INTEGRITY
# ============================================================

print_section("PATIENT AND LABEL INTEGRITY")

duplicate_patients = bags_df[
    bags_df["patient_id"].duplicated(keep=False)
]

invalid_labels = bags_df[
    ~bags_df["label"].isin([0, 1])
]

unknown_cohorts = bags_df[
    ~bags_df["cohort"].isin(
        EXPECTED_COHORT_LABELS.keys()
    )
]

cohort_checks = []

for cohort, expected_label in EXPECTED_COHORT_LABELS.items():

    subset = bags_df[
        bags_df["cohort"] == cohort
    ]

    actual_labels = sorted(
        subset["label"].unique().tolist()
    )

    actual_count = len(subset)

    cohort_checks.append({
        "cohort": cohort,
        "expected_count": EXPECTED_COHORT_COUNTS[cohort],
        "actual_count": actual_count,
        "expected_label": expected_label,
        "actual_labels": str(actual_labels),
        "count_status": (
            "PASS"
            if actual_count == EXPECTED_COHORT_COUNTS[cohort]
            else "FAIL"
        ),
        "label_status": (
            "PASS"
            if actual_labels == [expected_label]
            else "FAIL"
        ),
    })

cohort_checks_df = pd.DataFrame(cohort_checks)

print(cohort_checks_df.to_string(index=False))

print("\nDuplicate patient records:", len(duplicate_patients))
print("Invalid label records:", len(invalid_labels))
print("Unknown cohort records:", len(unknown_cohorts))

cohort_checks_df.to_csv(
    OUTPUT_DIR / "cohort_label_validation.csv",
    index=False,
)

if len(duplicate_patients):
    duplicate_patients.to_csv(
        OUTPUT_DIR / "duplicate_patient_records.csv",
        index=False,
    )

if len(invalid_labels):
    invalid_labels.to_csv(
        OUTPUT_DIR / "invalid_label_records.csv",
        index=False,
    )

if errors:
    pd.DataFrame(errors).to_csv(
        OUTPUT_DIR / "bag_read_errors.csv",
        index=False,
    )


# ============================================================
# 4. INSPECT MODEL ARCHITECTURE AND TRAINING SOURCE
# ============================================================

print_section("SOURCE-LEVEL CLASS ORDER INSPECTION")

architecture_source, architecture_checks, architecture_lines = (
    inspect_source(
        ARCHITECTURE_FILE,
        "20A architecture",
    )
)

training_source, training_checks, training_lines = (
    inspect_source(
        TRAINING_FILE,
        "20H training",
    )
)

source_checks = (
    architecture_checks + training_checks
)

source_checks_df = pd.DataFrame(source_checks)

print(
    source_checks_df[
        ["source", "check", "status"]
    ].to_string(index=False)
)

source_checks_df.to_csv(
    OUTPUT_DIR / "source_class_order_checks.csv",
    index=False,
)


# ============================================================
# 5. EXTRACT RELEVANT SOURCE CODE
# ============================================================

print_section("RELEVANT SOURCE CODE EXCERPTS")

patterns = [
    "evidence_positive",
    "evidence_negative",
    "alpha = torch.stack",
    "F.one_hot",
    "probability[1]",
    "alpha_negative",
    "alpha_positive",
    "def evidential_loss",
    "def forward_stable",
]

excerpt_lines = []

for source_name, source_lines in [
    ("20A ARCHITECTURE", architecture_lines),
    ("20H TRAINING", training_lines),
]:

    excerpt_lines.append("\n" + "=" * 78)
    excerpt_lines.append(source_name)
    excerpt_lines.append("=" * 78)

    matched = set()

    for index, line in enumerate(source_lines):

        if any(pattern in line for pattern in patterns):

            start = max(0, index - 4)
            end = min(len(source_lines), index + 8)

            for line_index in range(start, end):
                matched.add(line_index)

    previous = -2

    for index in sorted(matched):

        if index > previous + 1:
            excerpt_lines.append("")

        excerpt_lines.append(
            f"{index + 1:05d}: {source_lines[index]}"
        )

        previous = index

excerpt_path = (
    OUTPUT_DIR / "relevant_source_excerpts.txt"
)

excerpt_path.write_text(
    "\n".join(excerpt_lines),
    encoding="utf-8",
)


# ============================================================
# 6. FINAL AUDIT STATUS
# ============================================================

print_section("FINAL AUDIT SUMMARY")

patient_count_ok = (
    len(bags_df) == EXPECTED_PATIENTS
    and bags_df["patient_id"].nunique() == EXPECTED_PATIENTS
)

cohort_counts_ok = all(
    cohort_checks_df["count_status"] == "PASS"
)

cohort_labels_ok = all(
    cohort_checks_df["label_status"] == "PASS"
)

patient_integrity_ok = (
    len(duplicate_patients) == 0
    and len(invalid_labels) == 0
    and len(unknown_cohorts) == 0
    and len(errors) == 0
)

source_findings = []

for row in source_checks:
    if row["status"] == "FOUND":
        source_findings.append(
            f'{row["source"]}: {row["check"]}'
        )

summary = {
    "step": "20K-O",
    "read_only": True,
    "training_started": False,
    "checkpoint_loaded": False,
    "checkpoint_modified": False,
    "valid_bag_records": len(bags_df),
    "unique_patients": int(
        bags_df["patient_id"].nunique()
    ),
    "patient_count_check": patient_count_ok,
    "cohort_counts_check": cohort_counts_ok,
    "cohort_label_mapping_check": cohort_labels_ok,
    "patient_integrity_check": patient_integrity_ok,
    "bag_read_errors": len(errors),
    "source_findings": source_findings,
    "output_directory": str(OUTPUT_DIR),
}

all_data_checks_pass = all([
    patient_count_ok,
    cohort_counts_ok,
    cohort_labels_ok,
    patient_integrity_ok,
])

summary["data_audit_status"] = (
    "PASS"
    if all_data_checks_pass
    else "REVIEW_REQUIRED"
)

summary_path = (
    OUTPUT_DIR / "step20k_o_final_summary.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=4,
    ),
    encoding="utf-8",
)

print(json.dumps(summary, indent=4))

print_section("STEP 20K-O COMPLETED")

print("Output directory:")
print(OUTPUT_DIR)

print("\nImportant:")
print(
    "This is a read-only audit. No source code, "
    "patient bags, checkpoints, or training results were modified."
)
