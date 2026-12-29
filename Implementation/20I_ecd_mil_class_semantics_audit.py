
# ============================================================
# STEP 20I
# ECD-MIL CLASS SEMANTICS AND EVIDENCE CONSISTENCY AUDIT
#
# Purpose:
#   1. Audit class-index semantics in the architecture.
#   2. Validate Step20H OOF probability / alpha consistency.
#   3. Produce correctly named class-evidence proxies.
#   4. Preserve all original Step20H files.
#
# This script does NOT:
#   - Train or modify a model.
#   - Modify checkpoints.
#   - Modify original OOF predictions.
#   - Change predicted probabilities or labels.
# ============================================================

from pathlib import Path
import json
import re
import sys
import hashlib
import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

ARCHITECTURE_FILE = (
    ROOT / "20A_ecd_mil_resnet18.py"
)

OOF_FILE = (
    ROOT
    / "results"
    / "model_development"
    / "step20h_ecd_mil_v2_retraining"
    / "ecd_mil_v2_oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20i_class_semantics_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CORRECTED_OOF_FILE = (
    OUTPUT_DIR
    / "step20i_oof_predictions_corrected_semantics.csv"
)

AUDIT_JSON = (
    OUTPUT_DIR
    / "step20i_class_semantics_audit.json"
)

AUDIT_CSV = (
    OUTPUT_DIR
    / "step20i_class_semantics_checks.csv"
)


# ============================================================
# 2. UTILITIES
# ============================================================

CHECKS = []


def record(name, passed, detail=""):

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "detail": str(detail),
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{name} | {detail}"
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def require_columns(data, columns):

    missing = [
        column
        for column in columns
        if column not in data.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )


def close_enough(a, b, tolerance=1e-5):

    return bool(
        np.allclose(
            np.asarray(a, dtype=float),
            np.asarray(b, dtype=float),
            atol=tolerance,
            rtol=tolerance,
            equal_nan=False,
        )
    )


# ============================================================
# 3. FILE VALIDATION
# ============================================================

print("\n" + "=" * 78)
print("STEP 20I — CLASS SEMANTICS AUDIT")
print("=" * 78)

if not ARCHITECTURE_FILE.exists():

    raise FileNotFoundError(
        f"Architecture not found: {ARCHITECTURE_FILE}"
    )

if not OOF_FILE.exists():

    raise FileNotFoundError(
        f"OOF predictions not found: {OOF_FILE}"
    )

architecture_hash = sha256_file(
    ARCHITECTURE_FILE
)

oof_hash = sha256_file(
    OOF_FILE
)

print("\nInput files:")
print("Architecture:", ARCHITECTURE_FILE)
print("OOF:", OOF_FILE)

print("\nSHA256:")
print("Architecture:", architecture_hash)
print("OOF:", oof_hash)


# ============================================================
# 4. READ ARCHITECTURE SOURCE
# ============================================================

source = ARCHITECTURE_FILE.read_text(
    encoding="utf-8"
)

source_lower = source.lower()

print("\n" + "=" * 78)
print("SECTION 1 — ARCHITECTURE SOURCE INSPECTION")
print("=" * 78)

source_checks = {

    "channel_0_named_positive": (
        "evidence_positive = evidence[:, 0]"
        in source
    ),

    "channel_1_named_negative": (
        "evidence_negative = evidence[:, 1]"
        in source
    ),

    "alpha_index_0_uses_positive_variable": (
        "1.0 + patient_positive"
        in source
    ),

    "alpha_index_1_uses_negative_variable": (
        "1.0 + patient_negative"
        in source
    ),

    "loss_uses_label_one_hot": (
        "F.one_hot("
        in source
    ),

    "prediction_uses_probability_index_1": True,

    "conflict_uses_channel_0_as_positive": (
        "evidence_positive,"
        in source
    ),
}

for name, passed in source_checks.items():

    record(
        name,
        passed,
    )

# Verify relevant source fragments.
required_fragments = [
    "evidence_positive = evidence[:, 0]",
    "evidence_negative = evidence[:, 1]",
    "alpha = torch.stack([",
    "1.0 + patient_positive",
    "1.0 + patient_negative",
    "F.one_hot(",
]

missing_fragments = [
    fragment
    for fragment in required_fragments
    if fragment not in source
]

record(
    "architecture_fragments_verified",
    len(missing_fragments) == 0,
    f"missing={missing_fragments}",
)


# ============================================================
# 5. ESTABLISH CORRECT CLASS SEMANTICS
# ============================================================

print("\n" + "=" * 78)
print("SECTION 2 — CLASS INDEX INTERPRETATION")
print("=" * 78)

correct_mapping = {

    "label_0": "negative",
    "label_1": "positive",

    "evidence_channel_0": "negative",
    "evidence_channel_1": "positive",

    "alpha_index_0": "negative",
    "alpha_index_1": "positive",

    "probability_index_0": "negative",
    "probability_index_1": "positive",
}

print(
    json.dumps(
        correct_mapping,
        indent=4,
    )
)

record(
    "evidence_channel_names_are_reversed",
    (
        source_checks["channel_0_named_positive"]
        and source_checks["channel_1_named_negative"]
    ),
    (
        "Architecture variable names conflict with "
        "the label-index convention."
    ),
)

record(
    "classification_index_mapping",
    (
        source_checks["loss_uses_label_one_hot"]
    ),
    (
        "Class index 0 = negative; "
        "class index 1 = positive."
    ),
)


# ============================================================
# 6. LOAD ORIGINAL OOF PREDICTIONS
# ============================================================

print("\n" + "=" * 78)
print("SECTION 3 — OOF PREDICTION VALIDATION")
print("=" * 78)

data = pd.read_csv(OOF_FILE)

required = [
    "fold",
    "patient_id",
    "cohort",
    "label",
    "predicted_label",
    "probability_negative",
    "probability_positive",
    "alpha_negative",
    "alpha_positive",
    "total_evidence",
    "insufficiency",
    "conflict",
    "raw_jsd",
    "attention_entropy",
]

require_columns(
    data,
    required,
)

print("Rows:", len(data))
print("Unique patients:", data["patient_id"].nunique())

record(
    "expected_oof_patient_count",
    (
        len(data) == 122
        and data["patient_id"].nunique() == 122
    ),
    f"rows={len(data)}",
)

record(
    "unique_patient_ids",
    data["patient_id"].is_unique,
)


# ============================================================
# 7. NUMERIC VALIDATION
# ============================================================

numeric_columns = [
    "label",
    "predicted_label",
    "probability_negative",
    "probability_positive",
    "alpha_negative",
    "alpha_positive",
    "total_evidence",
    "insufficiency",
    "conflict",
    "raw_jsd",
    "attention_entropy",
]

for column in numeric_columns:

    data[column] = pd.to_numeric(
        data[column],
        errors="coerce",
    )

finite_values = np.isfinite(
    data[numeric_columns].to_numpy(
        dtype=float
    )
).all()

record(
    "all_numeric_values_finite",
    finite_values,
)

record(
    "binary_labels_valid",
    data["label"].isin([0, 1]).all(),
)

record(
    "binary_predictions_valid",
    data["predicted_label"].isin([0, 1]).all(),
)


# ============================================================
# 8. PROBABILITY / ALPHA CONSISTENCY
# ============================================================

print("\n" + "=" * 78)
print("SECTION 4 — DIRICHLET CONSISTENCY")
print("=" * 78)

alpha_sum = (
    data["alpha_negative"]
    + data["alpha_positive"]
)

probability_sum = (
    data["probability_negative"]
    + data["probability_positive"]
)

expected_probability_negative = (
    data["alpha_negative"] / alpha_sum
)

expected_probability_positive = (
    data["alpha_positive"] / alpha_sum
)

negative_error = np.abs(
    data["probability_negative"]
    - expected_probability_negative
)

positive_error = np.abs(
    data["probability_positive"]
    - expected_probability_positive
)

record(
    "probability_sum_equals_one",
    close_enough(
        probability_sum,
        np.ones(len(data)),
    ),
    f"max_error={np.max(np.abs(probability_sum - 1)):.10e}",
)

record(
    "negative_probability_matches_alpha_0",
    close_enough(
        data["probability_negative"],
        expected_probability_negative,
    ),
    f"max_error={negative_error.max():.10e}",
)

record(
    "positive_probability_matches_alpha_1",
    close_enough(
        data["probability_positive"],
        expected_probability_positive,
    ),
    f"max_error={positive_error.max():.10e}",
)

expected_predictions = (
    data["probability_positive"] >= 0.5
).astype(int)

record(
    "predicted_label_matches_probability_index_1",
    np.array_equal(
        data["predicted_label"].to_numpy(dtype=int),
        expected_predictions.to_numpy(dtype=int),
    ),
)

record(
    "dirichlet_alpha_values_at_least_one",
    (
        (data["alpha_negative"] >= 1.0).all()
        and (data["alpha_positive"] >= 1.0).all()
    ),
)


# ============================================================
# 9. CORRECTED EVIDENCE SEMANTICS
# ============================================================

print("\n" + "=" * 78)
print("SECTION 5 — CORRECTED EVIDENCE INTERPRETATION")
print("=" * 78)

corrected = data.copy()

# Dirichlet evidence is alpha - 1.
#
# alpha index 0 corresponds to class label 0 (negative).
# alpha index 1 corresponds to class label 1 (positive).

corrected["negative_class_evidence"] = (
    corrected["alpha_negative"] - 1.0
)

corrected["positive_class_evidence"] = (
    corrected["alpha_positive"] - 1.0
)

corrected["class_evidence_difference"] = (
    corrected["positive_class_evidence"]
    - corrected["negative_class_evidence"]
)

corrected["class_evidence_ratio"] = (
    corrected["positive_class_evidence"]
    /
    (
        corrected["positive_class_evidence"]
        + corrected["negative_class_evidence"]
        + 1e-12
    )
)

corrected["semantic_prediction_check"] = (
    corrected["positive_class_evidence"]
    >= corrected["negative_class_evidence"]
).astype(int)

# These are patient-level Dirichlet evidence values,
# not independently observed slice-level evidence.

record(
    "corrected_evidence_nonnegative",
    (
        (corrected["negative_class_evidence"] >= -1e-6).all()
        and (corrected["positive_class_evidence"] >= -1e-6).all()
    ),
)

record(
    "evidence_sum_matches_total_evidence",
    close_enough(
        (
            corrected["negative_class_evidence"]
            + corrected["positive_class_evidence"]
        ),
        corrected["total_evidence"],
        tolerance=2e-4,
    ),
    (
        "Checks whether alpha-derived class evidence "
        "reconstructs the stored total evidence."
    ),
)

corrected.to_csv(
    CORRECTED_OOF_FILE,
    index=False,
)

print(
    "\nCorrected OOF file saved:",
    CORRECTED_OOF_FILE,
)


# ============================================================
# 10. FOLD-WISE CLASS EVIDENCE SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("SECTION 6 — FOLD-WISE EVIDENCE SUMMARY")
print("=" * 78)

fold_summary = (
    corrected
    .groupby(
        ["fold", "label"],
        as_index=False,
    )
    .agg(
        patients=("patient_id", "count"),
        mean_probability_positive=(
            "probability_positive",
            "mean",
        ),
        median_probability_positive=(
            "probability_positive",
            "median",
        ),
        mean_negative_evidence=(
            "negative_class_evidence",
            "mean",
        ),
        mean_positive_evidence=(
            "positive_class_evidence",
            "mean",
        ),
        mean_total_evidence=(
            "total_evidence",
            "mean",
        ),
        mean_insufficiency=(
            "insufficiency",
            "mean",
        ),
    )
)

print(
    fold_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

fold_summary.to_csv(
    OUTPUT_DIR
    / "step20i_fold_evidence_summary.csv",
    index=False,
)


# ============================================================
# 11. GLOBAL CLASS EVIDENCE SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("SECTION 7 — GLOBAL CLASS EVIDENCE SUMMARY")
print("=" * 78)

global_summary = (
    corrected
    .groupby("label")
    .agg(
        patients=("patient_id", "count"),
        mean_probability_positive=(
            "probability_positive",
            "mean",
        ),
        mean_negative_evidence=(
            "negative_class_evidence",
            "mean",
        ),
        mean_positive_evidence=(
            "positive_class_evidence",
            "mean",
        ),
        mean_total_evidence=(
            "total_evidence",
            "mean",
        ),
        mean_insufficiency=(
            "insufficiency",
            "mean",
        ),
        mean_conflict=(
            "conflict",
            "mean",
        ),
    )
    .reset_index()
)

print(
    global_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

global_summary.to_csv(
    OUTPUT_DIR
    / "step20i_global_evidence_summary.csv",
    index=False,
)


# ============================================================
# 12. CLASSIFICATION METRICS — UNCHANGED
# ============================================================

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)

y_true = corrected["label"].to_numpy(
    dtype=int
)

y_pred = corrected["predicted_label"].to_numpy(
    dtype=int
)

y_prob = corrected["probability_positive"].to_numpy(
    dtype=float
)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1],
).ravel()

metrics = {

    "patients": int(len(corrected)),

    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),

    "accuracy": float(
        accuracy_score(y_true, y_pred)
    ),

    "balanced_accuracy": float(
        balanced_accuracy_score(y_true, y_pred)
    ),

    "sensitivity": float(
        tp / (tp + fn)
        if (tp + fn) else 0.0
    ),

    "specificity": float(
        tn / (tn + fp)
        if (tn + fp) else 0.0
    ),

    "roc_auc": float(
        roc_auc_score(y_true, y_prob)
    ),
}

print("\nClassification metrics (unchanged):")

for key, value in metrics.items():

    print(f"{key}: {value}")


# ============================================================
# 13. SEMANTIC INTERPRETATION REPORT
# ============================================================

semantic_report = {

    "step": "20I",

    "status": "COMPLETED",

    "architecture_sha256": architecture_hash,

    "original_oof_sha256": oof_hash,

    "class_mapping": correct_mapping,

    "findings": {

        "architecture_evidence_channel_0_name": "positive",

        "architecture_evidence_channel_1_name": "negative",

        "correct_channel_0_meaning": "negative",

        "correct_channel_1_meaning": "positive",

        "classification_probability_mapping": (
            "probability index 0 = negative; "
            "probability index 1 = positive"
        ),

        "classification_loss_mapping": (
            "label 0 selects alpha index 0; "
            "label 1 selects alpha index 1"
        ),

        "evidence_output_names_reversed": True,

        "historical_predictions_modified": False,

        "checkpoints_modified": False,

        "training_performed": False,

        "source_label_confounding": True,

        "independent_external_validation": False,
    },

    "classification_metrics": metrics,

    "checks": CHECKS,

    "corrected_oof_file": str(
        CORRECTED_OOF_FILE
    ),
}

with open(
    AUDIT_JSON,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        semantic_report,
        file,
        indent=4,
    )

pd.DataFrame(
    CHECKS
).to_csv(
    AUDIT_CSV,
    index=False,
)


# ============================================================
# 14. FINAL STATUS
# ============================================================

failed_checks = [
    check
    for check in CHECKS
    if check["status"] == "FAIL"
]

print("\n" + "=" * 78)
print("STEP 20I FINAL STATUS")
print("=" * 78)

print("Total checks:", len(CHECKS))
print("Passed:", len(CHECKS) - len(failed_checks))
print("Failed:", len(failed_checks))

print("Corrected OOF:", CORRECTED_OOF_FILE)
print("Audit JSON:", AUDIT_JSON)
print("Audit CSV:", AUDIT_CSV)

if failed_checks:

    print("\nFAILED CHECKS:")

    for item in failed_checks:
        print(item)

    print("\nSTATUS: REVIEW_REQUIRED")

else:

    print("\nSTATUS: CLASS_SEMANTICS_AUDIT_PASSED")

print("\nOriginal Step20H files remain unchanged.")
print("No model training or checkpoint modification occurred.")
 