
from pathlib import Path
import numpy as np
import pandas as pd
import json

# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

FOLDS_PATH = (
    ROOT / "results" / "cohort_phase" / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

NEW_DIR = (
    ROOT / "results" / "model_development"
    / "step18a_anatomical_bags"
)

OLD_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

REPORT_PATH = NEW_DIR / "step18a_patient_report.csv"

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step18b_anatomical_bag_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_CSV = OUTPUT_DIR / "step18b_patient_audit.csv"
SUMMARY_JSON = OUTPUT_DIR / "step18b_summary.json"

# ============================================================
# 2. LOAD SOURCE FILES
# ============================================================

print("=" * 75)
print("STEP 18B — COMPLETE ANATOMICAL BAG INTEGRITY AUDIT")
print("=" * 75)

manifest = pd.read_csv(MANIFEST_PATH)
folds = pd.read_csv(FOLDS_PATH)
report = pd.read_csv(REPORT_PATH)

primary = manifest[
    manifest["cohort"].isin([
        "CPTAC-PDA",
        "TCIA-Pancreas-CT"
    ])
].copy()

primary["patient_id"] = primary["patient_id"].astype(str)
folds["patient_id"] = folds["patient_id"].astype(str)
report["patient_id"] = report["patient_id"].astype(str)

print("Manifest patients:", len(primary))
print("Preserved fold patients:", folds["patient_id"].nunique())
print("Report rows:", len(report))

# ============================================================
# 3. GLOBAL STRUCTURAL CHECKS
# ============================================================

manifest_patients = set(primary["patient_id"])
fold_patients = set(folds["patient_id"])
report_patients = set(report["patient_id"])

checks = {}

checks["manifest_count"] = len(primary) == 122

checks["manifest_unique_ids"] = (
    primary["patient_id"].nunique() == 122
)

checks["fold_patient_count"] = (
    len(fold_patients) == 122
)

checks["fold_patient_set_matches_manifest"] = (
    fold_patients == manifest_patients
)

checks["report_count"] = len(report) == 122

checks["report_unique_ids"] = (
    report["patient_id"].nunique() == 122
)

checks["report_patient_set_matches_manifest"] = (
    report_patients == manifest_patients
)

checks["report_all_pass"] = (
    len(report) == 122
    and report["status"].isin(
        ["PASS", "PASS_EXISTING"]
    ).all()
)

# ============================================================
# 4. FOLD ASSIGNMENT STRUCTURE
# ============================================================

fold_counts = (
    folds.groupby("patient_id")
    .size()
)

checks["one_fold_assignment_per_patient"] = (
    len(fold_counts) == 122
    and (fold_counts == 5).all()
)

print("\nGlobal checks:")
for name, passed in checks.items():
    print(f"  {name}: {'PASS' if passed else 'FAIL'}")

# ============================================================
# 5. PATIENT-LEVEL AUDIT
# ============================================================

patient_results = []

for _, row in primary.iterrows():

    pid = str(row["patient_id"])
    label = int(row["label"])
    cohort = str(row["cohort"])

    new_path = NEW_DIR / f"{pid}_anatomical_bag.npz"
    old_path = OLD_DIR / f"{pid}_bag.npz"

    errors = []

    if not new_path.is_file():
        errors.append("Anatomical bag missing")

    if not old_path.is_file():
        errors.append("Model 1 bag missing")

    if errors:

        patient_results.append({
            "patient_id": pid,
            "cohort": cohort,
            "label": label,
            "status": "FAIL",
            "errors": "; ".join(errors)
        })

        continue

    try:

        # ----------------------------------------------------
        # Load anatomical bag
        # ----------------------------------------------------

        with np.load(new_path, allow_pickle=False) as new:

            images = new["images"]
            indices = new["slice_indices"]

            saved_id = str(new["patient_id"].item())
            saved_cohort = str(new["cohort"].item())
            saved_label = int(new["label"])

            channels = new["channel_names"].tolist()

        # ----------------------------------------------------
        # Load Model 1 bag
        # ----------------------------------------------------

        with np.load(old_path, allow_pickle=False) as old:

            old_images = old["images"]
            old_indices = old["slice_indices"]

            old_id = str(old["patient_id"].item())

        # ----------------------------------------------------
        # Metadata checks
        # ----------------------------------------------------

        if saved_id != pid or old_id != pid:
            errors.append("Patient ID mismatch")

        if saved_cohort != cohort:
            errors.append("Cohort mismatch")

        if saved_label != label:
            errors.append("Label mismatch")

        if channels != ["ct", "pancreas_mask"]:
            errors.append("Channel names mismatch")

        # ----------------------------------------------------
        # Anatomical tensor checks
        # ----------------------------------------------------

        if images.ndim != 4:
            errors.append(
                f"Invalid anatomical dimensions: {images.shape}"
            )

        elif images.shape[1:] != (2, 224, 224):
            errors.append(
                f"Invalid anatomical shape: {images.shape}"
            )

        # Continue detailed checks only when tensor structure
        # permits safe channel access.
        if images.ndim == 4 and images.shape[1] == 2:

            # ------------------------------------------------
            # Finite-value check
            # ------------------------------------------------

            if not np.isfinite(images).all():
                errors.append("Non-finite values")

            # ------------------------------------------------
            # CT intensity check
            # ------------------------------------------------

            ct_channel = images[:, 0]

            if (
                not np.isfinite(ct_channel).all()
                or ct_channel.min() < 0
                or ct_channel.max() > 1
            ):
                errors.append("CT range violation")

            # ------------------------------------------------
            # Pancreas mask checks
            # ------------------------------------------------

            mask_channel = images[:, 1]

            unique_mask_values = np.unique(mask_channel)

            if not set(
                unique_mask_values.tolist()
            ).issubset({0.0, 1.0}):

                errors.append("Mask is not binary")

            if np.count_nonzero(mask_channel) == 0:
                errors.append("Empty pancreas mask")

        # ----------------------------------------------------
        # Model 1 tensor normalization
        # ----------------------------------------------------

        if old_images.ndim == 4 and old_images.shape[1] == 1:

            old_ct = old_images[:, 0]

        elif old_images.ndim == 3:

            old_ct = old_images

        else:

            old_ct = None

            errors.append(
                f"Unexpected Model 1 shape: {old_images.shape}"
            )

        # ----------------------------------------------------
        # Slice-index comparison
        # ----------------------------------------------------

        if not np.array_equal(indices, old_indices):
            errors.append("Slice indices mismatch")

        # ----------------------------------------------------
        # Exact CT equivalence comparison
        # ----------------------------------------------------

        if old_ct is not None and images.ndim == 4:

            new_ct = images[:, 0]

            if new_ct.shape != old_ct.shape:

                errors.append("CT shape differs from Model 1")

            elif not np.array_equal(new_ct, old_ct):

                errors.append("CT channel differs from Model 1")

        # ----------------------------------------------------
        # Additional structural checks
        # ----------------------------------------------------

        if images.ndim == 4 and old_ct is not None:

            if len(indices) != images.shape[0]:
                errors.append("Slice-index count mismatch")

            if images.shape[0] != old_ct.shape[0]:
                errors.append("Slice count differs from Model 1")

    except Exception as exc:

        errors.append(
            f"Audit exception: {type(exc).__name__}: {exc}"
        )

    passed = len(errors) == 0

    patient_results.append({
        "patient_id": pid,
        "cohort": cohort,
        "label": label,
        "status": "PASS" if passed else "FAIL",
        "errors": "; ".join(errors)
    })

# ============================================================
# 6. SAVE PATIENT AUDIT
# ============================================================

audit_df = pd.DataFrame(patient_results)

audit_df.to_csv(
    AUDIT_CSV,
    index=False
)

passed_count = int(
    (audit_df["status"] == "PASS").sum()
)

failed_count = int(
    (audit_df["status"] == "FAIL").sum()
)

# ============================================================
# 7. FINAL RESULT
# ============================================================

global_pass = all(checks.values())

final_pass = (
    global_pass
    and len(audit_df) == 122
    and passed_count == 122
    and failed_count == 0
)

summary = {
    "step": "18B",
    "description": "Complete anatomical bag integrity audit",

    "patients_checked": len(audit_df),
    "passed": passed_count,
    "failed": failed_count,

    "global_checks": {
        key: bool(value)
        for key, value in checks.items()
    },

    "validation_checks": [
        "Manifest patient coverage",
        "Preserved five-fold assignment coverage",
        "Cumulative report coverage",
        "Patient ID consistency",
        "Cohort consistency",
        "Label consistency",
        "Anatomical channel names",
        "Anatomical tensor shape",
        "Finite values",
        "CT intensity range",
        "Binary pancreas mask",
        "Non-empty pancreas mask",
        "Slice-index equivalence",
        "Exact CT channel equivalence",
        "Slice count equivalence"
    ],

    "original_model1_bags_modified": False,
    "preserved_folds_modified": False,

    "status": (
        "PASS" if final_pass
        else "REVIEW_REQUIRED"
    ),

    "patient_audit_path": str(AUDIT_CSV),
    "summary_path": str(SUMMARY_JSON)
}

with open(
    SUMMARY_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

# ============================================================
# 8. PRINT SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("STEP 18B — FINAL AUDIT SUMMARY")
print("=" * 75)

print("Patients checked:", len(audit_df))
print("Passed:", passed_count)
print("Failed:", failed_count)

print("\nGlobal checks:")

for name, passed in checks.items():

    print(
        f"{name}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("\nPatient failures:")

failures = audit_df[
    audit_df["status"] == "FAIL"
]

if failures.empty:

    print("None")

else:

    for _, failure in failures.iterrows():

        print(
            failure["patient_id"],
            "|",
            failure["errors"]
        )

print("\n" + "=" * 75)

print(
    "FINAL RESULT:",
    "PASS" if final_pass else "REVIEW REQUIRED"
)

print("=" * 75)

print("\nAudit CSV:", AUDIT_CSV)
print("Summary JSON:", SUMMARY_JSON)
