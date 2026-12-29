
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

# ============================================================
# STEP 20K-H
# CROSS-FOLD PATIENT-LEVEL ERROR CONSISTENCY AUDIT
# CORRECTED VERSION — READ ONLY
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP20H = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
)

STEP20J_D = (
    ROOT / "results" / "model_development"
    / "step20j_d_exact_validation_reconstruction"
)

STEP20K_G = (
    ROOT / "results" / "model_development"
    / "step20k_g_selected_checkpoint_validation_evidence"
)

OOF_FILE = STEP20H / "ecd_mil_v2_oof_predictions.csv"

VALIDATION_FILE = (
    STEP20J_D / "step20j_d_internal_validation_predictions.csv"
)

EVIDENCE_FILE = (
    STEP20K_G / "step20k_g_validation_patient_predictions.csv"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20k_h_cross_fold_patient_error_consistency"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]
EPS = 1e-12

# ============================================================
# 1. HELPERS
# ============================================================

def norm(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")

def find_column(df, aliases):

    lookup = {
        norm(column): column
        for column in df.columns
    }

    for alias in aliases:

        key = norm(alias)

        if key in lookup:
            return lookup[key]

    return None

def number(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )

def mean_or_none(series):

    if series is None:
        return None

    values = number(series).dropna()

    if values.empty:
        return None

    return float(values.mean())

def save_json(path, obj):

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            obj,
            f,
            indent=4,
            default=str,
        )

# ============================================================
# 2. LOAD AND NORMALIZE PREDICTIONS
# ============================================================

def load_predictions(path, dataset_name):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    patient_col = find_column(
        df,
        ["patient_id", "case_uid", "patient"],
    )

    label_col = find_column(
        df,
        ["label", "target", "ground_truth", "actual_label"],
    )

    probability_col = find_column(
        df,
        [
            "probability_positive",
            "positive_probability",
            "prob_positive",
        ],
    )

    fold_col = find_column(
        df,
        ["fold", "fold_number"],
    )

    if None in (
        patient_col,
        label_col,
        probability_col,
        fold_col,
    ):
        raise RuntimeError(
            f"{dataset_name}: required columns not found. "
            f"Available: {list(df.columns)}"
        )

    result = pd.DataFrame({

        "patient_id": df[patient_col].astype(str),

        "label": number(df[label_col]),

        "probability_positive": number(
            df[probability_col]
        ),

        "fold": number(df[fold_col]),

    })

    # Optional class-indexed alpha parameters.
    optional_columns = {

        "alpha_negative": ["alpha_negative"],

        "alpha_positive": ["alpha_positive"],

        "evidence_negative": [
            "evidence_negative",
            "negative_evidence",
        ],

        "evidence_positive": [
            "evidence_positive",
            "positive_evidence",
        ],

        "insufficiency": ["insufficiency"],

        "conflict": ["conflict"],

        "raw_jsd": ["raw_jsd"],

        "attention_entropy": ["attention_entropy"],

        "total_evidence": ["total_evidence"],

    }

    for target, aliases in optional_columns.items():

        col = find_column(df, aliases)

        if col is not None:
            result[target] = number(df[col])

    result["dataset"] = dataset_name

    required = [
        "patient_id",
        "label",
        "probability_positive",
        "fold",
    ]

    if result[required].isna().any().any():
        raise RuntimeError(
            f"{dataset_name}: missing required values."
        )

    result["label"] = result["label"].astype(int)
    result["fold"] = result["fold"].astype(int)

    if not set(result["label"].unique()).issubset({0, 1}):
        raise RuntimeError(
            f"{dataset_name}: invalid labels."
        )

    if not set(result["fold"].unique()).issubset(set(FOLDS)):
        raise RuntimeError(
            f"{dataset_name}: invalid fold numbers."
        )

    probabilities = result["probability_positive"].to_numpy(
        dtype=float
    )

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            f"{dataset_name}: non-finite probabilities."
        )

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise RuntimeError(
            f"{dataset_name}: probabilities outside [0,1]."
        )

    # CRITICAL CORRECTION:
    # Inner-validation patients can recur across different
    # outer folds. They must only be unique within each fold.
    #
    # OOF predictions must contain one record per patient.

    if dataset_name == "internal_validation":

        duplicate_keys = ["fold", "patient_id"]

    elif dataset_name == "oof":

        duplicate_keys = ["patient_id"]

    else:

        raise ValueError(
            f"Unknown dataset name: {dataset_name}"
        )

    duplicate_mask = result.duplicated(
        subset=duplicate_keys,
        keep=False,
    )

    if duplicate_mask.any():

        duplicates = result.loc[
            duplicate_mask
        ].sort_values(duplicate_keys)

        raise RuntimeError(
            f"{dataset_name}: duplicate records within "
            f"{duplicate_keys}:\n"
            + duplicates.to_string(index=False)
        )

    # Repeated patient labels must remain consistent.
    label_counts = (
        result.groupby("patient_id")["label"]
        .nunique()
    )

    if (label_counts > 1).any():
        raise RuntimeError(
            f"{dataset_name}: inconsistent labels for "
            "the same patient across folds."
        )

    result["predicted_label"] = (
        result["probability_positive"] >= 0.5
    ).astype(int)

    result["correct"] = (
        result["predicted_label"] == result["label"]
    )

    result["error_type"] = "correct"

    result.loc[
        (result["label"] == 1)
        & (result["predicted_label"] == 0),
        "error_type",
    ] = "false_negative"

    result.loc[
        (result["label"] == 0)
        & (result["predicted_label"] == 1),
        "error_type",
    ] = "false_positive"

    return result

# ============================================================
# 3. RECONSTRUCT OOF EVIDENCE
# ============================================================

def reconstruct_oof_evidence(oof):

    oof = oof.copy()

    # Class index 0 = negative.
    # Class index 1 = positive.
    #
    # Evidence must be derived from the matching alpha index.

    if (
        "alpha_negative" in oof.columns
        and "alpha_positive" in oof.columns
    ):

        if (
            oof["alpha_negative"].isna().any()
            or oof["alpha_positive"].isna().any()
        ):
            raise RuntimeError(
                "Missing OOF alpha parameters."
            )

        oof["evidence_negative"] = (
            oof["alpha_negative"] - 1.0
        )

        oof["evidence_positive"] = (
            oof["alpha_positive"] - 1.0
        )

        if (
            (oof["evidence_negative"] < -1e-8).any()
            or (oof["evidence_positive"] < -1e-8).any()
        ):
            raise RuntimeError(
                "Negative reconstructed OOF evidence."
            )

        oof["total_evidence_reconstructed"] = (
            oof["evidence_negative"]
            + oof["evidence_positive"]
        )

        oof["insufficiency_reconstructed"] = (
            2.0
            / (
                2.0
                + oof["total_evidence_reconstructed"]
            )
        )

        oof["probability_from_alpha"] = (
            oof["alpha_positive"]
            / (
                oof["alpha_negative"]
                + oof["alpha_positive"]
            )
        )

        difference = (
            oof["probability_positive"]
            - oof["probability_from_alpha"]
        ).abs()

        maximum_difference = float(difference.max())

        if maximum_difference > 1e-6:
            raise RuntimeError(
                "OOF alpha/probability consistency failed. "
                f"Maximum difference: {maximum_difference}"
            )

    else:

        maximum_difference = None

        # Do not invent evidence when alpha is unavailable.
        if (
            "evidence_positive" not in oof.columns
            or "evidence_negative" not in oof.columns
        ):
            print(
                "WARNING: OOF alpha/evidence fields unavailable. "
                "Evidence consistency analysis will be limited."
            )

    return oof, maximum_difference

# ============================================================
# 4. VERIFY VALIDATION EVIDENCE RECONSTRUCTION
# ============================================================

def verify_validation_evidence(validation, evidence):

    if not EVIDENCE_FILE.exists():
        raise FileNotFoundError(EVIDENCE_FILE)

    key = [
        "patient_id",
        "fold",
        "label",
    ]

    if evidence.duplicated(key).any():
        raise RuntimeError(
            "Duplicate validation evidence records within "
            "patient/fold/label keys."
        )

    merged = validation.merge(
        evidence,
        on=key,
        how="outer",
        suffixes=("_prediction", "_evidence"),
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        raise RuntimeError(
            "Validation prediction/evidence alignment failed."
        )

    probability_diff = (
        merged["probability_positive_prediction"]
        - merged["probability_positive_evidence"]
    ).abs()

    max_difference = float(probability_diff.max())

    if max_difference > 1e-6:
        raise RuntimeError(
            "Validation probabilities do not match "
            "the Step20K-G reconstruction."
        )

    return {

        "status": "PASS",

        "matched_prediction_records": len(merged),

        "unique_validation_patients": int(
            merged["patient_id"].nunique()
        ),

        "maximum_probability_difference": max_difference,
    }

# ============================================================
# 5. INTERNAL-VALIDATION ERROR REPORT
# ============================================================

def internal_validation_errors(validation):

    return validation[
        validation["error_type"] != "correct"
    ].copy()

# ============================================================
# 6. REPEATED INTERNAL-VALIDATION PATIENTS
# ============================================================

def repeated_validation_patients(validation):

    rows = []

    for patient_id, group in validation.groupby("patient_id"):

        if len(group) < 2:
            continue

        if group["label"].nunique() != 1:
            raise RuntimeError(
                f"Inconsistent labels for patient {patient_id}"
            )

        row = {

            "patient_id": patient_id,

            "label": int(group["label"].iloc[0]),

            "validation_appearances": len(group),

            "folds": ",".join(
                map(
                    str,
                    sorted(group["fold"].astype(int).tolist()),
                )
            ),

            "predicted_positive_count": int(
                group["predicted_label"].sum()
            ),

            "false_negative_count": int(
                (
                    group["error_type"] == "false_negative"
                ).sum()
            ),

            "false_positive_count": int(
                (
                    group["error_type"] == "false_positive"
                ).sum()
            ),

            "mean_probability_positive": mean_or_none(
                group["probability_positive"]
            ),

            "probability_std": float(
                group["probability_positive"].std(ddof=0)
            ),

        }

        for field in [
            "evidence_positive",
            "evidence_negative",
            "total_evidence_reconstructed",
            "positive_evidence_share",
            "insufficiency_reconstructed",
            "conflict",
            "raw_jsd",
            "attention_entropy",
        ]:

            if field in group.columns:
                row[f"mean_{field}"] = mean_or_none(
                    group[field]
                )

        rows.append(row)

    if not rows:
        return pd.DataFrame(
            columns=[
                "patient_id",
                "label",
                "validation_appearances",
                "folds",
                "predicted_positive_count",
                "false_negative_count",
                "false_positive_count",
                "mean_probability_positive",
                "probability_std",
            ]
        )

    return pd.DataFrame(rows).sort_values(
        [
            "false_negative_count",
            "validation_appearances",
        ],
        ascending=[False, False],
    )

# ============================================================
# 7. VALIDATION FOLD SUMMARY
# ============================================================

def fold_summary(df):

    rows = []

    for fold, group in df.groupby("fold"):

        positive = group[group["label"] == 1]
        negative = group[group["label"] == 0]

        row = {

            "fold": int(fold),

            "patients": len(group),

            "positive_patients": len(positive),

            "negative_patients": len(negative),

            "false_negatives": int(
                (group["error_type"] == "false_negative").sum()
            ),

            "false_positives": int(
                (group["error_type"] == "false_positive").sum()
            ),

            "mean_probability_actual_positive": mean_or_none(
                positive["probability_positive"]
            ),

            "mean_probability_actual_negative": mean_or_none(
                negative["probability_positive"]
            ),
        }

        for field in [
            "evidence_positive",
            "evidence_negative",
            "total_evidence_reconstructed",
            "insufficiency_reconstructed",
            "conflict",
            "raw_jsd",
            "attention_entropy",
        ]:

            if field in group.columns:

                row[f"{field}_actual_positive_mean"] = (
                    mean_or_none(positive[field])
                )

                row[f"{field}_actual_negative_mean"] = (
                    mean_or_none(negative[field])
                )

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 8. OOF PATIENT REPORT
# ============================================================

def build_oof_patient_report(oof):

    fields = [
        "evidence_positive",
        "evidence_negative",
        "total_evidence_reconstructed",
        "insufficiency_reconstructed",
        "conflict",
        "raw_jsd",
        "attention_entropy",
    ]

    columns = [
        "patient_id",
        "label",
        "fold",
        "probability_positive",
        "predicted_label",
        "correct",
        "error_type",
    ]

    columns += [
        field
        for field in fields
        if field in oof.columns
    ]

    return oof[columns].copy().rename(
        columns={
            "fold": "heldout_fold",
        }
    )

# ============================================================
# 9. OOF ERROR SUMMARY
# ============================================================

def oof_error_summary(oof):

    error = oof[
        oof["error_type"] != "correct"
    ].copy()

    rows = []

    for label, group in error.groupby("label"):

        row = {

            "actual_class": (
                "positive" if int(label) == 1 else "negative"
            ),

            "patients_with_errors": len(group),

            "false_negatives": int(
                (group["error_type"] == "false_negative").sum()
            ),

            "false_positives": int(
                (group["error_type"] == "false_positive").sum()
            ),

            "mean_probability_positive": mean_or_none(
                group["probability_positive"]
            ),
        }

        for field in [
            "evidence_positive",
            "evidence_negative",
            "total_evidence_reconstructed",
            "insufficiency_reconstructed",
            "conflict",
            "raw_jsd",
            "attention_entropy",
        ]:

            if field in group.columns:
                row[f"mean_{field}"] = mean_or_none(
                    group[field]
                )

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 10. PATIENT ID OVERLAP
# ============================================================

def compare_patient_ids(validation, oof):

    validation_ids = set(
        validation["patient_id"].astype(str)
    )

    oof_ids = set(
        oof["patient_id"].astype(str)
    )

    overlap = sorted(
        validation_ids & oof_ids
    )

    return {

        "validation_prediction_records": len(validation),

        "validation_unique_patients": len(validation_ids),

        "oof_unique_patients": len(oof_ids),

        "patient_id_overlap": len(overlap),

        "overlap_patient_ids": overlap,

        "interpretation": (
            "A patient can appear in inner validation in one "
            "outer fold and as an OOF test patient in another. "
            "These are predictions from different fitted models "
            "and must not be pooled as independent observations."
        ),
    }

# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-H — CROSS-FOLD PATIENT ERROR CONSISTENCY")
    print("=" * 88)

    print("Output:", OUTPUT)

    # --------------------------------------------------------
    # A. Internal validation predictions
    # --------------------------------------------------------

    validation = load_predictions(
        VALIDATION_FILE,
        "internal_validation",
    )

    if len(validation) != 75:
        raise RuntimeError(
            f"Expected 75 validation prediction records; "
            f"found {len(validation)}."
        )

    if validation["patient_id"].nunique() > 75:
        raise RuntimeError(
            "Unexpected number of unique validation patients."
        )

    print("\nInternal validation prediction records:", len(validation))
    print("Unique internal validation patients:",
          validation["patient_id"].nunique())

    print("\nValidation records by fold:")
    print(
        validation.groupby("fold").size().to_string()
    )

    # --------------------------------------------------------
    # B. Verify Step20K-G evidence
    # --------------------------------------------------------

    evidence = pd.read_csv(EVIDENCE_FILE)

    evidence_check = verify_validation_evidence(
        validation,
        evidence,
    )

    print("\nValidation evidence alignment:")
    print(json.dumps(evidence_check, indent=4))

    # Use the Step20K-G enriched validation records.
    validation = evidence.copy()

    # Recalculate classifications consistently.
    validation["predicted_label"] = (
        validation["probability_positive"] >= 0.5
    ).astype(int)

    validation["correct"] = (
        validation["predicted_label"] == validation["label"]
    )

    validation["error_type"] = "correct"

    validation.loc[
        (validation["label"] == 1)
        & (validation["predicted_label"] == 0),
        "error_type",
    ] = "false_negative"

    validation.loc[
        (validation["label"] == 0)
        & (validation["predicted_label"] == 1),
        "error_type",
    ] = "false_positive"

    # --------------------------------------------------------
    # C. OOF predictions
    # --------------------------------------------------------

    oof = load_predictions(
        OOF_FILE,
        "oof",
    )

    if len(oof) != 122:
        raise RuntimeError(
            f"Expected 122 OOF patients; found {len(oof)}."
        )

    if oof["patient_id"].nunique() != 122:
        raise RuntimeError(
            "OOF patient uniqueness check failed."
        )

    oof, oof_alpha_difference = reconstruct_oof_evidence(
        oof
    )

    print("\nOOF patients:", len(oof))

    print(
        "Maximum OOF alpha/probability difference:",
        oof_alpha_difference,
    )

    # --------------------------------------------------------
    # D. Analyses
    # --------------------------------------------------------

    validation_errors = internal_validation_errors(
        validation
    )

    validation_fold = fold_summary(
        validation
    )

    repeated_validation = repeated_validation_patients(
        validation
    )

    oof_patient_report = build_oof_patient_report(
        oof
    )

    oof_errors = oof_patient_report[
        oof_patient_report["error_type"] != "correct"
    ].copy()

    oof_error_classes = oof_error_summary(
        oof
    )

    patient_overlap = compare_patient_ids(
        validation,
        oof,
    )

    # --------------------------------------------------------
    # E. Integrity counts
    # --------------------------------------------------------

    validation_false_negatives = int(
        (
            validation["error_type"] == "false_negative"
        ).sum()
    )

    validation_false_positives = int(
        (
            validation["error_type"] == "false_positive"
        ).sum()
    )

    oof_false_negatives = int(
        (
            oof["error_type"] == "false_negative"
        ).sum()
    )

    oof_false_positives = int(
        (
            oof["error_type"] == "false_positive"
        ).sum()
    )

    # --------------------------------------------------------
    # F. Save outputs
    # --------------------------------------------------------

    validation_errors.to_csv(
        OUTPUT / "step20k_h_internal_validation_errors.csv",
        index=False,
    )

    validation_fold.to_csv(
        OUTPUT / "step20k_h_validation_fold_summary.csv",
        index=False,
    )

    repeated_validation.to_csv(
        OUTPUT / "step20k_h_repeated_validation_patients.csv",
        index=False,
    )

    oof_patient_report.to_csv(
        OUTPUT / "step20k_h_oof_patient_report.csv",
        index=False,
    )

    oof_errors.to_csv(
        OUTPUT / "step20k_h_oof_error_cases.csv",
        index=False,
    )

    oof_error_classes.to_csv(
        OUTPUT / "step20k_h_oof_error_class_summary.csv",
        index=False,
    )

    save_json(
        OUTPUT / "step20k_h_patient_overlap.json",
        patient_overlap,
    )

    # --------------------------------------------------------
    # G. Summary
    # --------------------------------------------------------

    summary = {

        "step": "20K-H",

        "status": "COMPLETED",

        "internal_validation_prediction_records": len(validation),

        "internal_validation_unique_patients": int(
            validation["patient_id"].nunique()
        ),

        "internal_validation_errors": len(validation_errors),

        "internal_validation_false_negatives": (
            validation_false_negatives
        ),

        "internal_validation_false_positives": (
            validation_false_positives
        ),

        "repeated_validation_patients": len(
            repeated_validation
        ),

        "oof_patients": len(oof),

        "oof_errors": len(oof_errors),

        "oof_false_negatives": oof_false_negatives,

        "oof_false_positives": oof_false_positives,

        "validation_evidence_alignment": evidence_check,

        "oof_alpha_probability_max_difference": (
            oof_alpha_difference
        ),

        "patient_overlap": patient_overlap,

        "read_only": True,

        "threshold_changed": False,

        "checkpoint_changed": False,

        "retraining_performed": False,

        "clinical_performance_claim": False,

        "source_label_confounding": True,

        "outputs": [
            "step20k_h_internal_validation_errors.csv",
            "step20k_h_validation_fold_summary.csv",
            "step20k_h_repeated_validation_patients.csv",
            "step20k_h_oof_patient_report.csv",
            "step20k_h_oof_error_cases.csv",
            "step20k_h_oof_error_class_summary.csv",
            "step20k_h_patient_overlap.json",
        ],
    }

    save_json(
        OUTPUT / "step20k_h_summary.json",
        summary,
    )

    # --------------------------------------------------------
    # H. Terminal report
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("INTERNAL VALIDATION SUMMARY")
    print("=" * 88)

    print("Prediction records:", len(validation))
    print("Unique patients:", validation["patient_id"].nunique())
    print("False negatives:", validation_false_negatives)
    print("False positives:", validation_false_positives)

    print("\nFold-wise validation summary:")
    print(validation_fold.to_string(index=False))

    print("\n" + "=" * 88)
    print("REPEATED INTERNAL-VALIDATION PATIENTS")
    print("=" * 88)

    if repeated_validation.empty:
        print("No patients appeared in multiple folds.")
    else:
        print(
            repeated_validation.to_string(index=False)
        )

    print("\n" + "=" * 88)
    print("INTERNAL VALIDATION ERROR CASES")
    print("=" * 88)

    display_columns = [
        "fold",
        "patient_id",
        "label",
        "probability_positive",
        "error_type",
        "evidence_positive",
        "evidence_negative",
        "insufficiency_reconstructed",
    ]

    display_columns = [
        column
        for column in display_columns
        if column in validation_errors.columns
    ]

    if validation_errors.empty:
        print("No validation errors.")
    else:
        print(
            validation_errors[display_columns].to_string(
                index=False
            )
        )

    print("\n" + "=" * 88)
    print("OOF ERROR SUMMARY")
    print("=" * 88)

    print(
        oof_error_classes.to_string(index=False)
    )

    print("\nOOF false negatives:", oof_false_negatives)
    print("OOF false positives:", oof_false_positives)

    print("\n" + "=" * 88)
    print("PATIENT ID OVERLAP")
    print("=" * 88)

    print(
        json.dumps(
            patient_overlap,
            indent=4,
        )
    )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP_20K_H_COMPLETED")

if __name__ == "__main__":
    main()