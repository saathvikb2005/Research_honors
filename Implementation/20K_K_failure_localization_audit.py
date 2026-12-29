
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


# ============================================================
# STEP 20K-K — ECD-MIL FAILURE LOCALIZATION AUDIT
# READ-ONLY: NO RETRAINING / NO CHECKPOINT MODIFICATION
# ============================================================

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results" / "model_development"

ECD_FILE = (
    BASE / "step20h_ecd_mil_v2_retraining"
    / "ecd_mil_v2_oof_predictions.csv"
)

MODEL1_FILE = (
    BASE / "step10_oof_audit"
    / "all_122_oof_predictions.csv"
)

MODEL2_FILE = (
    BASE / "step19d_model2_training"
    / "all_122_oof_predictions.csv"
)

OUTPUT = BASE / "step20k_k_failure_localization_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5
EXPECTED_PATIENTS = 122


# ============================================================
# 1. HELPERS
# ============================================================

def norm(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower()
    ).strip("_")


def find_column(df, aliases, required=True, description="field"):
    lookup = {norm(c): c for c in df.columns}

    for alias in aliases:
        key = norm(alias)
        if key in lookup:
            return lookup[key]

    if required:
        raise RuntimeError(
            f"Missing {description}. "
            f"Expected one of {aliases}. "
            f"Available columns: {list(df.columns)}"
        )

    return None


def load_model(path, model_name):

    if not path.exists():
        raise FileNotFoundError(path)

    raw = pd.read_csv(path)

    patient_col = find_column(
        raw,
        ["patient_id", "case_uid", "patient"],
        description=f"{model_name} patient ID"
    )

    label_col = find_column(
        raw,
        ["label", "target", "ground_truth"],
        description=f"{model_name} label"
    )

    probability_col = find_column(
        raw,
        [
            "probability_positive",
            "positive_probability",
            "probability"
        ],
        description=f"{model_name} probability"
    )

    fold_col = find_column(
        raw,
        ["fold", "fold_number", "cv_fold"],
        description=f"{model_name} fold"
    )

    prediction_col = find_column(
        raw,
        ["prediction", "predicted_label", "predicted_class"],
        required=False
    )

    cohort_col = find_column(
        raw,
        ["cohort", "dataset", "source"],
        required=False
    )

    df = pd.DataFrame({
        "patient_id": raw[patient_col].astype(str).str.strip(),
        f"{model_name}_label": pd.to_numeric(
            raw[label_col], errors="coerce"
        ),
        f"{model_name}_probability": pd.to_numeric(
            raw[probability_col], errors="coerce"
        ),
        f"{model_name}_fold": pd.to_numeric(
            raw[fold_col], errors="coerce"
        ),
    })

    if prediction_col is not None:
        df[f"{model_name}_stored_prediction"] = pd.to_numeric(
            raw[prediction_col], errors="coerce"
        )
    else:
        df[f"{model_name}_stored_prediction"] = np.nan

    if cohort_col is not None:
        df[f"{model_name}_cohort"] = (
            raw[cohort_col].astype(str).str.strip()
        )
    else:
        df[f"{model_name}_cohort"] = "NOT_AVAILABLE"

    if df["patient_id"].eq("").any():
        raise RuntimeError(f"{model_name}: empty patient IDs.")

    if df["patient_id"].duplicated().any():
        duplicates = df.loc[
            df["patient_id"].duplicated(keep=False),
            "patient_id"
        ].tolist()

        raise RuntimeError(
            f"{model_name}: duplicate patient IDs: {duplicates[:10]}"
        )

    required_numeric = [
        f"{model_name}_label",
        f"{model_name}_probability",
        f"{model_name}_fold",
    ]

    if df[required_numeric].isna().any().any():
        raise RuntimeError(
            f"{model_name}: missing or invalid required values."
        )

    if not set(df[f"{model_name}_label"].unique()).issubset({0, 1}):
        raise RuntimeError(f"{model_name}: invalid labels.")

    if not df[f"{model_name}_probability"].between(0, 1).all():
        raise RuntimeError(f"{model_name}: probabilities outside [0, 1].")

    df[f"{model_name}_label"] = (
        df[f"{model_name}_label"].astype(int)
    )

    df[f"{model_name}_fold"] = (
        df[f"{model_name}_fold"].astype(int)
    )

    df[f"{model_name}_threshold_prediction"] = (
        df[f"{model_name}_probability"] >= THRESHOLD
    ).astype(int)

    return df


def save_csv(df, filename):
    path = OUTPUT / filename
    df.to_csv(path, index=False)
    print(f"[SAVED] {filename} | rows={len(df)}")


def save_json(filename, data):
    with open(OUTPUT / filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


# ============================================================
# 2. TRAINING ARTIFACT INVENTORY
# ============================================================

def inventory_training_artifacts():

    search_root = BASE / "step20h_ecd_mil_v2_retraining"

    keywords = [
        "train",
        "config",
        "split",
        "fold",
        "checkpoint",
        "model",
        "args",
        "log",
        "metadata",
        "history",
        "result",
        "manifest",
    ]

    relevant_extensions = {
        ".py", ".json", ".yaml", ".yml",
        ".txt", ".log", ".csv", ".ini",
        ".cfg", ".toml", ".pth", ".pt",
        ".ckpt", ".pkl", ".pickle"
    }

    rows = []

    if not search_root.exists():
        print("[WARNING] ECD training directory not found.")
        return pd.DataFrame()

    for path in search_root.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in relevant_extensions:
            continue

        name = path.name.lower()
        parent = str(path.parent).lower()

        if not any(
            keyword in name or keyword in parent
            for keyword in keywords
        ):
            continue

        try:
            size = path.stat().st_size
            modified = path.stat().st_mtime
        except OSError:
            size = None
            modified = None

        rows.append({
            "relative_path": str(path.relative_to(ROOT)),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": size,
            "modified_timestamp": modified,
        })

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            ["extension", "relative_path"]
        )

    return result


# ============================================================
# 3. LOAD ALL THREE MODELS
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-K — ECD-MIL FAILURE LOCALIZATION AUDIT")
    print("=" * 88)

    print("\n[1/7] Loading OOF predictions...")

    ecd = load_model(ECD_FILE, "ecd")
    model1 = load_model(MODEL1_FILE, "model1")
    model2 = load_model(MODEL2_FILE, "model2")

    print("ECD-MIL records:", len(ecd))
    print("Model 1 records:", len(model1))
    print("Model 2 records:", len(model2))

    for name, df in [
        ("ECD-MIL", ecd),
        ("Model 1", model1),
        ("Model 2", model2),
    ]:
        print(
            f"{name}: unique patients={df['patient_id'].nunique()}"
        )

    if not (
        len(ecd) == len(model1) == len(model2) == EXPECTED_PATIENTS
    ):
        raise RuntimeError(
            "Expected exactly 122 records in each OOF file."
        )

    # --------------------------------------------------------
    # 4. ALIGN PATIENTS
    # --------------------------------------------------------

    print("\n[2/7] Checking patient-level alignment...")

    ecd_ids = set(ecd["patient_id"])
    model1_ids = set(model1["patient_id"])
    model2_ids = set(model2["patient_id"])

    if not (
        ecd_ids == model1_ids == model2_ids
    ):
        raise RuntimeError(
            "Patient ID sets differ across models. "
            "Do not continue until alignment is investigated."
        )

    merged = ecd.merge(
        model1,
        on="patient_id",
        how="inner",
        validate="one_to_one"
    )

    merged = merged.merge(
        model2,
        on="patient_id",
        how="inner",
        validate="one_to_one"
    )

    if len(merged) != EXPECTED_PATIENTS:
        raise RuntimeError(
            f"Expected 122 common patients; got {len(merged)}."
        )

    label_checks = (
        (merged["ecd_label"] == merged["model1_label"])
        & (merged["ecd_label"] == merged["model2_label"])
    )

    if not label_checks.all():
        raise RuntimeError(
            "Label disagreement detected across models."
        )

    merged["label"] = merged["ecd_label"]

    print("[PASS] 122 common patients.")
    print("[PASS] Labels agree across all models.")

    # --------------------------------------------------------
    # 5. PREDICTION INTEGRITY
    # --------------------------------------------------------

    print("\n[3/7] Checking stored predictions...")

    integrity_rows = []

    for model_name in ["ecd", "model1", "model2"]:

        probability_prediction = (
            merged[f"{model_name}_threshold_prediction"]
        )

        stored_prediction = (
            merged[f"{model_name}_stored_prediction"]
        )

        available = stored_prediction.notna()

        mismatch_count = int(
            (
                stored_prediction[available].astype(int)
                != probability_prediction[available]
            ).sum()
        )

        integrity_rows.append({
            "model": model_name,
            "records": len(merged),
            "stored_prediction_available": int(available.sum()),
            "stored_prediction_missing": int((~available).sum()),
            "stored_vs_threshold_mismatches": mismatch_count,
            "threshold": THRESHOLD,
        })

    integrity = pd.DataFrame(integrity_rows)

    save_csv(
        integrity,
        "step20k_k_prediction_integrity.csv"
    )

    print(integrity.to_string(index=False))

    # Use the existing threshold consistently.
    for model_name in ["ecd", "model1", "model2"]:

        merged[f"{model_name}_prediction"] = (
            merged[f"{model_name}_threshold_prediction"]
        )

        merged[f"{model_name}_correct"] = (
            merged[f"{model_name}_prediction"] == merged["label"]
        )

    # --------------------------------------------------------
    # 6. IDENTIFY ECD-ONLY FAILURES
    # --------------------------------------------------------

    print("\n[4/7] Isolating ECD-MIL-only failures...")

    ecd_only_failures = merged[
        (~merged["ecd_correct"])
        & merged["model1_correct"]
        & merged["model2_correct"]
    ].copy()

    ecd_false_negatives = merged[
        (merged["label"] == 1)
        & (merged["ecd_prediction"] == 0)
    ].copy()

    all_three_wrong = merged[
        (~merged["ecd_correct"])
        & (~merged["model1_correct"])
        & (~merged["model2_correct"])
    ].copy()

    print(
        "ECD-only failures:",
        len(ecd_only_failures)
    )

    print(
        "ECD false negatives:",
        len(ecd_false_negatives)
    )

    print(
        "All-three-wrong patients:",
        len(all_three_wrong)
    )

    save_csv(
        ecd_only_failures,
        "step20k_k_ecd_only_failure_patients.csv"
    )

    save_csv(
        ecd_false_negatives,
        "step20k_k_ecd_false_negative_patients.csv"
    )

    save_csv(
        all_three_wrong,
        "step20k_k_all_three_wrong_patients.csv"
    )

    # --------------------------------------------------------
    # 7. PATIENT-LEVEL FOLD ASSIGNMENT COMPARISON
    # --------------------------------------------------------

    print("\n[5/7] Comparing patient fold assignments...")

    fold_comparison = merged[[
        "patient_id",
        "label",
        "ecd_fold",
        "model1_fold",
        "model2_fold",
        "ecd_probability",
        "model1_probability",
        "model2_probability",
        "ecd_correct",
        "model1_correct",
        "model2_correct",
    ]].copy()

    fold_comparison["all_fold_numbers_equal"] = (
        (fold_comparison["ecd_fold"] == fold_comparison["model1_fold"])
        & (fold_comparison["ecd_fold"] == fold_comparison["model2_fold"])
    )

    fold_comparison["ecd_model1_fold_equal"] = (
        fold_comparison["ecd_fold"] == fold_comparison["model1_fold"]
    )

    fold_comparison["ecd_model2_fold_equal"] = (
        fold_comparison["ecd_fold"] == fold_comparison["model2_fold"]
    )

    fold_comparison["model1_model2_fold_equal"] = (
        fold_comparison["model1_fold"] == fold_comparison["model2_fold"]
    )

    save_csv(
        fold_comparison,
        "step20k_k_patient_fold_assignment_comparison.csv"
    )

    # Compare fold-wise membership sets, not just fold numbers.
    fold_membership_rows = []

    for model_name in ["ecd", "model1", "model2"]:

        for fold_number, group in merged.groupby(
            f"{model_name}_fold"
        ):

            fold_membership_rows.append({
                "model": model_name,
                "fold": int(fold_number),
                "patients": int(group["patient_id"].nunique()),
                "positive_patients": int(
                    (group["label"] == 1).sum()
                ),
                "negative_patients": int(
                    (group["label"] == 0).sum()
                ),
            })

    fold_membership = pd.DataFrame(fold_membership_rows)

    save_csv(
        fold_membership,
        "step20k_k_fold_class_distribution.csv"
    )

    print("\nFold number agreement:")
    print(
        "ECD vs Model 1:",
        int(fold_comparison["ecd_model1_fold_equal"].sum()),
        "/",
        len(fold_comparison)
    )
    print(
        "ECD vs Model 2:",
        int(fold_comparison["ecd_model2_fold_equal"].sum()),
        "/",
        len(fold_comparison)
    )
    print(
        "Model 1 vs Model 2:",
        int(fold_comparison["model1_model2_fold_equal"].sum()),
        "/",
        len(fold_comparison)
    )

    # --------------------------------------------------------
    # 8. FAILURE PATIENT FOLD SUMMARY
    # --------------------------------------------------------

    failure_fold_summary = (
        ecd_only_failures.groupby(
            ["ecd_fold", "model1_fold", "model2_fold"],
            dropna=False
        )
        .size()
        .reset_index(name="ecd_only_failure_count")
    )

    save_csv(
        failure_fold_summary,
        "step20k_k_ecd_only_failures_by_fold_combination.csv"
    )

    # --------------------------------------------------------
    # 9. TRAINING ARTIFACT INVENTORY
    # --------------------------------------------------------

    print("\n[6/7] Inventorying ECD-MIL training artifacts...")

    artifacts = inventory_training_artifacts()

    save_csv(
        artifacts,
        "step20k_k_training_artifact_inventory.csv"
    )

    print("Relevant artifacts found:", len(artifacts))

    if not artifacts.empty:
        print(
            artifacts[
                ["relative_path", "extension", "size_bytes"]
            ].to_string(index=False, max_rows=100)
        )

    # --------------------------------------------------------
    # 10. SUMMARY
    # --------------------------------------------------------

    print("\n[7/7] Writing integrity summary...")

    summary = {
        "step": "20K-K",
        "status": "COMPLETED",
        "read_only": True,
        "threshold": THRESHOLD,
        "threshold_changed": False,
        "retraining_performed": False,
        "checkpoint_changed": False,
        "architecture_changed": False,

        "records": {
            "ecd": len(ecd),
            "model1": len(model1),
            "model2": len(model2),
            "common_patients": len(merged),
        },

        "patient_alignment": "PASS",
        "label_alignment": "PASS",

        "failure_counts": {
            "ecd_only_failures": len(ecd_only_failures),
            "ecd_false_negatives": len(ecd_false_negatives),
            "all_three_wrong": len(all_three_wrong),
        },

        "fold_number_agreement": {
            "ecd_model1": int(
                fold_comparison["ecd_model1_fold_equal"].sum()
            ),
            "ecd_model2": int(
                fold_comparison["ecd_model2_fold_equal"].sum()
            ),
            "model1_model2": int(
                fold_comparison["model1_model2_fold_equal"].sum()
            ),
        },

        "prediction_integrity": integrity.to_dict(
            orient="records"
        ),

        "training_artifacts_found": len(artifacts),

        "interpretation_warning": (
            "Matching fold numbers do not prove identical patient "
            "partitions. Different fold numbers do not prove leakage. "
            "Actual split membership and training code must be inspected."
        ),

        "source_label_confounding": True,
        "clinical_claim": False,
    }

    save_json(
        "step20k_k_summary.json",
        summary
    )

    print("\n" + "=" * 88)
    print("STEP 20K-K SUMMARY")
    print("=" * 88)

    print(json.dumps(summary, indent=4))

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP 20K-K AUDIT COMPLETED")


if __name__ == "__main__":
    main()
