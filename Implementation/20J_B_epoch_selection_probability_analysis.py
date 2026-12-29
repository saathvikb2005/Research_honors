
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    brier_score_loss,
    log_loss
)

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")
STEP20H = ROOT / "results" / "model_development" / "step20h_ecd_mil_v2_retraining"
OUTPUT = ROOT / "results" / "model_development" / "step20j_b_epoch_probability_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("STEP 20J-B — EPOCH SELECTION AND PROBABILITY ANALYSIS")
print("=" * 90)

# ---------------------------------------------------------------------
# 1. LOAD FOLD HISTORIES
# ---------------------------------------------------------------------
history_frames = []
selection_rows = []

for fold in range(1, 6):
    fold_dir = STEP20H / f"fold_{fold}"
    history_path = fold_dir / "training_history.csv"
    summary_path = fold_dir / "fold_summary.json"

    if not history_path.exists():
        raise FileNotFoundError(history_path)

    history = pd.read_csv(history_path)
    history["fold"] = fold

    required = {
        "epoch",
        "train_loss",
        "validation_loss",
        "validation_sensitivity",
        "validation_specificity",
        "validation_auc",
        "learning_rate",
        "learning_rate_after_scheduler"
    }

    missing = required - set(history.columns)
    if missing:
        raise ValueError(
            f"Fold {fold} history is missing columns: {sorted(missing)}"
        )

    history_frames.append(history)

    summary = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    best_epoch_record = history.loc[
        history["validation_loss"].idxmin()
    ]

    best_auc_record = history.loc[
        history["validation_auc"].idxmax()
    ]

    best_sensitivity_record = history.loc[
        history["validation_sensitivity"].idxmax()
    ]

    selected_epoch = int(summary.get(
        "best_epoch",
        best_epoch_record["epoch"]
    ))

    selected_rows = history[
        history["epoch"] == selected_epoch
    ]

    if selected_rows.empty:
        raise ValueError(
            f"Fold {fold}: selected epoch {selected_epoch} "
            "not found in training history."
        )

    selected = selected_rows.iloc[0]

    selection_rows.append({
        "fold": fold,
        "epochs_completed": len(history),
        "selected_epoch": selected_epoch,
        "selected_validation_loss": selected["validation_loss"],
        "selected_validation_sensitivity": selected["validation_sensitivity"],
        "selected_validation_specificity": selected["validation_specificity"],
        "selected_validation_auc": selected["validation_auc"],
        "minimum_loss_epoch": int(best_epoch_record["epoch"]),
        "minimum_validation_loss": best_epoch_record["validation_loss"],
        "minimum_loss_epoch_sensitivity": best_epoch_record["validation_sensitivity"],
        "minimum_loss_epoch_auc": best_epoch_record["validation_auc"],
        "maximum_auc_epoch": int(best_auc_record["epoch"]),
        "maximum_validation_auc": best_auc_record["validation_auc"],
        "maximum_auc_epoch_loss": best_auc_record["validation_loss"],
        "maximum_auc_epoch_sensitivity": best_auc_record["validation_sensitivity"],
        "maximum_sensitivity_epoch": int(best_sensitivity_record["epoch"]),
        "maximum_validation_sensitivity": best_sensitivity_record["validation_sensitivity"],
        "maximum_sensitivity_epoch_auc": best_sensitivity_record["validation_auc"],
        "summary_best_epoch": summary.get("best_epoch"),
        "summary_best_validation_loss": summary.get("best_validation_loss")
    })

histories = pd.concat(history_frames, ignore_index=True)
selection = pd.DataFrame(selection_rows)

histories.to_csv(
    OUTPUT / "step20j_all_epoch_history.csv",
    index=False
)

selection.to_csv(
    OUTPUT / "step20j_checkpoint_selection_comparison.csv",
    index=False
)

print("\nSECTION 1 — CHECKPOINT SELECTION")
print(selection.to_string(index=False))

# ---------------------------------------------------------------------
# 2. EPOCH-WISE VALIDATION METRICS
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 2 — EPOCH-WISE VALIDATION BEHAVIOUR")
print("=" * 90)

epoch_summary = histories[[
    "fold",
    "epoch",
    "kl_weight",
    "train_loss",
    "train_expected_ce",
    "train_kl",
    "validation_loss",
    "validation_accuracy",
    "validation_sensitivity",
    "validation_specificity",
    "validation_auc",
    "learning_rate",
    "learning_rate_after_scheduler",
    "successful_updates",
    "skipped_updates",
    "gradscaler_scale",
    "best_so_far"
]].copy()

epoch_summary.to_csv(
    OUTPUT / "step20j_epoch_wise_validation_metrics.csv",
    index=False
)

for fold in range(1, 6):
    subset = epoch_summary[epoch_summary["fold"] == fold]

    print(f"\nFOLD {fold}")
    print(
        subset[[
            "epoch",
            "train_loss",
            "validation_loss",
            "validation_sensitivity",
            "validation_specificity",
            "validation_auc",
            "learning_rate_after_scheduler",
            "skipped_updates",
            "best_so_far"
        ]].to_string(index=False)
    )

# ---------------------------------------------------------------------
# 3. HELD-OUT PREDICTION DISTRIBUTIONS
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 3 — HELD-OUT PROBABILITY DISTRIBUTIONS")
print("=" * 90)

prediction_frames = []

for fold in range(1, 6):
    path = STEP20H / f"fold_{fold}" / "heldout_test_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["fold"] = fold

    prediction_frames.append(df)

predictions = pd.concat(prediction_frames, ignore_index=True)

if predictions["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs found across held-out folds.")

if len(predictions) != 122:
    raise ValueError(f"Expected 122 OOF patients, found {len(predictions)}.")

required_prediction_columns = [
    "label",
    "predicted_label",
    "probability_negative",
    "probability_positive",
    "alpha_negative",
    "alpha_positive",
    "positive_evidence",
    "negative_evidence",
    "total_evidence"
]

missing = set(required_prediction_columns) - set(predictions.columns)
if missing:
    raise ValueError(f"Missing prediction columns: {sorted(missing)}")

# Correct class evidence from class-indexed Dirichlet alpha.
predictions["negative_class_evidence"] = (
    predictions["alpha_negative"] - 1.0
)

predictions["positive_class_evidence"] = (
    predictions["alpha_positive"] - 1.0
)

# Compare saved evidence columns against correct alpha-derived evidence.
predictions["stored_positive_evidence_error"] = (
    predictions["positive_evidence"]
    - predictions["positive_class_evidence"]
)

predictions["stored_negative_evidence_error"] = (
    predictions["negative_evidence"]
    - predictions["negative_class_evidence"]
)

predictions["corrected_evidence_sum"] = (
    predictions["negative_class_evidence"]
    + predictions["positive_class_evidence"]
)

predictions["corrected_evidence_total_error"] = (
    predictions["corrected_evidence_sum"]
    - predictions["total_evidence"]
)

evidence_check = {
    "stored_positive_column_matches_positive_alpha": bool(
        np.allclose(
            predictions["positive_evidence"],
            predictions["positive_class_evidence"],
            atol=2e-4
        )
    ),
    "stored_negative_column_matches_negative_alpha": bool(
        np.allclose(
            predictions["negative_evidence"],
            predictions["negative_class_evidence"],
            atol=2e-4
        )
    ),
    "stored_positive_column_matches_negative_alpha": bool(
        np.allclose(
            predictions["positive_evidence"],
            predictions["negative_class_evidence"],
            atol=2e-4
        )
    ),
    "stored_negative_column_matches_positive_alpha": bool(
        np.allclose(
            predictions["negative_evidence"],
            predictions["positive_class_evidence"],
            atol=2e-4
        )
    ),
    "corrected_evidence_reconstructs_total": bool(
        np.allclose(
            predictions["corrected_evidence_sum"],
            predictions["total_evidence"],
            atol=2e-4
        )
    )
}

with open(
    OUTPUT / "step20j_evidence_column_integrity.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(evidence_check, f, indent=4)

print("\nEvidence column integrity:")
print(json.dumps(evidence_check, indent=4))

# ---------------------------------------------------------------------
# 4. PER-FOLD PROBABILITY SUMMARY
# ---------------------------------------------------------------------
fold_probability_rows = []

for fold in range(1, 6):
    df = predictions[predictions["fold"] == fold]

    pos = df[df["label"] == 1]["probability_positive"]
    neg = df[df["label"] == 0]["probability_positive"]

    fold_probability_rows.append({
        "fold": fold,
        "patients": len(df),
        "positive_patients": int((df["label"] == 1).sum()),
        "negative_patients": int((df["label"] == 0).sum()),
        "positive_probability_min": pos.min(),
        "positive_probability_q25": pos.quantile(0.25),
        "positive_probability_median": pos.median(),
        "positive_probability_mean": pos.mean(),
        "positive_probability_q75": pos.quantile(0.75),
        "positive_probability_max": pos.max(),
        "negative_probability_min": neg.min(),
        "negative_probability_median": neg.median(),
        "negative_probability_mean": neg.mean(),
        "negative_probability_max": neg.max(),
        "positive_cases_above_0_5": int((pos >= 0.5).sum()),
        "positive_cases_below_0_5": int((pos < 0.5).sum()),
        "negative_cases_above_0_5": int((neg >= 0.5).sum()),
        "negative_cases_below_0_5": int((neg < 0.5).sum()),
        "minimum_positive_vs_maximum_negative_gap": (
            pos.min() - neg.max()
        )
    })

fold_probability = pd.DataFrame(fold_probability_rows)

fold_probability.to_csv(
    OUTPUT / "step20j_fold_probability_distributions.csv",
    index=False
)

print("\nSECTION 4 — PER-FOLD PROBABILITY SUMMARY")
print(fold_probability.round(6).to_string(index=False))

# ---------------------------------------------------------------------
# 5. POOLED AND FOLD METRICS AT THE EXISTING 0.5 THRESHOLD
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 5 — EXISTING 0.5 OPERATING POINT")
print("=" * 90)

metric_rows = []

for fold in [1, 2, 3, 4, 5, "POOLED"]:
    df = (
        predictions
        if fold == "POOLED"
        else predictions[predictions["fold"] == fold]
    )

    y = df["label"].to_numpy(dtype=int)
    p = df["probability_positive"].to_numpy(dtype=float)
    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    metric_rows.append({
        "fold": fold,
        "patients": len(df),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "roc_auc": roc_auc_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))
    })

metrics = pd.DataFrame(metric_rows)

metrics.to_csv(
    OUTPUT / "step20j_existing_threshold_metrics.csv",
    index=False
)

print(metrics.round(6).to_string(index=False))

# ---------------------------------------------------------------------
# 6. COHORT-STRATIFIED PROBABILITY SUMMARY
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 6 — COHORT-STRATIFIED PROBABILITIES")
print("=" * 90)

cohort_summary = (
    predictions
    .groupby(["cohort", "label"])
    .agg(
        patients=("patient_id", "count"),
        mean_positive_probability=("probability_positive", "mean"),
        median_positive_probability=("probability_positive", "median"),
        min_positive_probability=("probability_positive", "min"),
        max_positive_probability=("probability_positive", "max"),
        mean_negative_evidence=("negative_class_evidence", "mean"),
        mean_positive_evidence=("positive_class_evidence", "mean"),
        mean_total_evidence=("total_evidence", "mean")
    )
    .reset_index()
)

cohort_summary.to_csv(
    OUTPUT / "step20j_cohort_probability_summary.csv",
    index=False
)

print(cohort_summary.round(6).to_string(index=False))

# ---------------------------------------------------------------------
# 7. FINAL REPORT
# ---------------------------------------------------------------------
report = {
    "step": "20J-B",
    "status": "ANALYSIS_COMPLETED",
    "patient_count": len(predictions),
    "fold_count": 5,
    "existing_threshold": 0.5,
    "checkpoint_selection": selection.to_dict(orient="records"),
    "evidence_column_integrity": evidence_check,
    "important_limitations": [
        "Internal validation predictions were not saved separately.",
        "Held-out OOF predictions were not used for threshold tuning.",
        "No new threshold was selected.",
        "No checkpoints or original predictions were modified.",
        "Primary cohort source-label confounding remains."
    ]
}

with open(
    OUTPUT / "step20j_b_final_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4, default=str)

print("\n" + "=" * 90)
print("STEP 20J-B FINAL STATUS")
print("=" * 90)
print(f"Output directory: {OUTPUT}")
print("STATUS: ANALYSIS_COMPLETED")
print("Original Step 20H files remain unchanged.")
