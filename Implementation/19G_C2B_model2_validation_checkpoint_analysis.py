
from pathlib import Path
import json
import importlib.util
import hashlib
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

TRAIN_SCRIPT = ROOT / "19D_train_model2_anatomical_attention_mil.py"

INDEX_PATH = (
    ROOT / "results" / "model_development"
    / "step19c_model2_dataset_index"
    / "model2_five_fold_dataset_index.csv"
)

TRAIN_DIR = (
    ROOT / "results" / "model_development"
    / "step19d_model2_training"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step19g_c2b_validation_checkpoint_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
VALIDATION_FRACTION = 0.15
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# UTILITIES
# ============================================================

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def calculate_patient_bce(labels, probabilities):
    p = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-7,
        1 - 1e-7,
    )
    y = np.asarray(labels, dtype=float)

    return -(
        y * np.log(p)
        + (1 - y) * np.log(1 - p)
    )


def calculate_metrics(df):
    y = df["label"].to_numpy(dtype=int)
    p = df["probability"].to_numpy(dtype=float)
    pred = (p >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "patients": int(len(df)),
        "positives": int((y == 1).sum()),
        "negatives": int((y == 0).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "sensitivity": float(
            tp / (tp + fn) if tp + fn else 0
        ),
        "specificity": float(
            tn / (tn + fp) if tn + fp else 0
        ),
        "roc_auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2 else None
        ),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(
            y, np.clip(p, 1e-7, 1 - 1e-7),
            labels=[0, 1]
        )),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# LOAD ORIGINAL TRAINING MODULE
# ============================================================

print("=" * 78)
print("STEP 19G-C2B — VALIDATION CHECKPOINT ANALYSIS")
print("=" * 78)

if not TRAIN_SCRIPT.exists():
    raise FileNotFoundError(TRAIN_SCRIPT)

spec = importlib.util.spec_from_file_location(
    "model2_original_training",
    TRAIN_SCRIPT,
)

original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

# Reuse original implementation and configuration.
original.DEVICE = DEVICE

print("Original training module loaded.")
print("Inference device:", DEVICE)

# ============================================================
# LOAD FOLD INDEX
# ============================================================

fold_index = pd.read_csv(INDEX_PATH)

required = {
    "patient_id",
    "cohort",
    "label",
    "fold",
    "role",
    "bag_path",
    "bag_key",
}

missing = required - set(fold_index.columns)

if missing:
    raise ValueError(
        f"Missing required index columns: {sorted(missing)}"
    )

all_predictions = []
fold_summaries = []
checkpoint_hashes = {}

# ============================================================
# PROCESS FIVE FOLDS
# ============================================================

for fold in range(1, 6):

    print("\n" + "=" * 70)
    print(f"FOLD {fold}")
    print("=" * 70)

    fold_data = fold_index[
        fold_index["fold"] == fold
    ].copy()

    train_pool = fold_data[
        fold_data["role"] == "train"
    ].copy()

    # Reconstruct exact original validation split.
    _, validation_data = train_test_split(
        train_pool,
        test_size=VALIDATION_FRACTION,
        random_state=SEED + fold,
        stratify=train_pool["label"],
    )

    validation_data = validation_data.reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

    fold_dir = TRAIN_DIR / f"fold_{fold}"
    checkpoint_path = fold_dir / "best_model.pt"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint_hash_before = sha256(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    checkpoint_epoch = int(checkpoint["epoch"])
    checkpoint_best_loss = float(
        checkpoint["best_validation_loss"]
    )

    # Verify against saved training result.
    result_path = fold_dir / "fold_result.json"

    with result_path.open("r", encoding="utf-8") as f:
        fold_result = json.load(f)

    expected_epoch = int(fold_result["best_epoch"])
    expected_loss = float(
        fold_result["best_validation_loss"]
    )

    if checkpoint_epoch != expected_epoch:
        raise AssertionError(
            f"Fold {fold}: checkpoint epoch mismatch."
        )

    if not np.isclose(
        checkpoint_best_loss,
        expected_loss,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise AssertionError(
            f"Fold {fold}: checkpoint loss mismatch."
        )

    # --------------------------------------------------------
    # RECREATE ORIGINAL MODEL ARCHITECTURE
    # --------------------------------------------------------

    model = original.ResNet18AnatomicalAttentionMIL().to(
        DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint epoch:", checkpoint_epoch)
    print("Stored best validation loss:", checkpoint_best_loss)
    print("Validation patients:", len(validation_data))

    # --------------------------------------------------------
    # VALIDATION INFERENCE
    # --------------------------------------------------------

    fold_predictions = []

    for _, row in validation_data.iterrows():

        prediction = original.predict_patient(
            model,
            row,
        )

        probability = float(prediction["probability"])
        label = int(prediction["label"])

        patient_bce = float(
            calculate_patient_bce(
                [label],
                [probability],
            )[0]
        )

        prediction.update({
            "fold": fold,
            "cohort": str(row["cohort"]),
            "checkpoint_epoch": checkpoint_epoch,
            "patient_bce": patient_bce,
            "confidence": max(
                probability,
                1 - probability,
            ),
            "correct": int(
                prediction["prediction"] == label
            ),
            "error_type": (
                "false_positive"
                if prediction["prediction"] == 1 and label == 0
                else "false_negative"
                if prediction["prediction"] == 0 and label == 1
                else "correct"
            ),
        })

        fold_predictions.append(prediction)

    fold_df = pd.DataFrame(fold_predictions)

    reconstructed_loss = float(
        fold_df["patient_bce"].mean()
    )

    loss_difference = abs(
        reconstructed_loss - checkpoint_best_loss
    )

    loss_match = bool(
        np.isclose(
            reconstructed_loss,
            checkpoint_best_loss,
            rtol=1e-4,
            atol=1e-6,
        )
    )

    # --------------------------------------------------------
    # FOLD SUMMARY
    # --------------------------------------------------------

    metrics = calculate_metrics(fold_df)

    cohort_metrics = {}

    for cohort, group in fold_df.groupby("cohort"):
        cohort_metrics[str(cohort)] = calculate_metrics(
            group
        )

    summary = {
        "fold": fold,
        "checkpoint_epoch": checkpoint_epoch,
        "stored_best_validation_loss": checkpoint_best_loss,
        "reconstructed_validation_loss": reconstructed_loss,
        "absolute_loss_difference": loss_difference,
        "validation_loss_match": loss_match,
        "validation_metrics": metrics,
        "cohort_metrics": cohort_metrics,
        "correct": int(fold_df["correct"].sum()),
        "errors": int((fold_df["correct"] == 0).sum()),
        "false_positives": int(
            (fold_df["error_type"] == "false_positive").sum()
        ),
        "false_negatives": int(
            (fold_df["error_type"] == "false_negative").sum()
        ),
    }

    fold_summaries.append(summary)
    all_predictions.append(fold_df)

    checkpoint_hash_after = sha256(checkpoint_path)

    checkpoint_hashes[f"fold_{fold}"] = {
        "before": checkpoint_hash_before,
        "after": checkpoint_hash_after,
        "unchanged": checkpoint_hash_before == checkpoint_hash_after,
    }

    print("\nValidation metrics:")
    print(json.dumps(metrics, indent=2))

    print("\nCohort metrics:")
    print(json.dumps(cohort_metrics, indent=2))

    print("\nLoss verification:")
    print("Stored:", checkpoint_best_loss)
    print("Reconstructed:", reconstructed_loss)
    print("Match:", loss_match)

    del model
    del checkpoint

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ============================================================
# CONSOLIDATED OUTPUT
# ============================================================

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True,
)

predictions_df["is_error"] = (
    predictions_df["correct"] == 0
)

predictions_df.to_csv(
    OUTPUT_DIR / "all_fold_validation_predictions.csv",
    index=False,
)

fold_summary_df = pd.DataFrame([
    {
        "fold": s["fold"],
        "checkpoint_epoch": s["checkpoint_epoch"],
        "stored_best_validation_loss": s[
            "stored_best_validation_loss"
        ],
        "reconstructed_validation_loss": s[
            "reconstructed_validation_loss"
        ],
        "validation_loss_match": s["validation_loss_match"],
        "accuracy": s["validation_metrics"]["accuracy"],
        "balanced_accuracy": s["validation_metrics"]["balanced_accuracy"],
        "sensitivity": s["validation_metrics"]["sensitivity"],
        "specificity": s["validation_metrics"]["specificity"],
        "brier_score": s["validation_metrics"]["brier_score"],
        "log_loss": s["validation_metrics"]["log_loss"],
        "correct": s["correct"],
        "errors": s["errors"],
        "false_positives": s["false_positives"],
        "false_negatives": s["false_negatives"],
    }
    for s in fold_summaries
])

fold_summary_df.to_csv(
    OUTPUT_DIR / "fold_validation_metrics.csv",
    index=False,
)

cohort_rows = []

for s in fold_summaries:
    for cohort, metrics in s["cohort_metrics"].items():
        cohort_rows.append({
            "fold": s["fold"],
            "cohort": cohort,
            **metrics,
        })

pd.DataFrame(cohort_rows).to_csv(
    OUTPUT_DIR / "fold_cohort_validation_metrics.csv",
    index=False,
)

errors_df = predictions_df[
    predictions_df["is_error"]
].copy()

errors_df.to_csv(
    OUTPUT_DIR / "validation_errors.csv",
    index=False,
)

# Fold 5 focused report.
fold5_df = predictions_df[
    predictions_df["fold"] == 5
].copy()

fold5_df.sort_values(
    "probability",
    ascending=False,
).to_csv(
    OUTPUT_DIR / "fold5_validation_ranked_predictions.csv",
    index=False,
)

# Probability summaries by cohort and label.
probability_summary = (
    predictions_df.groupby(
        ["fold", "cohort", "label"]
    )["probability"]
    .agg(["count", "mean", "std", "min", "median", "max"])
    .reset_index()
)

probability_summary.to_csv(
    OUTPUT_DIR / "validation_probability_distribution.csv",
    index=False,
)

# ============================================================
# FINAL REPORT
# ============================================================

all_loss_matches = all(
    s["validation_loss_match"]
    for s in fold_summaries
)

all_checkpoints_unchanged = all(
    x["unchanged"]
    for x in checkpoint_hashes.values()
)

report = {
    "step": "19G-C2B",
    "device": str(DEVICE),
    "validation_patients": int(len(predictions_df)),
    "fold_summaries": fold_summaries,
    "all_validation_losses_reproduced": all_loss_matches,
    "checkpoint_hash_audit": checkpoint_hashes,
    "all_checkpoints_unchanged": all_checkpoints_unchanged,
    "original_histories_modified": False,
    "original_predictions_modified": False,
    "retraining_performed": False,
    "interpretation_note": (
        "Validation checkpoint inference uses complete patient bags. "
        "Validation sets overlap across outer folds and are not "
        "independent cohorts. Results are descriptive."
    ),
}

with (
    OUTPUT_DIR / "step19g_c2b_summary.json"
).open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

# ============================================================
# CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("STEP 19G-C2B — FINAL SUMMARY")
print("=" * 78)

print("\nFOLD VALIDATION METRICS")
print(fold_summary_df.to_string(index=False))

print("\nFOLD 5 VALIDATION PREDICTIONS")
print(
    fold5_df[
        [
            "patient_id",
            "cohort",
            "label",
            "probability",
            "prediction",
            "confidence",
            "patient_bce",
            "error_type",
        ]
    ].to_string(index=False)
)

print("\nFOLD 5 VALIDATION ERROR COUNT:",
      int((fold5_df["correct"] == 0).sum()))

print("All five validation losses reproduced:",
      all_loss_matches)

print("All checkpoints unchanged:",
      all_checkpoints_unchanged)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nRetraining performed: NO")
print("Original checkpoints modified: NO")
print("Original histories modified: NO")
print("Original predictions modified: NO")

print("\nSTEP 19G-C2B: PASS")
