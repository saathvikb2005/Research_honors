
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# STEP 19G-B — EPOCH-LEVEL TRAINING STABILITY
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

TRAIN_DIR = (
    ROOT / "results/model_development"
    / "step19d_model2_training"
)

OUTPUT_DIR = (
    ROOT / "results/model_development"
    / "step19g_model2_training_stability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 78)
print("STEP 19G-B — MODEL 2 EPOCH STABILITY ANALYSIS")
print("=" * 78)


# ============================================================
# 1. LOAD ALL FIVE TRAINING HISTORIES
# ============================================================

histories = []

for fold in range(1, 6):

    path = (
        TRAIN_DIR / f"fold_{fold}"
        / "training_history.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "fold",
        "epoch",
        "train_loss",
        "validation_loss",
        "validation_accuracy",
        "best_validation_loss",
        "best_epoch",
        "improved",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Fold {fold} missing columns: {missing}"
        )

    df["fold"] = fold

    histories.append(df)

history = pd.concat(
    histories,
    ignore_index=True
)

history = history.sort_values(
    ["fold", "epoch"]
).reset_index(drop=True)

if history.duplicated(["fold", "epoch"]).any():
    raise ValueError("Duplicate fold-epoch records.")

history.to_csv(
    OUTPUT_DIR / "all_folds_epoch_history.csv",
    index=False,
)

print("\nHISTORY VALIDATION: PASS")
print("Total epoch records:", len(history))


# ============================================================
# 2. CALCULATE EPOCH-LEVEL DIAGNOSTICS
# ============================================================

history["loss_gap"] = (
    history["validation_loss"] - history["train_loss"]
)

history["validation_loss_change"] = (
    history.groupby("fold")["validation_loss"].diff()
)

history["validation_loss_change_percent"] = (
    history.groupby("fold")["validation_loss"]
    .pct_change() * 100
)

history["train_loss_change"] = (
    history.groupby("fold")["train_loss"].diff()
)

history["validation_accuracy_change"] = (
    history.groupby("fold")["validation_accuracy"].diff()
)

history.to_csv(
    OUTPUT_DIR / "epoch_level_stability_metrics.csv",
    index=False,
)


# ============================================================
# 3. FOLD-LEVEL TRAINING SUMMARY
# ============================================================

fold_summaries = []

for fold, group in history.groupby("fold"):

    group = group.sort_values("epoch").reset_index(drop=True)

    best_idx = group["validation_loss"].idxmin()
    best_row = group.loc[best_idx]
    last_row = group.iloc[-1]

    best_epoch = int(best_row["epoch"])

    best_validation_loss = float(
        best_row["validation_loss"]
    )

    final_validation_loss = float(
        last_row["validation_loss"]
    )

    best_train_loss = float(
        best_row["train_loss"]
    )

    final_train_loss = float(
        last_row["train_loss"]
    )

    later_rows = group[
        group["epoch"] > best_epoch
    ]

    if len(later_rows):

        post_best_max = float(
            later_rows["validation_loss"].max()
        )

        post_best_mean = float(
            later_rows["validation_loss"].mean()
        )

        post_best_increases = int(
            (
                later_rows["validation_loss"]
                > best_validation_loss
            ).sum()
        )

    else:

        post_best_max = None
        post_best_mean = None
        post_best_increases = 0

    fold_summaries.append({

        "fold": int(fold),

        "epochs_completed": int(len(group)),

        "best_epoch": best_epoch,

        "best_validation_loss": best_validation_loss,

        "best_train_loss": best_train_loss,

        "best_loss_gap": (
            best_validation_loss - best_train_loss
        ),

        "best_validation_accuracy": float(
            best_row["validation_accuracy"]
        ),

        "final_train_loss": final_train_loss,

        "final_validation_loss": final_validation_loss,

        "final_validation_accuracy": float(
            last_row["validation_accuracy"]
        ),

        "final_loss_gap": (
            final_validation_loss - final_train_loss
        ),

        "validation_loss_after_best_max": post_best_max,

        "validation_loss_after_best_mean": post_best_mean,

        "epochs_after_best": int(len(later_rows)),

        "post_best_epochs_above_best_loss": (
            post_best_increases
        ),

        "validation_loss_increase_from_best": (
            final_validation_loss - best_validation_loss
        ),

        "validation_loss_increase_percent_from_best": (
            (
                (final_validation_loss - best_validation_loss)
                / best_validation_loss
            ) * 100
            if best_validation_loss > 0 else None
        ),

        "minimum_train_loss": float(
            group["train_loss"].min()
        ),

        "maximum_validation_loss": float(
            group["validation_loss"].max()
        ),

        "mean_validation_accuracy": float(
            group["validation_accuracy"].mean()
        ),
    })


fold_summary = pd.DataFrame(fold_summaries)

fold_summary.to_csv(
    OUTPUT_DIR / "fold_training_stability_summary.csv",
    index=False,
)


# ============================================================
# 4. FOLD 5 DETAILED EPOCH INVESTIGATION
# ============================================================

fold5 = history[
    history["fold"] == 5
].copy()

fold5 = fold5.sort_values("epoch")

fold5.to_csv(
    OUTPUT_DIR / "fold5_detailed_epoch_analysis.csv",
    index=False,
)

fold5_summary = fold_summary[
    fold_summary["fold"] == 5
].iloc[0].to_dict()

print("\n" + "=" * 78)
print("FOLD 5 EPOCH HISTORY")
print("=" * 78)

print(
    fold5[
        [
            "epoch",
            "train_loss",
            "validation_loss",
            "validation_accuracy",
            "best_validation_loss",
            "best_epoch",
            "improved",
        ]
    ].to_string(index=False)
)

print("\nFOLD 5 SUMMARY")
print(
    json.dumps(
        fold5_summary,
        indent=4,
        default=str
    )
)


# ============================================================
# 5. COMPARE FOLD 5 WITH OTHER FOLDS
# ============================================================

other_folds = fold_summary[
    fold_summary["fold"] != 5
]

comparison = {

    "fold5_best_validation_loss": float(
        fold5_summary["best_validation_loss"]
    ),

    "other_folds_mean_best_validation_loss": float(
        other_folds["best_validation_loss"].mean()
    ),

    "fold5_best_epoch": int(
        fold5_summary["best_epoch"]
    ),

    "other_folds_mean_best_epoch": float(
        other_folds["best_epoch"].mean()
    ),

    "fold5_best_loss_gap": float(
        fold5_summary["best_loss_gap"]
    ),

    "other_folds_mean_best_loss_gap": float(
        other_folds["best_loss_gap"].mean()
    ),

    "fold5_final_validation_loss": float(
        fold5_summary["final_validation_loss"]
    ),

    "other_folds_mean_final_validation_loss": float(
        other_folds["final_validation_loss"].mean()
    ),

    "fold5_final_loss_gap": float(
        fold5_summary["final_loss_gap"]
    ),

    "other_folds_mean_final_loss_gap": float(
        other_folds["final_loss_gap"].mean()
    ),
}

with open(
    OUTPUT_DIR / "fold5_vs_other_folds.json",
    "w",
    encoding="utf-8",
) as f:

    json.dump(comparison, f, indent=4)


# ============================================================
# 6. LOAD TEST METRICS AND JOIN TRAINING SUMMARY
# ============================================================

results_path = (
    TRAIN_DIR / "five_fold_training_results.csv"
)

if not results_path.exists():
    raise FileNotFoundError(results_path)

test_results = pd.read_csv(results_path)

combined_summary = fold_summary.merge(
    test_results,
    on="fold",
    how="left",
    suffixes=("", "_test"),
    validate="one_to_one",
)

combined_summary.to_csv(
    OUTPUT_DIR / "training_and_test_performance_comparison.csv",
    index=False,
)


# ============================================================
# 7. GENERATE TRAINING AND VALIDATION LOSS PLOT
# ============================================================

plt.figure(figsize=(11, 7))

for fold in range(1, 6):

    group = history[
        history["fold"] == fold
    ]

    plt.plot(
        group["epoch"],
        group["train_loss"],
        marker="o",
        label=f"Fold {fold} Training",
    )

    plt.plot(
        group["epoch"],
        group["validation_loss"],
        marker="x",
        linestyle="--",
        label=f"Fold {fold} Validation",
    )

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model 2 — Training and Validation Loss by Fold")
plt.legend(ncol=2)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "all_folds_training_validation_loss.png",
    dpi=200,
)

plt.close()


# ============================================================
# 8. GENERATE FOLD 5 LOSS PLOT
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    fold5["epoch"],
    fold5["train_loss"],
    marker="o",
    label="Training Loss",
)

plt.plot(
    fold5["epoch"],
    fold5["validation_loss"],
    marker="x",
    label="Validation Loss",
)

best_epoch = int(
    fold5.loc[
        fold5["validation_loss"].idxmin(),
        "epoch"
    ]
)

plt.axvline(
    best_epoch,
    linestyle="--",
    label=f"Best Epoch: {best_epoch}",
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model 2 — Fold 5 Training Stability")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fold5_training_validation_loss.png",
    dpi=200,
)

plt.close()


# ============================================================
# 9. GENERATE VALIDATION ACCURACY PLOT
# ============================================================

plt.figure(figsize=(10, 6))

for fold in range(1, 6):

    group = history[
        history["fold"] == fold
    ]

    plt.plot(
        group["epoch"],
        group["validation_accuracy"],
        marker="o",
        label=f"Fold {fold}",
    )

plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Model 2 — Validation Accuracy by Fold")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "all_folds_validation_accuracy.png",
    dpi=200,
)

plt.close()


# ============================================================
# 10. GENERATE FINAL REPORT
# ============================================================

summary = {

    "step": "19G-B",

    "status": "PASS",

    "folds_analyzed": 5,

    "total_epoch_records": int(len(history)),

    "fold_summaries": fold_summaries,

    "fold5_comparison": comparison,

    "important_limitations": [
        "Training history describes optimization behaviour only.",
        "A validation-loss spike does not independently prove overfitting.",
        "Fold 5 test performance must not be used for model selection.",
        "Source-label confounding remains unresolved.",
        "The validation sets are small.",
        "No training or checkpoint files were modified.",
    ],

    "outputs": [
        "all_folds_epoch_history.csv",
        "epoch_level_stability_metrics.csv",
        "fold_training_stability_summary.csv",
        "fold5_detailed_epoch_analysis.csv",
        "fold5_vs_other_folds.json",
        "training_and_test_performance_comparison.csv",
        "all_folds_training_validation_loss.png",
        "fold5_training_validation_loss.png",
        "all_folds_validation_accuracy.png",
    ],

    "original_checkpoints_modified": False,

    "original_histories_modified": False,

    "original_predictions_modified": False,
}

with open(
    OUTPUT_DIR / "step19g_b_summary.json",
    "w",
    encoding="utf-8",
) as f:

    json.dump(summary, f, indent=4)


# ============================================================
# 11. CONSOLE REPORT
# ============================================================

print("\n" + "=" * 78)
print("STEP 19G-B — FINAL STABILITY SUMMARY")
print("=" * 78)

print("\nFOLD-LEVEL TRAINING SUMMARY")

print(
    fold_summary[
        [
            "fold",
            "epochs_completed",
            "best_epoch",
            "best_validation_loss",
            "best_loss_gap",
            "final_validation_loss",
            "final_loss_gap",
            "validation_loss_increase_percent_from_best",
        ]
    ].to_string(index=False)
)

print("\nFOLD 5 VS OTHER FOLDS")

print(
    json.dumps(
        comparison,
        indent=4
    )
)

print("\nTRAINING AND TEST PERFORMANCE")

print(
    combined_summary[
        [
            "fold",
            "best_epoch",
            "best_validation_loss",
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "brier_score",
            "log_loss",
        ]
    ].to_string(index=False)
)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nOriginal checkpoints modified: NO")
print("Original histories modified: NO")
print("Original predictions modified: NO")

print("\nSTEP 19G-B: PASS")
