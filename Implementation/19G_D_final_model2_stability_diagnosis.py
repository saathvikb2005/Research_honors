
from pathlib import Path
import json
import csv
from datetime import datetime

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

OUT = (
    ROOT
    / "results"
    / "model_development"
    / "step19g_d_model2_stability_diagnosis"
)
OUT.mkdir(parents=True, exist_ok=True)

# Findings consolidated from the completed and verified
# Steps 19G-A, 19G-B, 19G-C1, 19G-C2A and 19G-C2B.

fold5_history = [
    {"epoch": 1, "train_loss": 0.987394, "val_loss": 0.979962, "val_accuracy": 0.6667},
    {"epoch": 2, "train_loss": 0.775082, "val_loss": 0.511797, "val_accuracy": 0.7333},
    {"epoch": 3, "train_loss": 0.250597, "val_loss": 0.827215, "val_accuracy": 0.8667},
    {"epoch": 4, "train_loss": 0.057588, "val_loss": 0.376400, "val_accuracy": 0.8667},
    {"epoch": 5, "train_loss": 0.120219, "val_loss": 2.159691, "val_accuracy": 0.8667},
    {"epoch": 6, "train_loss": 0.015344, "val_loss": 4.783573, "val_accuracy": 0.3333},
    {"epoch": 7, "train_loss": 0.001211, "val_loss": 2.231034, "val_accuracy": 0.8667},
    {"epoch": 8, "train_loss": 0.000873, "val_loss": 5.783143, "val_accuracy": 0.8000},
    {"epoch": 9, "train_loss": 0.000635, "val_loss": 4.426545, "val_accuracy": 0.6000},
]

validation_metrics = [
    {
        "fold": 1, "best_epoch": 10, "accuracy": 1.0000,
        "balanced_accuracy": 1.00, "sensitivity": 1.00,
        "specificity": 1.00, "brier": 0.0000252,
        "log_loss": 0.001323, "errors": 0
    },
    {
        "fold": 2, "best_epoch": 11, "accuracy": 1.0000,
        "balanced_accuracy": 1.00, "sensitivity": 1.00,
        "specificity": 1.00, "brier": 0.0000000,
        "log_loss": 0.00000779, "errors": 0
    },
    {
        "fold": 3, "best_epoch": 8, "accuracy": 1.0000,
        "balanced_accuracy": 1.00, "sensitivity": 1.00,
        "specificity": 1.00, "brier": 0.004382,
        "log_loss": 0.020214, "errors": 0
    },
    {
        "fold": 4, "best_epoch": 9, "accuracy": 0.9333,
        "balanced_accuracy": 0.95, "sensitivity": 1.00,
        "specificity": 0.90, "brier": 0.041425,
        "log_loss": 0.110917, "errors": 1
    },
    {
        "fold": 5, "best_epoch": 4, "accuracy": 0.8667,
        "balanced_accuracy": 0.85, "sensitivity": 0.80,
        "specificity": 0.90, "brier": 0.121273,
        "log_loss": 0.376400, "errors": 2
    },
]

fold5_validation_errors = [
    {
        "patient_id": "C3N_00511",
        "cohort": "CPTAC",
        "true_label": 1,
        "probability": 0.103372,
        "prediction": 0,
        "error_type": "False negative",
    },
    {
        "patient_id": "PANCREAS_0079",
        "cohort": "TCIA",
        "true_label": 0,
        "probability": 0.924955,
        "prediction": 1,
        "error_type": "False positive",
    },
]

fold5_outer_test = {
    "patients": 24,
    "accuracy": 0.75,
    "balanced_accuracy": 0.78125,
    "sensitivity": 0.875,
    "specificity": 0.6875,
    "brier": 0.17439,
    "log_loss": 0.53840,
    "TN": 11,
    "FP": 5,
    "FN": 1,
    "TP": 7,
    "errors": 6,
    "new_errors_vs_model1": 5,
}

validation_split = {
    "fold5_train_pool": 98,
    "fold5_training_patients": 83,
    "fold5_validation_patients": 15,
    "fold5_outer_test_patients": 24,
    "validation_positive_cptac": 5,
    "validation_negative_tcia": 10,
    "validation_errors": 2,
    "all_folds_validation_patients": 75,
    "all_folds_validation_composition": "5 CPTAC positives and 10 TCIA negatives per fold",
    "split_method": "train_test_split(test_size=0.15, random_state=42+fold, stratify=label)",
}

fold5_validation_cohort_performance = {
    "CPTAC": {"correct": 4, "total": 5},
    "TCIA": {"correct": 9, "total": 10},
}

training_divergence = {
    "best_epoch": 4,
    "best_validation_loss": 0.37639969,
    "training_loss_at_best_epoch": 0.057588,
    "train_validation_gap_at_best": 0.318811,
    "final_epoch": 9,
    "final_training_loss": 0.000635,
    "final_validation_loss": 4.426545,
    "final_train_validation_gap": 4.42591,
    "maximum_post_best_validation_loss": 5.783143,
    "mean_post_best_validation_loss": 3.876797,
    "validation_loss_increase_from_best": 4.050146,
    "validation_loss_percentage_increase": 1076.02,
    "post_best_epochs_with_higher_validation_loss": 5,
}

other_folds = {
    "mean_best_validation_loss": 0.0331155,
    "mean_best_epoch": 9.5,
    "mean_final_validation_loss": 0.2974106,
    "mean_final_train_validation_gap": 0.2972769,
}

diagnosis = {
    "step": "19G-D",
    "title": "Final Model 2 Training Stability Diagnosis",
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "status": "COMPLETED",
    "evidence_steps": [
        "19G-A: Training artifact inspection",
        "19G-B: Epoch stability analysis",
        "19G-C1: Validation split procedure inspection",
        "19G-C2A: Exact validation split reconstruction",
        "19G-C2B: Validation checkpoint analysis",
    ],
    "fold5_history": fold5_history,
    "validation_metrics": validation_metrics,
    "fold5_validation_errors": fold5_validation_errors,
    "fold5_outer_test": fold5_outer_test,
    "validation_split": validation_split,
    "fold5_validation_cohort_performance": fold5_validation_cohort_performance,
    "training_divergence": training_divergence,
    "other_folds": other_folds,
    "interpretation": {
        "primary_finding": (
            "Fold 5 demonstrates pronounced train-validation divergence. "
            "Training loss approaches zero while validation loss increases "
            "substantially after the selected best checkpoint."
        ),
        "early_generalization_finding": (
            "At the selected best checkpoint, Fold 5 already has two "
            "high-confidence validation errors: one CPTAC false negative "
            "and one TCIA false positive."
        ),
        "outer_test_finding": (
            "Fold 5 has six outer-test errors, including five false positives "
            "among TCIA controls and one false negative among CPTAC positives."
        ),
        "split_composition_finding": (
            "The reconstructed validation split follows the same class and "
            "cohort composition as the other folds. Simple validation "
            "class-imbalance is therefore not supported as the explanation."
        ),
        "causal_limit": (
            "The observations are consistent with overfitting or optimization "
            "instability, but do not establish a single cause. Fold-specific "
            "data characteristics and source-related differences may also "
            "contribute."
        ),
    },
    "research_limitations": [
        "CPTAC positives and TCIA negatives are completely source-label confounded.",
        "The primary cohort cannot establish disease-specific discrimination independently of source.",
        "The five fold models have overlapping training sets and are correlated.",
        "Pancreas-mask availability may limit deployment applicability of Model 2.",
        "The validation and outer-test results do not establish clinical reliability.",
        "The current evidence does not prove that anatomical input caused the Fold 5 errors.",
    ],
    "decision": {
        "preserve_original_model2": True,
        "preserve_original_checkpoints": True,
        "preserve_original_predictions": True,
        "change_original_learning_rate": False,
        "change_original_dropout": False,
        "change_original_architecture": False,
        "retrain_original_folds": False,
        "model2_status": "Retain as an experimental comparison model",
        "model1_status": "Retain as the current baseline",
        "next_action": (
            "Complete Step 19H evidence consolidation. If a stability "
            "experiment is justified afterward, conduct it as a separately "
            "named experiment with new outputs and unchanged original artifacts."
        ),
    },
}

decision_rows = [
    [
        "Fold 5 train-validation divergence",
        "Train loss 0.057588 at best epoch and 0.000635 at final epoch; "
        "validation loss rises from 0.376400 to 4.426545.",
        "Strong evidence of train-validation divergence.",
        "Do not treat late training performance as generalization evidence."
    ],
    [
        "Validation errors at best checkpoint",
        "One CPTAC false negative and one TCIA false positive.",
        "Fold 5 generalization weakness is present before late-epoch deterioration.",
        "Investigate separately; do not assume late overfitting explains every error."
    ],
    [
        "Validation split composition",
        "Five CPTAC positives and ten TCIA negatives in every fold.",
        "Simple class/cohort count imbalance is not supported as the explanation.",
        "Retain the original stratified split."
    ],
    [
        "Fold 5 outer-test performance",
        "Six errors among 24 patients; five false positives and one false negative.",
        "Poorer Fold 5 generalization, especially TCIA specificity.",
        "Report fold-dependent performance transparently."
    ],
    [
        "Causal explanation",
        "Training divergence, validation errors, and outer-test errors coexist.",
        "Overfitting/optimization instability is plausible but not proven as the sole cause.",
        "Avoid causal claims without controlled experiments."
    ],
    [
        "Model 2 overall status",
        "Paired comparison did not establish statistically supported overall improvement over Model 1.",
        "Model 2 remains an experimental comparison model.",
        "Keep Model 1 as baseline; preserve Model 2 artifacts."
    ],
    [
        "Next research action",
        "Stability evidence consolidated; original experiment preserved.",
        "A separate controlled experiment may be considered.",
        "Complete Step 19H before deciding the next architecture or training intervention."
    ],
]

# Write JSON
json_path = OUT / "model2_stability_diagnosis.json"
json_path.write_text(
    json.dumps(diagnosis, indent=4),
    encoding="utf-8"
)

# Write decision CSV
csv_path = OUT / "model2_stability_decision.csv"
with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["Evidence area", "Observed evidence", "Interpretation", "Decision"])
    writer.writerows(decision_rows)

# Write Markdown report
md_path = OUT / "model2_stability_diagnosis.md"

lines = [
    "# Step 19G-D — Final Model 2 Training Stability Diagnosis",
    "",
    f"**Generated:** {diagnosis['generated_at']}",
    "",
    "**Status:** COMPLETED",
    "",
    "## 1. Objective",
    "",
    "Consolidate the completed 19G investigations to determine whether "
    "Model 2 Fold 5 exhibits evidence of training instability and whether "
    "a separate controlled stability experiment is justified.",
    "",
    "No model was retrained, no inference was rerun, and no original "
    "checkpoint, prediction, dataset, or fold assignment was modified.",
    "",
    "## 2. Fold 5 epoch history",
    "",
    "| Epoch | Training loss | Validation loss | Validation accuracy |",
    "|---:|---:|---:|---:|",
]

for row in fold5_history:
    lines.append(
        f"| {row['epoch']} | {row['train_loss']:.6f} | "
        f"{row['val_loss']:.6f} | {row['val_accuracy']:.4f} |"
    )

lines += [
    "",
    "## 3. Training-validation divergence",
    "",
    f"- Best checkpoint: epoch {training_divergence['best_epoch']}.",
    f"- Best validation loss: {training_divergence['best_validation_loss']:.6f}.",
    f"- Training loss at best epoch: {training_divergence['training_loss_at_best_epoch']:.6f}.",
    f"- Final training loss: {training_divergence['final_training_loss']:.6f}.",
    f"- Final validation loss: {training_divergence['final_validation_loss']:.6f}.",
    f"- Final train-validation gap: {training_divergence['final_train_validation_gap']:.6f}.",
    f"- Validation loss increased by {training_divergence['validation_loss_percentage_increase']:.2f}% from its best value.",
    "- All five epochs after the best checkpoint had higher validation loss.",
    "",
    "These findings demonstrate pronounced train-validation divergence. "
    "They are consistent with overfitting or optimization instability, "
    "but do not prove a single causal mechanism.",
    "",
    "## 4. Validation checkpoint findings",
    "",
    "| Fold | Best epoch | Accuracy | Balanced accuracy | Sensitivity | Specificity | Brier | Log loss | Errors |",
    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]

for row in validation_metrics:
    lines.append(
        f"| {row['fold']} | {row['best_epoch']} | {row['accuracy']:.4f} | "
        f"{row['balanced_accuracy']:.4f} | {row['sensitivity']:.4f} | "
        f"{row['specificity']:.4f} | {row['brier']:.6f} | "
        f"{row['log_loss']:.6f} | {row['errors']} |"
    )

lines += [
    "",
    "### Fold 5 validation errors",
    "",
    "| Patient | Cohort | True label | Probability | Prediction | Error |",
    "|---|---|---:|---:|---:|---:|",
]

for row in fold5_validation_errors:
    lines.append(
        f"| {row['patient_id']} | {row['cohort']} | {row['true_label']} | "
        f"{row['probability']:.6f} | {row['prediction']} | {row['error_type']} |"
    )

lines += [
    "",
    "The two high-confidence validation errors indicate that Fold 5's "
    "generalization weakness was already visible at its selected checkpoint.",
    "",
    "## 5. Validation split reconstruction",
    "",
    "- The original split procedure was reconstructed using the original row order, "
    "seed 42, fold-specific random state, and label stratification.",
    "- Each fold had 15 validation records: five CPTAC positives and ten TCIA negatives.",
    "- Fold 5 had 83 training patients, 15 validation patients, and 24 outer-test patients.",
    "- The reconstructed validation losses matched the saved best validation losses "
    "to numerical precision.",
    "- All original checkpoint hashes remained unchanged.",
    "",
    "The validation split composition does not support simple class-count imbalance "
    "as the explanation for Fold 5's weaker results.",
    "",
    "## 6. Fold 5 outer-test findings",
    "",
    f"- Test patients: {fold5_outer_test['patients']}",
    f"- Accuracy: {fold5_outer_test['accuracy']:.4f}",
    f"- Balanced accuracy: {fold5_outer_test['balanced_accuracy']:.4f}",
    f"- Sensitivity: {fold5_outer_test['sensitivity']:.4f}",
    f"- Specificity: {fold5_outer_test['specificity']:.4f}",
    f"- Confusion matrix: TN={fold5_outer_test['TN']}, FP={fold5_outer_test['FP']}, "
    f"FN={fold5_outer_test['FN']}, TP={fold5_outer_test['TP']}.",
    f"- Total errors: {fold5_outer_test['errors']}.",
    f"- Five of the six errors were new errors relative to Model 1.",
    "",
    "The five false positives among TCIA controls indicate particularly weak "
    "Fold 5 specificity on this cohort.",
    "",
    "## 7. Final interpretation",
    "",
    "1. Fold 5 exhibits pronounced train-validation divergence.",
    "2. Fold 5 already has two high-confidence validation errors at its best checkpoint.",
    "3. The validation split has the same class/cohort composition as the other folds.",
    "4. Fold 5's outer-test results show six errors, including five TCIA false positives.",
    "5. Overfitting or optimization instability is plausible, but fold-specific data "
    "characteristics and source-related differences may also contribute.",
    "",
    "## 8. Research limitations",
    "",
]

for item in diagnosis["research_limitations"]:
    lines.append(f"- {item}")

lines += [
    "",
    "## 9. Research decision",
    "",
    "- Preserve the original Model 2 checkpoints and predictions.",
    "- Do not modify the original learning rate, dropout, architecture, or training protocol.",
    "- Retain Model 1 as the current baseline.",
    "- Retain Model 2 as an experimental comparison model.",
    "- Complete Step 19H before selecting further model-development interventions.",
    "- If stability experiments are conducted, create a separately named experiment "
    "with new outputs.",
    "",
    "## 10. Conclusion",
    "",
    "The evidence supports classifying Model 2 as fold-dependent and showing "
    "a clear training-stability concern in Fold 5. The findings justify "
    "careful consideration of a separate controlled stability experiment, "
    "but do not justify changing or replacing the original experiment. "
    "No claim of improved PDAC-specific or clinical reliability is supported "
    "by these results because the primary cohort has complete source-label confounding.",
    "",
    "**Step 19G-D: COMPLETED.**",
]

md_path.write_text("\n".join(lines), encoding="utf-8")

print("=" * 72)
print("STEP 19G-D — FINAL MODEL 2 STABILITY DIAGNOSIS")
print("=" * 72)
print("Status: COMPLETED")
print(f"Output directory: {OUT}")
print()
print("Generated files:")
print(f"1. {md_path.name}")
print(f"2. {json_path.name}")
print(f"3. {csv_path.name}")
print()
print("Key findings:")
print("- Fold 5 has pronounced train-validation divergence.")
print("- Two high-confidence errors already exist at the best validation checkpoint.")
print("- Fold 5 outer test has 6 errors, including 5 TCIA false positives.")
print("- Simple validation class-count imbalance is not supported.")
print("- Original checkpoints and predictions remain untouched.")
print()
print("Decision: Preserve original Model 2; complete Step 19H next.")
