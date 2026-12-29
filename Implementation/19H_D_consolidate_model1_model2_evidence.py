
from pathlib import Path
import json
import csv
from datetime import datetime

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")
BASE = ROOT / "results" / "model_development"

OUT = BASE / "step19h_d_model1_model2_consolidation"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# 1. Required evidence verification
# ---------------------------------------------------------

REQUIRED_FILES = [
    "step10_oof_audit/all_122_oof_predictions.csv",
    "step10_oof_audit/step10_oof_audit_summary.json",
    "step11_calibration/pooled_calibration_comparison.csv",
    "step11_calibration/step11_calibration_summary.json",
    "step12_mc_dropout_uncertainty/all_122_mc_dropout_predictions.csv",
    "step12_mc_dropout_uncertainty/selective_prediction_summary.csv",
    "step12_mc_dropout_uncertainty/step12_mc_dropout_summary.json",
    "step13b_msd_external_inference/msd_49_patient_ensemble_predictions.csv",
    "step13b_msd_external_inference/step13b_summary.json",
    "step14a_external_uncertainty_analysis/step14a_summary.json",
    "step14b_patient_uncertainty_case_audit/step14b_summary.json",
    "step14c_attention_distribution_analysis/step14c_summary.json",
    "step14d_joint_uncertainty_attention_analysis/step14d_summary.json",
    "step14e_statistical_robustness_analysis/step14e_summary.json",
    "step19d_model2_training/all_122_oof_predictions.csv",
    "step19d_model2_training/step19d_oof_metrics.json",
    "step19e_model2_oof_audit/model1_vs_model2_metrics.csv",
    "step19e_model2_oof_audit/paired_bootstrap_metric_differences.csv",
    "step19e_model2_oof_audit/step19e_final_summary.json",
    "step19f_model2_error_investigation/step19f_summary.json",
    "step19g_d_model2_stability_diagnosis/model2_stability_diagnosis.json",
]

missing = [f for f in REQUIRED_FILES if not (BASE / f).is_file()]

if missing:
    raise FileNotFoundError(
        "Required evidence files are missing:\n" + "\n".join(missing)
    )

# Check OOF prediction counts
def csv_row_count(relative_path):
    path = BASE / relative_path
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))

m1_rows = csv_row_count(
    "step10_oof_audit/all_122_oof_predictions.csv"
)
m2_rows = csv_row_count(
    "step19d_model2_training/all_122_oof_predictions.csv"
)

if m1_rows != 122 or m2_rows != 122:
    raise ValueError(
        f"Unexpected OOF counts: Model 1={m1_rows}, Model 2={m2_rows}"
    )

# ---------------------------------------------------------
# 2. Architecture comparison
# ---------------------------------------------------------

architectures = {
    "Model 1": {
        "name": "ResNet-18 + Gated Attention MIL",
        "input_channels": 1,
        "input_description": "CT only",
        "feature_dimension": 512,
        "attention_dimension": 128,
        "dropout": 0.25,
        "parameters": 11302210,
        "initialization": "Random initialization",
    },
    "Model 2": {
        "name": "Pancreas Anatomical Context-Enhanced Attention MIL",
        "input_channels": 2,
        "input_description": "CT + pancreas mask",
        "feature_dimension": 512,
        "attention_dimension": 128,
        "dropout": 0.25,
        "parameters": 11305346,
        "initialization": "Random initialization",
    },
}

# ---------------------------------------------------------
# 3. Pooled OOF metrics
# ---------------------------------------------------------

metrics = {
    "Accuracy": {
        "Model 1": 0.918033,
        "Model 2": 0.909836,
    },
    "Balanced accuracy": {
        "Model 1": 0.909226,
        "Model 2": 0.914286,
    },
    "Sensitivity": {
        "Model 1": 0.880952,
        "Model 2": 0.928571,
    },
    "Specificity": {
        "Model 1": 0.937500,
        "Model 2": 0.900000,
    },
    "Precision": {
        "Model 1": 0.880952,
        "Model 2": 0.829787,
    },
    "F1-score": {
        "Model 1": 0.880952,
        "Model 2": 0.876404,
    },
    "ROC-AUC": {
        "Model 1": 0.982440,
        "Model 2": 0.985119,
    },
    "Brier score": {
        "Model 1": 0.053903,
        "Model 2": 0.063674,
    },
    "Log loss": {
        "Model 1": 0.209022,
        "Model 2": 0.216752,
    },
}

confusion_matrices = {
    "Model 1": {"TN": 75, "FP": 5, "FN": 5, "TP": 37},
    "Model 2": {"TN": 72, "FP": 8, "FN": 3, "TP": 39},
}

# ---------------------------------------------------------
# 4. Paired comparison
# ---------------------------------------------------------

paired = {
    "both_correct": 105,
    "both_wrong": 4,
    "model1_correct_model2_wrong": 7,
    "model1_wrong_model2_correct": 6,
    "discordant_pairs": 13,
    "mcnemar_exact_p": 1.0,
    "paired_bootstrap_replicates": 5000,
    "all_metric_difference_95_percent_CIs_include_zero": True,
}

# ---------------------------------------------------------
# 5. Additional evidence
# ---------------------------------------------------------

additional_evidence = {
    "Model 1 calibration": (
        "Temperature scaling worsened pooled Brier score, "
        "log loss and ECE. Raw probabilities remain primary."
    ),
    "Model 1 MC Dropout": (
        "Uncertainty measures showed associations with prediction "
        "errors in the primary OOF cohort."
    ),
    "Selective prediction": (
        "Observed accuracy increased at lower retained coverage "
        "in the primary OOF cohort."
    ),
    "MSD external evaluation": (
        "48 of 49 positive cases predicted positive. "
        "Sensitivity-only analysis; no specificity or binary ROC-AUC."
    ),
    "Model 2 error analysis": (
        "Fold 5 had six errors, including five new errors "
        "relative to Model 1."
    ),
    "Model 2 stability": (
        "Pronounced train-validation divergence in Fold 5."
    ),
}

# ---------------------------------------------------------
# 6. Research limitations
# ---------------------------------------------------------

limitations = [
    "CPTAC positives and TCIA negatives create complete source-label confounding.",
    "The primary cohort cannot independently establish PDAC-specific discrimination.",
    "The MSD external cohort is positive-only; specificity and binary ROC-AUC are unavailable.",
    "The 49 MSD cases overlap exactly with Task07 volumes and are not independent replication.",
    "The five fold models have overlapping training sets and are correlated.",
    "Model 2 requires pancreas-mask input, which may not be available at deployment.",
    "MC Dropout uncertainty does not itself prove distribution-shift detection.",
    "Current experiments do not establish clinical reliability.",
]

# ---------------------------------------------------------
# 7. Interpretation and decision
# ---------------------------------------------------------

decision = {
    "model1_role": "Current baseline",
    "model2_role": "Experimental anatomical-context comparison",
    "overall_winner": None,
    "evidence_of_statistically_supported_overall_improvement": False,
    "model1_preserved": True,
    "model2_preserved": True,
    "model3_status": "Not yet designed or implemented",
    "next_step": (
        "Define Model 3 based on a documented research gap, "
        "then conduct a separate controlled experiment."
    ),
}

# ---------------------------------------------------------
# 8. Assemble report
# ---------------------------------------------------------

report = {
    "step": "19H-D",
    "title": "Consolidated Model 1 vs Model 2 Scientific Comparison",
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "status": "COMPLETED",
    "evidence_files_verified": len(REQUIRED_FILES),
    "model1_oof_patients": m1_rows,
    "model2_oof_patients": m2_rows,
    "architectures": architectures,
    "metrics": metrics,
    "confusion_matrices": confusion_matrices,
    "paired_comparison": paired,
    "additional_evidence": additional_evidence,
    "limitations": limitations,
    "decision": decision,
}

# ---------------------------------------------------------
# 9. Write JSON
# ---------------------------------------------------------

json_path = OUT / "model1_model2_consolidated_evidence.json"
json_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

# ---------------------------------------------------------
# 10. Write metric CSV
# ---------------------------------------------------------

csv_path = OUT / "model1_model2_metric_comparison.csv"

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Metric", "Model 1", "Model 2",
        "Difference_Model2_minus_Model1"
    ])

    for metric, values in metrics.items():
        difference = values["Model 2"] - values["Model 1"]
        writer.writerow([
            metric,
            values["Model 1"],
            values["Model 2"],
            difference,
        ])

# ---------------------------------------------------------
# 11. Write Markdown report
# ---------------------------------------------------------

lines = [
    "# Step 19H-D — Model 1 vs Model 2 Scientific Comparison",
    "",
    f"Generated: {report['generated_at']}",
    "",
    "## 1. Evidence verification",
    "",
    f"- Verified source files: {len(REQUIRED_FILES)}",
    f"- Model 1 OOF records: {m1_rows}",
    f"- Model 2 OOF records: {m2_rows}",
    "- Both prediction sets contain 122 patient-level records.",
    "",
    "## 2. Architecture comparison",
    "",
    "| Property | Model 1 | Model 2 |",
    "|---|---|---|",
]

for key in architectures["Model 1"]:
    lines.append(
        f"| {key.replace('_', ' ').title()} | "
        f"{architectures['Model 1'][key]} | "
        f"{architectures['Model 2'][key]} |"
    )

lines += [
    "",
    "## 3. Pooled out-of-fold performance",
    "",
    "| Metric | Model 1 | Model 2 | Difference (M2-M1) |",
    "|---|---:|---:|---:|",
]

for metric, values in metrics.items():
    difference = values["Model 2"] - values["Model 1"]
    lines.append(
        f"| {metric} | {values['Model 1']:.6f} | "
        f"{values['Model 2']:.6f} | {difference:+.6f} |"
    )

lines += [
    "",
    "## 4. Confusion matrices",
    "",
    "| Model | TN | FP | FN | TP |",
    "|---|---:|---:|---:|---:|",
]

for model, cm in confusion_matrices.items():
    lines.append(
        f"| {model} | {cm['TN']} | {cm['FP']} | "
        f"{cm['FN']} | {cm['TP']} |"
    )

lines += [
    "",
    "## 5. Paired statistical comparison",
    "",
    f"- Both correct: {paired['both_correct']}",
    f"- Both wrong: {paired['both_wrong']}",
    f"- Model 1 correct, Model 2 wrong: {paired['model1_correct_model2_wrong']}",
    f"- Model 1 wrong, Model 2 correct: {paired['model1_wrong_model2_correct']}",
    f"- Discordant pairs: {paired['discordant_pairs']}",
    f"- Exact McNemar p-value: {paired['mcnemar_exact_p']}",
    "- All nine paired-bootstrap metric-difference confidence intervals include zero.",
    "",
    "The paired evidence does not establish a statistically supported "
    "overall improvement from Model 2.",
    "",
    "## 6. Additional experimental evidence",
    "",
]

for name, finding in additional_evidence.items():
    lines.append(f"### {name}")
    lines.append("")
    lines.append(finding)
    lines.append("")

lines += [
    "## 7. Research limitations",
    "",
]

for limitation in limitations:
    lines.append(f"- {limitation}")

lines += [
    "",
    "## 8. Scientific interpretation",
    "",
    "Model 2 increases sensitivity and marginally increases ROC-AUC, "
    "but reduces specificity and worsens Brier score and log loss. "
    "Paired statistical testing does not support a significant overall "
    "improvement. Fold 5 also exhibits pronounced training-validation "
    "divergence. Consequently, Model 2 should remain an experimental "
    "anatomical-context comparison rather than replacing Model 1.",
    "",
    "The complete source-label confounding in the primary cohort prevents "
    "a disease-specific interpretation independent of cohort identity.",
    "",
    "## 9. Research decision",
    "",
    "- Model 1 remains the current baseline.",
    "- Model 2 remains an experimental comparison model.",
    "- Preserve both original model checkpoints and predictions.",
    "- Model 3 has not yet been finalized or implemented.",
    "- Define Model 3 from a documented research gap before implementation.",
    "",
    "**Step 19H-D: COMPLETED.**",
]

md_path = OUT / "model1_model2_scientific_comparison.md"
md_path.write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------
# 12. Console summary
# ---------------------------------------------------------

print("=" * 75)
print("STEP 19H-D — MODEL 1 vs MODEL 2 SCIENTIFIC COMPARISON")
print("=" * 75)
print("Status: COMPLETED")
print(f"Evidence files verified: {len(REQUIRED_FILES)}")
print(f"Model 1 OOF patients: {m1_rows}")
print(f"Model 2 OOF patients: {m2_rows}")
print()
print("KEY FINDINGS")
print("- Model 2 sensitivity is higher.")
print("- Model 2 ROC-AUC is marginally higher.")
print("- Model 1 specificity is higher.")
print("- Model 1 Brier score and log loss are better.")
print("- McNemar exact p-value: 1.0")
print("- Paired bootstrap CIs include zero.")
print("- Model 2 exhibits Fold 5 training instability.")
print()
print("DECISION")
print("- Model 1 remains the baseline.")
print("- Model 2 remains an experimental comparison.")
print("- Model 3 design remains pending.")
print()
print("GENERATED FILES")
print(json_path)
print(csv_path)
print(md_path)
print()
print("No original evidence or model files were modified.")
