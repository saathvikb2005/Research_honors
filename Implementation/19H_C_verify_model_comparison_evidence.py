
from pathlib import Path
import json
import csv

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")
BASE = ROOT / "results" / "model_development"

FILES = [
    "step10_oof_audit/all_122_oof_predictions.csv",
    "step10_oof_audit/step10_oof_audit_summary.json",
    "step11_calibration/pooled_calibration_comparison.csv",
    "step11_calibration/step11_calibration_summary.json",
    "step12_mc_dropout_uncertainty/all_122_mc_dropout_predictions.csv",
    "step12_mc_dropout_uncertainty/selective_prediction_summary.csv",
    "step12_mc_dropout_uncertainty/step12_mc_dropout_summary.json",
    "step13b_msd_external_inference/msd_49_patient_ensemble_predictions.csv",
    "step13b_msd_external_inference/msd_fold_wise_sensitivity.csv",
    "step13b_msd_external_inference/step13b_summary.json",
    "step14a_external_uncertainty_analysis/step14a_summary.json",
    "step14b_patient_uncertainty_case_audit/step14b_summary.json",
    "step14c_attention_distribution_analysis/step14c_summary.json",
    "step14d_joint_uncertainty_attention_analysis/step14d_summary.json",
    "step14e_statistical_robustness_analysis/step14e_summary.json",
    "step19d_model2_training/all_122_oof_predictions.csv",
    "step19d_model2_training/step19d_oof_metrics.json",
    "step19d_model2_training/step19d_final_summary.json",
    "step19e_model2_oof_audit/model1_vs_model2_metrics.csv",
    "step19e_model2_oof_audit/paired_bootstrap_metric_differences.csv",
    "step19e_model2_oof_audit/paired_prediction_disagreement.csv",
    "step19e_model2_oof_audit/step19e_final_summary.json",
    "step19f_model2_error_investigation/step19f_summary.json",
    "step19g_c2b_validation_checkpoint_analysis/step19g_c2b_summary.json",
    "step19g_d_model2_stability_diagnosis/model2_stability_diagnosis.json",
]

OUT = BASE / "step19h_c_verified_evidence"
OUT.mkdir(parents=True, exist_ok=True)

results = []

def inspect_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        rows = list(reader)

    sample = rows[0] if rows else {}

    return {
        "type": "CSV",
        "status": "VERIFIED",
        "row_count": len(rows),
        "columns": columns,
        "sample_first_row": sample,
    }

def inspect_json(path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        keys = list(data.keys())
    else:
        keys = []

    return {
        "type": "JSON",
        "status": "VERIFIED",
        "root_type": type(data).__name__,
        "top_level_keys": keys,
        "content": data,
    }

for relative in FILES:
    path = BASE / relative

    record = {
        "relative_path": relative,
        "exists": path.exists(),
        "size_bytes": None,
    }

    if not path.exists():
        record["status"] = "MISSING"
        results.append(record)
        continue

    record["size_bytes"] = path.stat().st_size

    try:
        if path.suffix.lower() == ".csv":
            record.update(inspect_csv(path))
        elif path.suffix.lower() == ".json":
            record.update(inspect_json(path))
        else:
            record["status"] = "UNSUPPORTED"
    except Exception as exc:
        record["status"] = "READ_ERROR"
        record["error"] = str(exc)

    results.append(record)

# Full verified evidence inventory
json_path = OUT / "verified_evidence.json"
json_path.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

# Human-readable report
lines = [
    "# Step 19H-C — Verified Model Comparison Evidence",
    "",
    f"Files requested: {len(FILES)}",
    f"Verified: {sum(r.get('status') == 'VERIFIED' for r in results)}",
    f"Missing: {sum(r.get('status') == 'MISSING' for r in results)}",
    f"Read errors: {sum(r.get('status') == 'READ_ERROR' for r in results)}",
    "",
]

for r in results:
    lines.append(f"## {r['relative_path']}")
    lines.append(f"- Status: {r.get('status')}")
    lines.append(f"- Size: {r.get('size_bytes')} bytes")

    if r.get("type") == "CSV":
        lines.append(f"- Rows: {r.get('row_count')}")
        lines.append(f"- Columns: {', '.join(r.get('columns', []))}")

    elif r.get("type") == "JSON":
        lines.append(
            f"- Top-level keys: {', '.join(r.get('top_level_keys', []))}"
        )

    if r.get("error"):
        lines.append(f"- Error: {r['error']}")

    lines.append("")

md_path = OUT / "verified_evidence_report.md"
md_path.write_text("\n".join(lines), encoding="utf-8")

verified = sum(r.get("status") == "VERIFIED" for r in results)
missing = sum(r.get("status") == "MISSING" for r in results)
errors = sum(r.get("status") == "READ_ERROR" for r in results)

print("=" * 72)
print("STEP 19H-C — VERIFY MODEL COMPARISON EVIDENCE")
print("=" * 72)
print(f"Files requested : {len(FILES)}")
print(f"Verified        : {verified}")
print(f"Missing         : {missing}")
print(f"Read errors     : {errors}")
print()

for r in results:
    status = r.get("status", "UNKNOWN")
    name = r["relative_path"]

    if r.get("type") == "CSV":
        detail = f"{r.get('row_count')} rows"
    elif r.get("type") == "JSON":
        detail = f"{len(r.get('top_level_keys', []))} top-level keys"
    else:
        detail = ""

    print(f"[{status}] {name} {detail}")

print()
print("Generated:")
print(json_path)
print(md_path)
print()
print("Original evidence files were only read, never modified.")