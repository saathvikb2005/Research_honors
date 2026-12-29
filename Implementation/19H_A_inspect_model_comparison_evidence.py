
from pathlib import Path
import json
import csv

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

SEARCH_DIRS = [
    ROOT / "results" / "model_development" / "step10_oof_audit",
    ROOT / "results" / "model_development" / "step11_calibration",
    ROOT / "results" / "model_development" / "step12_mc_dropout",
    ROOT / "results" / "model_development" / "step13_msd_external",
    ROOT / "results" / "model_development" / "step14_analysis",
    ROOT / "results" / "model_development" / "step15_evidence_consolidation",
    ROOT / "results" / "model_development" / "step19d_model2_training",
    ROOT / "results" / "model_development" / "step19e_model2_oof_audit",
    ROOT / "results" / "model_development" / "step19f_model2_error_investigation",
    ROOT / "results" / "model_development" / "step19g_d_model2_stability_diagnosis",
]

OUT = (
    ROOT / "results" / "model_development"
    / "step19h_a_evidence_inventory"
)
OUT.mkdir(parents=True, exist_ok=True)

records = []

def inspect_file(path):
    result = {
        "file": str(path),
        "type": path.suffix.lower(),
        "status": "FOUND",
        "rows": None,
        "columns": None,
        "details": "",
    }

    try:
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, [])
                row_count = sum(1 for _ in reader)
            result["rows"] = row_count
            result["columns"] = header
            result["details"] = "CSV schema inspected"

        elif path.suffix.lower() == ".json":
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            result["details"] = (
                "JSON keys: " + ", ".join(map(str, data.keys()))
                if isinstance(data, dict)
                else f"JSON root type: {type(data).__name__}"
            )

        elif path.suffix.lower() in [".md", ".txt"]:
            result["details"] = f"Text file, {path.stat().st_size} bytes"

        elif path.suffix.lower() in [".pt", ".pth"]:
            result["details"] = (
                "Checkpoint present; not loaded or modified"
            )

        else:
            result["details"] = f"File size: {path.stat().st_size} bytes"

    except Exception as exc:
        result["status"] = "READ_ERROR"
        result["details"] = str(exc)

    return result


for directory in SEARCH_DIRS:
    if not directory.exists():
        records.append({
            "file": str(directory),
            "type": "directory",
            "status": "DIRECTORY_MISSING",
            "rows": None,
            "columns": None,
            "details": "Expected evidence directory not found",
        })
        continue

    for path in sorted(directory.rglob("*")):
        if path.is_file():
            records.append(inspect_file(path))


# Write detailed inventory
json_path = OUT / "evidence_inventory.json"
json_path.write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

# Write compact CSV
csv_path = OUT / "evidence_inventory.csv"

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "file", "type", "status",
            "rows", "columns", "details"
        ]
    )
    writer.writeheader()

    for record in records:
        row = record.copy()
        if isinstance(row["columns"], list):
            row["columns"] = " | ".join(row["columns"])
        writer.writerow(row)

# Print summary
found = sum(r["status"] == "FOUND" for r in records)
errors = sum(r["status"] == "READ_ERROR" for r in records)
missing = sum(r["status"] == "DIRECTORY_MISSING" for r in records)

print("=" * 72)
print("STEP 19H-A — MODEL COMPARISON EVIDENCE INVENTORY")
print("=" * 72)
print(f"Files inspected: {len(records)}")
print(f"Successfully inspected: {found}")
print(f"Read errors: {errors}")
print(f"Missing directories: {missing}")
print()
print("Directory summary:")

for directory in SEARCH_DIRS:
    count = sum(
        1 for r in records
        if r["file"].startswith(str(directory))
        and r["status"] == "FOUND"
    )
    print(f"{directory.name}: {count} files")

print()
print("Generated:")
print(json_path)
print(csv_path)
print()
print("No original evidence files or model checkpoints were modified.")
