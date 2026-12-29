
from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")
STEP20H = ROOT / "results" / "model_development" / "step20h_ecd_mil_v2_retraining"
OUTPUT = ROOT / "results" / "model_development" / "step20j_a_training_validation_inventory"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("STEP 20J-A — TRAINING AND VALIDATION INVENTORY")
print("=" * 90)

if not STEP20H.exists():
    raise FileNotFoundError(f"Step 20H directory not found: {STEP20H}")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def safe_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        return {"_read_error": str(exc)}

def flatten(obj, prefix=""):
    result = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten(value, name))
    elif isinstance(obj, list):
        result[prefix] = f"list[{len(obj)}]"
    else:
        result[prefix] = obj
    return result

# ---------------------------------------------------------------------
# 1. FILE INVENTORY
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 1 — FILE INVENTORY")
print("=" * 90)

inventory = []

for path in sorted(STEP20H.rglob("*")):
    if path.is_file():
        rel = str(path.relative_to(STEP20H))
        stat = path.stat()

        inventory.append({
            "relative_path": rel,
            "extension": path.suffix.lower(),
            "size_bytes": stat.st_size,
            "modified_time": pd.Timestamp(stat.st_mtime, unit="s"),
            "sha256": sha256(path) if path.suffix.lower() in {
                ".csv", ".json", ".py"
            } else ""
        })

inventory_df = pd.DataFrame(inventory)

if inventory_df.empty:
    raise RuntimeError("No files found inside Step 20H.")

inventory_df.to_csv(
    OUTPUT / "step20j_file_inventory.csv", index=False
)

print(f"Files discovered: {len(inventory_df)}")
print("\nFile counts by extension:")
print(inventory_df.groupby("extension").size().to_string())

print("\nFiles:")
for row in inventory:
    print(
        f"{row['relative_path']} | "
        f"{row['size_bytes']:,} bytes"
    )

# ---------------------------------------------------------------------
# 2. FOLD DIRECTORY CHECK
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 2 — FOLD DIRECTORY CHECK")
print("=" * 90)

fold_rows = []

for fold_num in range(1, 6):
    fold_dir = STEP20H / f"fold_{fold_num}"

    if not fold_dir.exists():
        fold_rows.append({
            "fold": fold_num,
            "directory_exists": False,
            "file_count": 0,
            "csv_count": 0,
            "json_count": 0,
            "checkpoint_count": 0
        })
        print(f"FOLD {fold_num}: MISSING")
        continue

    files = [p for p in fold_dir.rglob("*") if p.is_file()]

    row = {
        "fold": fold_num,
        "directory_exists": True,
        "file_count": len(files),
        "csv_count": sum(p.suffix.lower() == ".csv" for p in files),
        "json_count": sum(p.suffix.lower() == ".json" for p in files),
        "checkpoint_count": sum(
            p.suffix.lower() in {".pt", ".pth"} for p in files
        )
    }

    fold_rows.append(row)

    print(
        f"FOLD {fold_num}: "
        f"{row['file_count']} files | "
        f"{row['csv_count']} CSV | "
        f"{row['json_count']} JSON | "
        f"{row['checkpoint_count']} checkpoints"
    )

pd.DataFrame(fold_rows).to_csv(
    OUTPUT / "step20j_fold_directory_audit.csv", index=False
)

# ---------------------------------------------------------------------
# 3. CSV SCHEMA AND NUMERIC SUMMARY
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 3 — CSV SCHEMA AND NUMERIC SUMMARY")
print("=" * 90)

csv_schema_rows = []
csv_summary_rows = []

for path in sorted(STEP20H.rglob("*.csv")):
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"\nREAD ERROR: {path.name}: {exc}")
        continue

    relative = str(path.relative_to(STEP20H))

    print(f"\n--- {relative} ---")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    csv_schema_rows.append({
        "relative_path": relative,
        "rows": len(df),
        "columns": " | ".join(map(str, df.columns))
    })

    numeric = df.select_dtypes(include=[np.number])

    if not numeric.empty:
        summary = numeric.describe().T.reset_index()
        summary = summary.rename(columns={"index": "column"})

        for _, r in summary.iterrows():
            csv_summary_rows.append({
                "relative_path": relative,
                "column": r["column"],
                "count": r.get("count"),
                "mean": r.get("mean"),
                "std": r.get("std"),
                "min": r.get("min"),
                "median": numeric[r["column"]].median(),
                "max": r.get("max")
            })

        interesting = [
            c for c in numeric.columns
            if any(term in str(c).lower() for term in [
                "loss", "epoch", "lr", "learning",
                "gradient", "skip", "prob", "accuracy",
                "sensitivity", "specificity", "auc",
                "brier", "kl", "evidence"
            ])
        ]

        if interesting:
            print("\nRelevant numeric columns:")
            print(numeric[interesting].tail(10).to_string(index=False))

    # Show a small preview for prediction-like files.
    prediction_like = any(
        term in path.name.lower()
        for term in ["prediction", "validation", "oof"]
    )

    if prediction_like:
        print("\nPrediction-file preview:")
        print(df.head(8).to_string(index=False))

if csv_schema_rows:
    pd.DataFrame(csv_schema_rows).to_csv(
        OUTPUT / "step20j_csv_schemas.csv", index=False
    )

if csv_summary_rows:
    pd.DataFrame(csv_summary_rows).to_csv(
        OUTPUT / "step20j_csv_numeric_summary.csv", index=False
    )

# ---------------------------------------------------------------------
# 4. JSON SUMMARY INSPECTION
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 4 — JSON SUMMARY INSPECTION")
print("=" * 90)

json_rows = []

for path in sorted(STEP20H.rglob("*.json")):
    data = safe_json(path)
    relative = str(path.relative_to(STEP20H))
    flat = flatten(data)

    print(f"\n--- {relative} ---")

    for key, value in flat.items():
        key_lower = key.lower()

        if any(term in key_lower for term in [
            "epoch", "loss", "accuracy", "sensitivity",
            "specificity", "auc", "brier", "learning",
            "gradient", "skip", "threshold", "validation",
            "checkpoint", "patience", "early"
        ]):
            print(f"{key}: {value}")

    for key, value in flat.items():
        json_rows.append({
            "relative_path": relative,
            "field": key,
            "value": str(value)
        })

if json_rows:
    pd.DataFrame(json_rows).to_csv(
        OUTPUT / "step20j_json_fields.csv", index=False
    )

# ---------------------------------------------------------------------
# 5. VALIDATION-RELATED FILE DISCOVERY
# ---------------------------------------------------------------------
print("\n" + "=" * 90)
print("SECTION 5 — VALIDATION ARTIFACT DISCOVERY")
print("=" * 90)

validation_terms = [
    "validation", "val_", "val-", "internal",
    "history", "training", "summary", "prediction"
]

validation_files = []

for path in sorted(STEP20H.rglob("*")):
    if not path.is_file():
        continue

    name = path.name.lower()
    if any(term in name for term in validation_terms):
        validation_files.append({
            "relative_path": str(path.relative_to(STEP20H)),
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size
        })

for item in validation_files:
    print(
        f"{item['relative_path']} | "
        f"{item['extension']} | "
        f"{item['size_bytes']:,} bytes"
    )

pd.DataFrame(validation_files).to_csv(
    OUTPUT / "step20j_validation_artifact_candidates.csv",
    index=False
)

# ---------------------------------------------------------------------
# 6. FINAL REPORT
# ---------------------------------------------------------------------
report = {
    "step": "20J-A",
    "status": "INVENTORY_COMPLETED",
    "step20h_directory": str(STEP20H),
    "files_discovered": len(inventory),
    "folds": fold_rows,
    "validation_artifact_candidates": validation_files,
    "important_note": (
        "This is a read-only inventory. No checkpoints, predictions, "
        "fold assignments, or Step 20H files were modified."
    )
}

with open(
    OUTPUT / "step20j_inventory_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4, default=str)

print("\n" + "=" * 90)
print("STEP 20J-A FINAL STATUS")
print("=" * 90)
print(f"Files discovered: {len(inventory)}")
print(f"Validation-related artifacts: {len(validation_files)}")
print(f"Output directory: {OUTPUT}")
print("STATUS: INVENTORY_COMPLETED")
print("Original Step 20H files were not modified.")