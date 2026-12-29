
from pathlib import Path
import json
import re
import pandas as pd

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

TRAIN_DIR = ROOT / "results" / "model_development" / "step19d_model2_training"
INDEX_DIR = ROOT / "results" / "model_development" / "step19c_model2_dataset_index"
OUTPUT_DIR = ROOT / "results" / "model_development" / "step19g_c1_validation_split_audit"

TRAIN_SCRIPT = ROOT / "19D_train_model2_anatomical_attention_mil.py"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report = {
    "step": "19G-C1",
    "objective": "Inspect original Model 2 validation split and determine whether exact validation membership can be recovered.",
    "training_script": str(TRAIN_SCRIPT),
    "training_artifacts": {},
    "split_source_inspection": {},
    "dataset_index": {},
    "validation_metadata": {},
    "conclusion": None,
}

print("=" * 78)
print("STEP 19G-C1 — ORIGINAL VALIDATION SPLIT INSPECTION")
print("=" * 78)

# ---------------------------------------------------------
# 1. Inspect original training script
# ---------------------------------------------------------

print("\n[1] TRAINING SCRIPT INSPECTION")

if not TRAIN_SCRIPT.exists():
    print("WARNING: Original 19D training script not found.")
    report["split_source_inspection"]["status"] = "SCRIPT_NOT_FOUND"
else:
    source = TRAIN_SCRIPT.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()

    keywords = [
        "train_test_split",
        "validation_fraction",
        "validation_size",
        "val_indices",
        "val_patients",
        "validation_patients",
        "random_state",
        "stratify",
        "42 + fold",
        "42+fold",
        "fold_progress",
        "torch.save",
        "json.dump",
    ]

    matched = []
    for i, line in enumerate(lines):
        if any(k.lower() in line.lower() for k in keywords):
            matched.append({
                "line": i + 1,
                "text": line.strip()
            })

    print(f"Training script lines: {len(lines)}")
    print(f"Relevant lines found: {len(matched)}")

    for item in matched:
        print(f"L{item['line']}: {item['text']}")

    report["split_source_inspection"] = {
        "status": "INSPECTED",
        "line_count": len(lines),
        "relevant_lines": matched,
    }

    # Save complete relevant source context for review.
    context_lines = set()
    for item in matched:
        center = item["line"] - 1
        for j in range(max(0, center - 4), min(len(lines), center + 5)):
            context_lines.add(j)

    context_path = OUTPUT_DIR / "training_script_split_context.txt"
    with context_path.open("w", encoding="utf-8") as f:
        for i in sorted(context_lines):
            f.write(f"{i + 1:04d}: {lines[i]}\n")

    print(f"Source context saved: {context_path}")

# ---------------------------------------------------------
# 2. Inspect fold-specific JSON artifacts
# ---------------------------------------------------------

print("\n[2] FOLD ARTIFACT INSPECTION")

for fold in range(1, 6):
    fold_dir = TRAIN_DIR / f"fold_{fold}"

    fold_info = {
        "fold": fold,
        "files": [],
        "json_metadata": {},
    }

    if fold_dir.exists():
        for path in sorted(fold_dir.iterdir()):
            fold_info["files"].append(path.name)

            if path.suffix.lower() == ".json":
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    fold_info["json_metadata"][path.name] = data

                    def inspect_keys(obj, prefix=""):
                        found = []
                        if isinstance(obj, dict):
                            for key, value in obj.items():
                                full_key = f"{prefix}.{key}" if prefix else key
                                if any(word in key.lower() for word in [
                                    "validation", "patient", "split",
                                    "index", "seed", "random"
                                ]):
                                    found.append({
                                        "key": full_key,
                                        "value": value
                                    })
                                found.extend(inspect_keys(value, full_key))
                        elif isinstance(obj, list):
                            for i, value in enumerate(obj):
                                found.extend(inspect_keys(value, f"{prefix}[{i}]"))
                        return found

                    key_info = inspect_keys(data)
                    if key_info:
                        print(f"\nFold {fold}: {path.name}")
                        for item in key_info:
                            print(f"  {item['key']}: {str(item['value'])[:300]}")

                except Exception as exc:
                    fold_info["json_metadata"][path.name] = {
                        "read_error": str(exc)
                    }

    report["training_artifacts"][f"fold_{fold}"] = fold_info

# ---------------------------------------------------------
# 3. Inspect Model 2 dataset index files
# ---------------------------------------------------------

print("\n[3] DATASET INDEX INSPECTION")

index_info = {}

if INDEX_DIR.exists():
    for path in sorted(INDEX_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(path)

            index_info[path.name] = {
                "rows": len(df),
                "columns": list(df.columns),
                "sample": df.head(3).to_dict(orient="records"),
            }

            print(f"\n{path.name}")
            print(f"Rows: {len(df)}")
            print(f"Columns: {list(df.columns)}")
            print(df.head(3).to_string(index=False))

        except Exception as exc:
            index_info[path.name] = {"read_error": str(exc)}
else:
    print("WARNING: Model 2 dataset index directory not found.")

report["dataset_index"] = index_info

# ---------------------------------------------------------
# 4. Inspect training progress metadata
# ---------------------------------------------------------

print("\n[4] TRAINING PROGRESS METADATA")

progress_path = TRAIN_DIR / "training_progress.json"

if progress_path.exists():
    try:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        report["validation_metadata"]["training_progress"] = progress
        print(json.dumps(progress, indent=2))
    except Exception as exc:
        print("Could not read training_progress.json:", exc)

# ---------------------------------------------------------
# 5. Check for separately saved validation predictions
# ---------------------------------------------------------

print("\n[5] SEARCH FOR SAVED VALIDATION PREDICTIONS")

validation_candidates = []

for path in TRAIN_DIR.rglob("*"):
    if path.is_file():
        name = path.name.lower()
        if (
            "validation" in name
            or "val_prediction" in name
            or "val_patient" in name
        ):
            validation_candidates.append(str(path))

for path in validation_candidates:
    print(path)

if not validation_candidates:
    print("No separately named validation prediction files found.")

report["validation_metadata"]["validation_files_found"] = validation_candidates

# ---------------------------------------------------------
# 6. Final status
# ---------------------------------------------------------

source_text = source.lower() if TRAIN_SCRIPT.exists() else ""

has_split_function = "train_test_split" in source_text
has_validation_fraction = (
    "validation_fraction" in source_text
    or "validation_size" in source_text
)
has_random_state = "random_state" in source_text
has_stratification = "stratify" in source_text

report["split_source_inspection"]["split_indicators"] = {
    "train_test_split": has_split_function,
    "validation_fraction_or_size": has_validation_fraction,
    "random_state": has_random_state,
    "stratification": has_stratification,
}

print("\n" + "=" * 78)
print("SPLIT RECOVERY ASSESSMENT")
print("=" * 78)

print("train_test_split found:", has_split_function)
print("Validation fraction/size found:", has_validation_fraction)
print("Random state found:", has_random_state)
print("Stratification found:", has_stratification)

report_path = OUTPUT_DIR / "step19g_c1_validation_split_audit.json"

with report_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, default=str)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nAudit report:")
print(report_path)

print("\nOriginal checkpoints modified: NO")
print("Original histories modified: NO")
print("Original predictions modified: NO")

print("\nSTEP 19G-C1: PASS")
print("IMPORTANT: This is an inspection only. It does not recreate or")
print("claim to recover validation membership.")
