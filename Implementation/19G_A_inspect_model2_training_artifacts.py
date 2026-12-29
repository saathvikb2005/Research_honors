
from pathlib import Path
import json
import pandas as pd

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
print("STEP 19G-A — MODEL 2 TRAINING ARTIFACT INSPECTION")
print("=" * 78)

if not TRAIN_DIR.exists():
    raise FileNotFoundError(TRAIN_DIR)

# ------------------------------------------------------------
# 1. INVENTORY ALL TRAINING FILES
# ------------------------------------------------------------

files = sorted(
    p for p in TRAIN_DIR.rglob("*")
    if p.is_file()
)

inventory_rows = []

for path in files:
    inventory_rows.append({
        "relative_path": str(path.relative_to(TRAIN_DIR)),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
    })

inventory = pd.DataFrame(inventory_rows)

inventory.to_csv(
    OUTPUT_DIR / "training_artifact_inventory.csv",
    index=False,
)

print("\nTOTAL FILES:", len(files))

print("\nARTIFACT INVENTORY")
if len(inventory):
    print(inventory.to_string(index=False))
else:
    print("No files found.")


# ------------------------------------------------------------
# 2. INSPECT JSON SUMMARIES
# ------------------------------------------------------------

json_files = [
    p for p in files
    if p.suffix.lower() == ".json"
]

print("\n" + "=" * 78)
print("JSON ARTIFACTS")
print("=" * 78)

for path in json_files:

    print("\nFILE:", path.relative_to(TRAIN_DIR))

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(json.dumps(data, indent=2, default=str))

    except Exception as exc:
        print("JSON READ ERROR:", repr(exc))


# ------------------------------------------------------------
# 3. INSPECT CSV SCHEMAS AND ROW COUNTS
# ------------------------------------------------------------

csv_files = [
    p for p in files
    if p.suffix.lower() == ".csv"
]

print("\n" + "=" * 78)
print("CSV ARTIFACT SCHEMAS")
print("=" * 78)

for path in csv_files:

    print("\nFILE:", path.relative_to(TRAIN_DIR))

    try:
        df = pd.read_csv(path)

        print("Rows:", len(df))
        print("Columns:", list(df.columns))
        print("\nFirst 5 rows:")
        print(df.head(5).to_string(index=False))

    except Exception as exc:
        print("CSV READ ERROR:", repr(exc))


# ------------------------------------------------------------
# 4. INSPECT FOLD DIRECTORIES
# ------------------------------------------------------------

print("\n" + "=" * 78)
print("FOLD DIRECTORY INSPECTION")
print("=" * 78)

for fold_number in range(1, 6):

    fold_dir = TRAIN_DIR / f"fold_{fold_number}"

    print(f"\nFOLD {fold_number}")
    print("Directory exists:", fold_dir.exists())

    if not fold_dir.exists():
        continue

    for path in sorted(fold_dir.rglob("*")):

        if path.is_file():

            print(
                path.relative_to(TRAIN_DIR),
                "| bytes:",
                path.stat().st_size
            )


# ------------------------------------------------------------
# 5. INSPECT MODEL 2 OOF PREDICTIONS BY FOLD
# ------------------------------------------------------------

oof_path = TRAIN_DIR / "all_122_oof_predictions.csv"

if oof_path.exists():

    oof = pd.read_csv(oof_path)

    print("\n" + "=" * 78)
    print("MODEL 2 OOF PREDICTIONS BY FOLD")
    print("=" * 78)

    fold_rows = []

    for fold, group in oof.groupby("fold"):

        labels = group["label"].astype(int)
        predictions = group["prediction"].astype(int)
        probabilities = group["probability"].astype(float)

        errors = predictions != labels

        false_positive = (
            (labels == 0) & (predictions == 1)
        )

        false_negative = (
            (labels == 1) & (predictions == 0)
        )

        fold_rows.append({
            "fold": int(fold),
            "patients": len(group),
            "errors": int(errors.sum()),
            "false_positives": int(false_positive.sum()),
            "false_negatives": int(false_negative.sum()),
            "mean_probability": float(probabilities.mean()),
            "mean_probability_positive": (
                float(probabilities[labels == 1].mean())
                if (labels == 1).any() else None
            ),
            "mean_probability_negative": (
                float(probabilities[labels == 0].mean())
                if (labels == 0).any() else None
            ),
            "min_probability": float(probabilities.min()),
            "max_probability": float(probabilities.max()),
        })

    fold_df = pd.DataFrame(fold_rows)

    fold_df.to_csv(
        OUTPUT_DIR / "model2_fold_prediction_diagnostics.csv",
        index=False,
    )

    print(fold_df.to_string(index=False))

    fold5 = oof[oof["fold"] == 5].copy()

    fold5 = fold5.sort_values(
        "probability",
        ascending=False
    )

    print("\nFOLD 5 — ALL PREDICTIONS")
    print(
        fold5[
            [
                "patient_id", "cohort", "label",
                "probability", "prediction"
            ]
        ].to_string(index=False)
    )


# ------------------------------------------------------------
# 6. FINAL INSPECTION SUMMARY
# ------------------------------------------------------------

summary = {
    "step": "19G-A",
    "training_directory": str(TRAIN_DIR),
    "total_files": len(files),
    "json_files": len(json_files),
    "csv_files": len(csv_files),
    "fold_directories": {
        str(i): (TRAIN_DIR / f"fold_{i}").exists()
        for i in range(1, 6)
    },
    "inventory_output": str(
        OUTPUT_DIR / "training_artifact_inventory.csv"
    ),
}

with open(
    OUTPUT_DIR / "step19g_a_inspection_summary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 78)
print("STEP 19G-A INSPECTION COMPLETE")
print("=" * 78)
print("Output directory:", OUTPUT_DIR)
