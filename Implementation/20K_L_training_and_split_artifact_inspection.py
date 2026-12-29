
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


# ============================================================
# STEP 20K-L — TRAINING AND SPLIT ARTIFACT INSPECTION
# READ-ONLY
# ============================================================

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results" / "model_development"
STEP20H = BASE / "step20h_ecd_mil_v2_retraining"

SPLIT_FILE = STEP20H / "input_fold_assignments_audit_copy.csv"

OUTPUT = BASE / "step20k_l_training_split_inspection"
OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def norm(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower()
    ).strip("_")


def find_column(df, aliases):
    lookup = {norm(c): c for c in df.columns}

    for alias in aliases:
        if norm(alias) in lookup:
            return lookup[norm(alias)]

    return None


def read_json(path):
    if not path.exists():
        print("[MISSING]", path)
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(df, filename):
    path = OUTPUT / filename
    df.to_csv(path, index=False)
    print(f"[SAVED] {filename} | rows={len(df)}")


def save_json(filename, data):
    with open(OUTPUT / filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def print_json(title, data):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)

    if data is None:
        print("NOT AVAILABLE")
    else:
        print(json.dumps(data, indent=4, default=str))


# ============================================================
# 1. FINAL AND COMPLETED FOLD SUMMARIES
# ============================================================

def inspect_summaries():

    print("\n[1/6] Inspecting training summaries...")

    files = [
        STEP20H / "step20h_final_summary.json",
        STEP20H / "completed_fold_summaries.json",
    ]

    result = {}

    for path in files:
        data = read_json(path)
        result[path.name] = data
        print_json(path.name, data)

    fold_summaries = []

    for fold in range(1, 6):

        path = (
            STEP20H
            / f"fold_{fold}"
            / "fold_summary.json"
        )

        data = read_json(path)

        if data is not None:
            fold_summaries.append({
                "fold": fold,
                "summary": data,
            })

        print_json(
            f"FOLD {fold} SUMMARY",
            data
        )

    save_json(
        "step20k_l_summary_json_extraction.json",
        {
            "top_level_summaries": result,
            "fold_summaries": fold_summaries,
        }
    )

    return result, fold_summaries


# ============================================================
# 2. TRAINING HISTORY
# ============================================================

def inspect_training_histories():

    print("\n[2/6] Inspecting training histories...")

    all_histories = []
    history_overview = []

    for fold in range(1, 6):

        path = (
            STEP20H
            / f"fold_{fold}"
            / "training_history.csv"
        )

        if not path.exists():
            print("[MISSING]", path)
            continue

        df = pd.read_csv(path)

        print("\n" + "-" * 88)
        print(f"FOLD {fold} TRAINING HISTORY")
        print("-" * 88)

        print("Rows:", len(df))
        print("Columns:", list(df.columns))
        print(df.to_string(index=False))

        if "fold" in df.columns:
            existing_folds = df["fold"].dropna().unique().tolist()

            if existing_folds and any(int(x) != fold for x in existing_folds):
                raise ValueError(
                    f"Fold mismatch in {history_path}: "
                    f"expected fold {fold}, found {existing_folds}"
                )
        else:
            df.insert(0, "fold", fold)
        all_histories.append(df)

        row = {
            "fold": fold,
            "epochs_recorded": len(df),
            "columns": "|".join(map(str, df.columns)),
        }

        # Extract common training metrics if available.
        for metric in [
            "train_loss",
            "val_loss",
            "training_loss",
            "validation_loss",
            "train_accuracy",
            "val_accuracy",
            "validation_accuracy",
            "learning_rate",
        ]:

            actual = find_column(df, [metric])

            if actual is not None:
                values = pd.to_numeric(
                    df[actual], errors="coerce"
                ).dropna()

                if len(values):
                    row[f"{metric}_first"] = float(values.iloc[0])
                    row[f"{metric}_last"] = float(values.iloc[-1])
                    row[f"{metric}_minimum"] = float(values.min())
                    row[f"{metric}_maximum"] = float(values.max())

        all_history_columns = list(df.columns)
        history_overview.append(row)

    if all_histories:
        combined = pd.concat(
            all_histories,
            ignore_index=True,
            sort=False
        )

        save_csv(
            combined,
            "step20k_l_all_training_histories.csv"
        )

    overview = pd.DataFrame(history_overview)

    save_csv(
        overview,
        "step20k_l_training_history_overview.csv"
    )

    return overview


# ============================================================
# 3. SPLIT FILE SCHEMA AND CONTENT
# ============================================================

def inspect_split_file():

    print("\n[3/6] Inspecting fold-assignment audit CSV...")

    if not SPLIT_FILE.exists():
        print("[MISSING]", SPLIT_FILE)
        return None

    df = pd.read_csv(SPLIT_FILE)

    print("\nSplit file:")
    print(SPLIT_FILE)

    print("\nShape:", df.shape)
    print("\nColumns:")
    print(list(df.columns))

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nFirst 10 rows:")
    print(df.head(10).to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    save_csv(
        pd.DataFrame({
            "column": df.columns,
            "dtype": [str(x) for x in df.dtypes],
            "missing_values": [
                int(df[c].isna().sum()) for c in df.columns
            ],
            "unique_values": [
                int(df[c].nunique(dropna=True)) for c in df.columns
            ],
        }),
        "step20k_l_split_file_schema.csv"
    )

    # Detect likely identifiers and assignment fields.
    patient_col = find_column(
        df,
        ["patient_id", "case_uid", "patient", "subject_id"]
    )

    fold_col = find_column(
        df,
        ["fold", "fold_number", "cv_fold", "outer_fold"]
    )

    split_col = find_column(
        df,
        ["split", "subset", "partition", "set", "role"]
    )

    label_col = find_column(
        df,
        ["label", "target", "ground_truth", "class"]
    )

    cohort_col = find_column(
        df,
        ["cohort", "dataset", "source"]
    )

    detected = {
        "patient_column": patient_col,
        "fold_column": fold_col,
        "split_column": split_col,
        "label_column": label_col,
        "cohort_column": cohort_col,
    }

    print("\nDetected columns:")
    print(json.dumps(detected, indent=4))

    save_json(
        "step20k_l_detected_split_columns.json",
        detected
    )

    # --------------------------------------------------------
    # Patient-level fold and split audit
    # --------------------------------------------------------

    if patient_col is not None:

        df["_patient_normalized"] = (
            df[patient_col].astype(str).str.strip()
        )

        print("\nUnique patients:",
              df["_patient_normalized"].nunique())

        patient_rows = []

        grouping = ["_patient_normalized"]

        if fold_col is not None:
            grouping.append(fold_col)

        if split_col is not None:
            grouping.append(split_col)

        grouped = df.groupby(
            grouping,
            dropna=False
        )

        for keys, group in grouped:

            if not isinstance(keys, tuple):
                keys = (keys,)

            row = {
                "patient_id": keys[0],
                "records": len(group),
            }

            position = 1

            if fold_col is not None:
                row["fold"] = keys[position]
                position += 1

            if split_col is not None:
                row["split"] = keys[position]

            if label_col is not None:
                labels = pd.to_numeric(
                    group[label_col], errors="coerce"
                ).dropna().unique()

                row["labels"] = "|".join(
                    map(str, sorted(labels))
                )

                row["label_count"] = len(labels)

            if cohort_col is not None:
                cohorts = (
                    group[cohort_col]
                    .astype(str)
                    .dropna()
                    .unique()
                )

                row["cohorts"] = "|".join(
                    sorted(cohorts)
                )

            patient_rows.append(row)

        patient_assignment = pd.DataFrame(patient_rows)

        save_csv(
            patient_assignment,
            "step20k_l_patient_fold_split_assignments.csv"
        )

        # Patient assigned to multiple folds?
        if fold_col is not None:

            folds_per_patient = (
                df.groupby("_patient_normalized")[fold_col]
                .nunique(dropna=True)
            )

            multi_fold = folds_per_patient[
                folds_per_patient > 1
            ]

            print(
                "\nPatients assigned to multiple folds:",
                len(multi_fold)
            )

            save_csv(
                multi_fold.reset_index(
                    name="unique_fold_count"
                ),
                "step20k_l_patients_multiple_folds.csv"
            )

        # Patient assigned to multiple splits?
        if split_col is not None:

            splits_per_patient = (
                df.groupby("_patient_normalized")[split_col]
                .nunique(dropna=True)
            )

            multi_split = splits_per_patient[
                splits_per_patient > 1
            ]

            print(
                "Patients assigned to multiple splits:",
                len(multi_split)
            )

            save_csv(
                multi_split.reset_index(
                    name="unique_split_count"
                ),
                "step20k_l_patients_multiple_splits.csv"
            )

        # Label consistency per patient.
        if label_col is not None:

            labels_per_patient = (
                df.groupby("_patient_normalized")[label_col]
                .nunique(dropna=True)
            )

            inconsistent = labels_per_patient[
                labels_per_patient > 1
            ]

            print(
                "Patients with inconsistent labels:",
                len(inconsistent)
            )

            save_csv(
                inconsistent.reset_index(
                    name="unique_label_count"
                ),
                "step20k_l_patient_label_inconsistency.csv"
            )

        # Fold / split distribution.
        if fold_col is not None:

            if split_col is not None:

                if label_col is not None:
                    distribution = (
                        df.groupby(
                            [fold_col, split_col, label_col],
                            dropna=False
                        )
                        .size()
                        .reset_index(name="record_count")
                    )
                else:
                    distribution = (
                        df.groupby(
                            [fold_col, split_col],
                            dropna=False
                        )
                        .size()
                        .reset_index(name="record_count")
                    )

            elif label_col is not None:

                distribution = (
                    df.groupby(
                        [fold_col, label_col],
                        dropna=False
                    )
                    .size()
                    .reset_index(name="record_count")
                )

            else:
                distribution = (
                    df.groupby(fold_col, dropna=False)
                    .size()
                    .reset_index(name="record_count")
                )

            save_csv(
                distribution,
                "step20k_l_fold_split_class_distribution.csv"
            )

    else:
        print(
            "[WARNING] No recognizable patient identifier. "
            "No patient-level leakage conclusion can be made."
        )

    return detected


# ============================================================
# 4. FOLD METRICS
# ============================================================

def inspect_fold_metrics():

    print("\n[4/6] Inspecting fold metrics...")

    path = STEP20H / "fold_metrics.csv"

    if not path.exists():
        print("[MISSING]", path)
        return None

    df = pd.read_csv(path)

    print("Columns:", list(df.columns))
    print(df.to_string(index=False))

    save_csv(
        df,
        "step20k_l_fold_metrics_copy.csv"
    )

    return df


# ============================================================
# 5. CHECKPOINT FILE INVENTORY
# ============================================================

def inspect_checkpoint_files():

    print("\n[5/6] Checking checkpoint file metadata...")

    rows = []

    for fold in range(1, 6):

        fold_dir = STEP20H / f"fold_{fold}"

        for filename in [
            "best_model.pt",
            "last_training_state.pt",
        ]:

            path = fold_dir / filename

            if path.exists():

                stat = path.stat()

                rows.append({
                    "fold": fold,
                    "filename": filename,
                    "exists": True,
                    "size_bytes": stat.st_size,
                    "modified_timestamp": stat.st_mtime,
                })

            else:

                rows.append({
                    "fold": fold,
                    "filename": filename,
                    "exists": False,
                    "size_bytes": None,
                    "modified_timestamp": None,
                })

    result = pd.DataFrame(rows)

    save_csv(
        result,
        "step20k_l_checkpoint_file_inventory.csv"
    )

    print(result.to_string(index=False))

    print(
        "\nNOTE: Checkpoint tensors were not loaded."
    )


# ============================================================
# 6. FINAL REPORT
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-L — TRAINING AND SPLIT ARTIFACT INSPECTION")
    print("=" * 88)

    top_summaries, fold_summaries = inspect_summaries()

    history = inspect_training_histories()

    split_columns = inspect_split_file()

    fold_metrics = inspect_fold_metrics()

    inspect_checkpoint_files()

    summary = {
        "step": "20K-L",
        "status": "COMPLETED",
        "read_only": True,
        "retraining_performed": False,
        "checkpoint_loaded": False,
        "checkpoint_modified": False,
        "training_histories_found": len(history),
        "fold_summaries_found": len(fold_summaries),
        "split_columns_detected": split_columns,
        "fold_metrics_available": fold_metrics is not None,
        "source_label_confounding": True,
        "clinical_claim": False,
        "interpretation": (
            "This step inventories and checks available artifacts. "
            "A final leakage conclusion requires confirming the "
            "meaning of each split field and the training code."
        ),
    }

    save_json(
        "step20k_l_summary.json",
        summary
    )

    print("\n" + "=" * 88)
    print("STEP 20K-L SUMMARY")
    print("=" * 88)
    print(json.dumps(summary, indent=4))

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP 20K-L INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
