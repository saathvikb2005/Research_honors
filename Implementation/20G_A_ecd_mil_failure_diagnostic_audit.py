"""
ECD-MIL STEP 20G-A
FAILURE AND TRAINING INSTABILITY DIAGNOSTIC AUDIT

This is a READ-ONLY diagnostic experiment.

It does not:
- Retrain any model.
- Modify model checkpoints.
- Change classification thresholds.
- Modify OOF predictions.
- Modify preserved fold assignments.
- Change the ECD-MIL architecture.

It investigates:
1. False-negative patient distribution.
2. Fold-wise probability behaviour.
3. Positive versus negative probability separation.
4. Training and validation loss trajectories.
5. Fold-level training summaries.
6. Availability of evidence and uncertainty outputs.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = (
    ROOT
    / "results"
    / "model_development"
)

STEP20D = MODEL_DIR / "step20d_ecd_mil_training"

STEP20E = MODEL_DIR / "step20e_oof_uncertainty_analysis"

STEP20F = MODEL_DIR / "step20f_selective_prediction_analysis"

OOF_PATH = (
    STEP20D
    / "ecd_mil_oof_predictions.csv"
)

OUTPUT_DIR = (
    MODEL_DIR
    / "step20g_a_failure_diagnostic_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. COLUMN ALIASES
# ============================================================

ALIASES = {

    "patient_id": [
        "patient_id",
        "case_uid",
        "case_id",
        "patient",
    ],

    "label": [
        "label",
        "true_label",
        "ground_truth",
        "target",
        "y_true",
    ],

    "probability": [
        "probability_positive",
        "probability",
        "positive_probability",
        "predicted_probability",
    ],

    "prediction": [
        "prediction",
        "predicted_label",
        "y_pred",
    ],

    "fold": [
        "fold",
        "fold_id",
        "test_fold",
    ],

    "cohort": [
        "cohort",
        "dataset",
        "source",
    ],

    "insufficiency": [
        "insufficiency",
        "uncertainty_insufficiency",
        "u_insufficiency",
    ],

    "conflict": [
        "conflict",
        "uncertainty_conflict",
        "u_conflict",
    ],

    "positive_evidence": [
        "positive_evidence",
        "evidence_positive",
        "e_plus",
        "evidence_pos",
    ],

    "negative_evidence": [
        "negative_evidence",
        "evidence_negative",
        "e_minus",
        "evidence_neg",
    ],

    "total_evidence": [
        "total_evidence",
        "evidence_total",
        "evidence_strength",
        "total_strength",
        "evidence_sum",
    ],

    "attention_entropy": [
        "attention_entropy",
        "entropy_attention",
        "normalized_attention_entropy",
    ],
}


# ============================================================
# 3. UTILITIES
# ============================================================

def normalize_name(value):

    return (
        str(value)
        .strip()
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
    )


def resolve_column(
    df,
    aliases,
):

    lookup = {
        normalize_name(column): column
        for column in df.columns
    }

    for alias in aliases:

        key = normalize_name(alias)

        if key in lookup:
            return lookup[key]

    return None


def safe_float(value):

    try:

        result = float(value)

        if np.isfinite(result):
            return result

    except (TypeError, ValueError):
        pass

    return None


def save_json(
    data,
    path,
):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str,
        )


def print_section(title):

    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ============================================================
# 4. FILE INVENTORY
# ============================================================

def inventory_files():

    print_section(
        "SECTION 1 — EXPERIMENT FILE INVENTORY"
    )

    folders = {
        "Step20D": STEP20D,
        "Step20E": STEP20E,
        "Step20F": STEP20F,
    }

    records = []

    for name, folder in folders.items():

        print(f"\n{name}: {folder}")

        if not folder.exists():

            print("  Folder not found.")
            continue

        files = sorted(
            folder.rglob("*")
        )

        for path in files:

            if not path.is_file():
                continue

            records.append({

                "experiment": name,

                "relative_path": str(
                    path.relative_to(ROOT)
                ),

                "filename": path.name,

                "extension": path.suffix.lower(),

                "size_bytes": path.stat().st_size,

            })

    inventory = pd.DataFrame(
        records
    )

    inventory.to_csv(
        OUTPUT_DIR
        / "step20g_a_file_inventory.csv",
        index=False,
    )

    if not inventory.empty:

        print(
            inventory[
                [
                    "experiment",
                    "filename",
                    "extension",
                    "size_bytes",
                ]
            ].to_string(index=False)
        )

    print(
        f"\nTotal files found: {len(inventory)}"
    )

    return inventory


# ============================================================
# 5. OOF DATA
# ============================================================

def load_oof():

    print_section(
        "SECTION 2 — LOAD ORIGINAL OOF PREDICTIONS"
    )

    if not OOF_PATH.exists():

        raise FileNotFoundError(
            f"OOF predictions not found:\n{OOF_PATH}"
        )

    raw = pd.read_csv(
        OOF_PATH
    )

    print(
        f"Rows: {len(raw)}"
    )

    print("\nOriginal OOF columns:")

    for column in raw.columns:

        print(
            f"  - {column}"
        )

    resolved = {}

    for name, aliases in ALIASES.items():

        resolved[name] = resolve_column(
            raw,
            aliases,
        )

    required = [
        "patient_id",
        "label",
        "probability",
        "fold",
    ]

    missing = [
        name
        for name in required
        if resolved[name] is None
    ]

    if missing:

        raise ValueError(
            f"Required OOF columns not found: {missing}\n"
            f"Available columns: {list(raw.columns)}"
        )

    data = pd.DataFrame()

    data["patient_id"] = (
        raw[resolved["patient_id"]]
        .astype(str)
    )

    data["label"] = pd.to_numeric(
        raw[resolved["label"]],
        errors="coerce",
    )

    data["probability"] = pd.to_numeric(
        raw[resolved["probability"]],
        errors="coerce",
    )

    data["fold"] = pd.to_numeric(
        raw[resolved["fold"]],
        errors="coerce",
    )

    for name in [
        "cohort",
        "insufficiency",
        "conflict",
        "positive_evidence",
        "negative_evidence",
        "total_evidence",
        "attention_entropy",
    ]:

        column = resolved[name]

        if column is None:
            continue

        if name == "cohort":

            data[name] = (
                raw[column]
                .astype(str)
            )

        else:

            data[name] = pd.to_numeric(
                raw[column],
                errors="coerce",
            )

    if data.isna()[
        [
            "patient_id",
            "label",
            "probability",
            "fold",
        ]
    ].any().any():

        raise ValueError(
            "Missing required values in OOF predictions."
        )

    if data["patient_id"].duplicated().any():

        raise ValueError(
            "Duplicate patient IDs in OOF predictions."
        )

    data["label"] = data["label"].astype(int)

    data["fold"] = data["fold"].astype(int)

    data["prediction"] = (
        data["probability"] >= 0.5
    ).astype(int)

    data["correct"] = (
        data["prediction"] == data["label"]
    )

    data["error"] = (
        ~data["correct"]
    )

    data["error_type"] = "CORRECT"

    data.loc[
        (data["label"] == 1)
        & (data["prediction"] == 0),
        "error_type",
    ] = "FALSE_NEGATIVE"

    data.loc[
        (data["label"] == 0)
        & (data["prediction"] == 1),
        "error_type",
    ] = "FALSE_POSITIVE"

    print(
        f"\nUnique patients: {data['patient_id'].nunique()}"
    )

    print(
        f"Positive labels: {(data['label'] == 1).sum()}"
    )

    print(
        f"Negative labels: {(data['label'] == 0).sum()}"
    )

    print(
        f"False negatives: {(data['error_type'] == 'FALSE_NEGATIVE').sum()}"
    )

    print(
        f"False positives: {(data['error_type'] == 'FALSE_POSITIVE').sum()}"
    )

    return data, resolved


# ============================================================
# 6. FALSE-NEGATIVE INVESTIGATION
# ============================================================

def analyse_false_negatives(data):

    print_section(
        "SECTION 3 — FALSE-NEGATIVE PATIENT INVESTIGATION"
    )

    fn = data[
        data["error_type"] == "FALSE_NEGATIVE"
    ].copy()

    fn = fn.sort_values(
        [
            "fold",
            "probability",
        ]
    )

    columns = [
        column
        for column in [
            "patient_id",
            "fold",
            "cohort",
            "label",
            "probability",
            "insufficiency",
            "conflict",
            "positive_evidence",
            "negative_evidence",
            "total_evidence",
            "attention_entropy",
        ]
        if column in fn.columns
    ]

    print(
        fn[columns].to_string(
            index=False
        )
    )

    fn.to_csv(
        OUTPUT_DIR
        / "step20g_a_false_negative_patients.csv",
        index=False,
    )

    print("\nFALSE NEGATIVES BY FOLD")

    print(
        fn.groupby("fold")
        .size()
        .rename("false_negatives")
        .to_string()
    )

    if "cohort" in fn.columns:

        print("\nFALSE NEGATIVES BY COHORT")

        print(
            fn.groupby("cohort")
            .size()
            .rename("false_negatives")
            .to_string()
        )

    return fn


# ============================================================
# 7. FOLD-WISE PROBABILITY ANALYSIS
# ============================================================

def analyse_fold_probabilities(data):

    print_section(
        "SECTION 4 — FOLD-WISE PROBABILITY SEPARATION"
    )

    records = []

    for fold in sorted(
        data["fold"].unique()
    ):

        part = data[
            data["fold"] == fold
        ]

        positive = part[
            part["label"] == 1
        ]["probability"]

        negative = part[
            part["label"] == 0
        ]["probability"]

        predictions = part[
            "prediction"
        ]

        tp = int(
            (
                (part["label"] == 1)
                & (predictions == 1)
            ).sum()
        )

        fn = int(
            (
                (part["label"] == 1)
                & (predictions == 0)
            ).sum()
        )

        tn = int(
            (
                (part["label"] == 0)
                & (predictions == 0)
            ).sum()
        )

        fp = int(
            (
                (part["label"] == 0)
                & (predictions == 1)
            ).sum()
        )

        record = {

            "fold": int(fold),

            "patients": int(len(part)),

            "positive_patients": int(
                len(positive)
            ),

            "negative_patients": int(
                len(negative)
            ),

            "positive_probability_mean": (
                float(positive.mean())
            ),

            "positive_probability_median": (
                float(positive.median())
            ),

            "positive_probability_min": (
                float(positive.min())
            ),

            "positive_probability_max": (
                float(positive.max())
            ),

            "negative_probability_mean": (
                float(negative.mean())
            ),

            "negative_probability_median": (
                float(negative.median())
            ),

            "negative_probability_min": (
                float(negative.min())
            ),

            "negative_probability_max": (
                float(negative.max())
            ),

            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,

            "sensitivity": (
                tp / (tp + fn)
                if tp + fn > 0
                else np.nan
            ),

            "specificity": (
                tn / (tn + fp)
                if tn + fp > 0
                else np.nan
            ),

        }

        records.append(record)

    result = pd.DataFrame(
        records
    )

    print(
        result.to_string(
            index=False
        )
    )

    result.to_csv(
        OUTPUT_DIR
        / "step20g_a_fold_probability_analysis.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Positive probability distribution
    # --------------------------------------------------------

    print("\nPOSITIVE PATIENT PROBABILITY DISTRIBUTION")

    print(
        data[
            data["label"] == 1
        ].groupby("fold")[
            "probability"
        ].describe().to_string()
    )

    # --------------------------------------------------------
    # Negative probability distribution
    # --------------------------------------------------------

    print("\nNEGATIVE PATIENT PROBABILITY DISTRIBUTION")

    print(
        data[
            data["label"] == 0
        ].groupby("fold")[
            "probability"
        ].describe().to_string()
    )

    return result


# ============================================================
# 8. EVIDENCE ANALYSIS
# ============================================================

def analyse_evidence(data):

    print_section(
        "SECTION 5 — EVIDENCE AND UNCERTAINTY ANALYSIS"
    )

    available = [
        column
        for column in [
            "positive_evidence",
            "negative_evidence",
            "total_evidence",
            "insufficiency",
            "conflict",
            "attention_entropy",
        ]
        if column in data.columns
    ]

    if not available:

        print(
            "No evidence or uncertainty columns were found."
        )

        return pd.DataFrame()

    print(
        f"Available variables: {available}"
    )

    records = []

    for error_type in [
        "FALSE_NEGATIVE",
        "FALSE_POSITIVE",
        "CORRECT",
    ]:

        part = data[
            data["error_type"] == error_type
        ]

        for variable in available:

            values = part[variable].dropna()

            records.append({

                "group": error_type,

                "variable": variable,

                "n": int(len(values)),

                "mean": (
                    float(values.mean())
                    if len(values)
                    else np.nan
                ),

                "median": (
                    float(values.median())
                    if len(values)
                    else np.nan
                ),

                "std": (
                    float(values.std())
                    if len(values) > 1
                    else np.nan
                ),

                "minimum": (
                    float(values.min())
                    if len(values)
                    else np.nan
                ),

                "maximum": (
                    float(values.max())
                    if len(values)
                    else np.nan
                ),

            })

    result = pd.DataFrame(
        records
    )

    print(
        result.to_string(
            index=False
        )
    )

    result.to_csv(
        OUTPUT_DIR
        / "step20g_a_evidence_group_comparison.csv",
        index=False,
    )

    return result


# ============================================================
# 9. TRAINING HISTORY ANALYSIS
# ============================================================

def analyse_training_histories():

    print_section(
        "SECTION 6 — TRAINING HISTORY ANALYSIS"
    )

    history_files = sorted(
        STEP20D.rglob(
            "training_history.csv"
        )
    )

    print(
        f"Training history files found: {len(history_files)}"
    )

    if not history_files:

        print(
            "No training_history.csv files found."
        )

        return pd.DataFrame()

    records = []

    for path in history_files:

        print("\n" + "-" * 65)

        print(
            f"FILE: {path}"
        )

        history = pd.read_csv(
            path
        )

        print(
            "Columns:",
            list(history.columns)
        )

        if history.empty:

            print("Empty training history.")

            continue

        print("\nFirst five epochs:")

        print(
            history.head().to_string(
                index=False
            )
        )

        print("\nLast five epochs:")

        print(
            history.tail().to_string(
                index=False
            )
        )

        columns = {
            name: resolve_column(
                history,
                aliases,
            )
            for name, aliases in {

                "epoch": [
                    "epoch",
                    "epoch_number",
                ],

                "train_loss": [
                    "train_loss",
                    "training_loss",
                    "loss_train",
                ],

                "val_loss": [
                    "val_loss",
                    "validation_loss",
                    "loss_val",
                ],

                "train_accuracy": [
                    "train_accuracy",
                    "train_acc",
                ],

                "val_accuracy": [
                    "val_accuracy",
                    "validation_accuracy",
                    "val_acc",
                ],

                "train_sensitivity": [
                    "train_sensitivity",
                    "train_recall",
                ],

                "val_sensitivity": [
                    "val_sensitivity",
                    "validation_sensitivity",
                    "val_recall",
                ],

                "learning_rate": [
                    "learning_rate",
                    "lr",
                ],

            }.items()
        }

        fold_number = None

        for parent in path.parents:

            if parent.name.startswith("fold_"):

                try:

                    fold_number = int(
                        parent.name.split("_")[1]
                    )

                except Exception:
                    pass

                break

        if fold_number is None:

            print(
                "Could not infer fold number from directory."
            )

            continue

        record = {

            "fold": fold_number,

            "history_path": str(path),

            "epochs_recorded": int(
                len(history)
            ),

        }

        epoch_column = columns["epoch"]

        if epoch_column is not None:

            record["last_epoch"] = int(
                history[epoch_column].iloc[-1]
            )

        else:

            record["last_epoch"] = len(history)

        train_loss_column = columns["train_loss"]

        val_loss_column = columns["val_loss"]

        if train_loss_column is not None:

            train_loss = pd.to_numeric(
                history[train_loss_column],
                errors="coerce",
            )

            record["first_train_loss"] = safe_float(
                train_loss.iloc[0]
            )

            record["last_train_loss"] = safe_float(
                train_loss.iloc[-1]
            )

            record["minimum_train_loss"] = safe_float(
                train_loss.min()
            )

        else:

            train_loss = None

        if val_loss_column is not None:

            val_loss = pd.to_numeric(
                history[val_loss_column],
                errors="coerce",
            )

            record["first_val_loss"] = safe_float(
                val_loss.iloc[0]
            )

            record["last_val_loss"] = safe_float(
                val_loss.iloc[-1]
            )

            record["minimum_val_loss"] = safe_float(
                val_loss.min()
            )

            best_index = val_loss.idxmin()

            record["best_val_loss_epoch"] = int(
                history.loc[
                    best_index,
                    epoch_column,
                ]
                if epoch_column is not None
                else best_index + 1
            )

        else:

            val_loss = None

        if (
            train_loss is not None
            and val_loss is not None
        ):

            record["final_train_val_gap"] = safe_float(
                val_loss.iloc[-1]
                - train_loss.iloc[-1]
            )

            record["best_train_loss"] = safe_float(
                train_loss.min()
            )

            record["best_val_loss"] = safe_float(
                val_loss.min()
            )

        for metric_name in [
            "train_accuracy",
            "val_accuracy",
            "train_sensitivity",
            "val_sensitivity",
            "learning_rate",
        ]:

            column = columns[metric_name]

            if column is None:
                continue

            values = pd.to_numeric(
                history[column],
                errors="coerce",
            )

            record[
                f"last_{metric_name}"
            ] = safe_float(
                values.iloc[-1]
            )

        records.append(record)

    result = pd.DataFrame(
        records
    )

    if not result.empty:

        result = result.sort_values(
            "fold"
        )

        print_section(
            "TRAINING HISTORY SUMMARY"
        )

        print(
            result.to_string(
                index=False
            )
        )

        result.to_csv(
            OUTPUT_DIR
            / "step20g_a_training_history_summary.csv",
            index=False,
        )

    return result


# ============================================================
# 10. FOLD SUMMARY JSON FILES
# ============================================================

def inspect_fold_summaries():

    print_section(
        "SECTION 7 — EXISTING FOLD SUMMARY FILES"
    )

    files = sorted(
        STEP20D.rglob(
            "fold_summary.json"
        )
    )

    print(
        f"Fold summary files found: {len(files)}"
    )

    records = []

    for path in files:

        print("\n" + "-" * 65)

        print(path)

        try:

            with path.open(
                "r",
                encoding="utf-8",
            ) as file:

                content = json.load(file)

            print(
                json.dumps(
                    content,
                    indent=2,
                )[:6000]
            )

            records.append({

                "path": str(path),

                "content": content,

            })

        except Exception as error:

            print(
                f"Could not read JSON: {error}"
            )

    save_json(
        records,
        OUTPUT_DIR
        / "step20g_a_fold_summary_inventory.json",
    )

    return records


# ============================================================
# 11. ERROR DISTRIBUTION BY COHORT
# ============================================================

def analyse_cohort_errors(data):

    print_section(
        "SECTION 8 — ERROR DISTRIBUTION BY COHORT"
    )

    if "cohort" not in data.columns:

        print(
            "Cohort column not found."
        )

        return

    result = (
        data.groupby(
            [
                "cohort",
                "error_type",
            ]
        )
        .size()
        .unstack(
            fill_value=0
        )
    )

    print(
        result.to_string()
    )

    result.to_csv(
        OUTPUT_DIR
        / "step20g_a_cohort_error_distribution.csv"
    )


# ============================================================
# 12. FINAL REPORT
# ============================================================

def main():

    print_section(
        "ECD-MIL STEP 20G-A — FAILURE DIAGNOSTIC AUDIT"
    )

    print(
        f"Project root: {ROOT}"
    )

    print(
        f"Output folder: {OUTPUT_DIR}"
    )

    inventory = inventory_files()

    data, resolved = load_oof()

    false_negatives = analyse_false_negatives(
        data
    )

    fold_results = analyse_fold_probabilities(
        data
    )

    evidence_results = analyse_evidence(
        data
    )

    history_results = analyse_training_histories()

    fold_summaries = inspect_fold_summaries()

    analyse_cohort_errors(
        data
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {

        "step": "20G-A",

        "purpose": (
            "Read-only ECD-MIL failure and training instability audit"
        ),

        "patients": int(len(data)),

        "false_negatives": int(
            len(false_negatives)
        ),

        "false_positives": int(
            (
                data["error_type"]
                == "FALSE_POSITIVE"
            ).sum()
        ),

        "folds": sorted(
            data["fold"].unique().tolist()
        ),

        "available_oof_columns": (
            list(data.columns)
        ),

        "original_oof_columns": (
            list(resolved.keys())
        ),

        "training_history_files": int(
            len(history_results)
        ),

        "fold_summary_files": int(
            len(fold_summaries)
        ),

        "diagnostic_output_files": [
            "step20g_a_file_inventory.csv",
            "step20g_a_false_negative_patients.csv",
            "step20g_a_fold_probability_analysis.csv",
            "step20g_a_evidence_group_comparison.csv",
            "step20g_a_training_history_summary.csv",
            "step20g_a_fold_summary_inventory.json",
            "step20g_a_cohort_error_distribution.csv",
        ],

        "limitations": [

            "This is a diagnostic audit, not a new model experiment.",

            "OOF predictions are not independent external validation.",

            "Training and validation histories are not held-out test performance.",

            "No architecture or threshold changes were made.",

            "Source-label confounding remains unresolved.",

        ],

    }

    save_json(
        summary,
        OUTPUT_DIR
        / "step20g_a_diagnostic_summary.json",
    )

    print_section(
        "STEP 20G-A COMPLETED"
    )

    print(
        f"Patients analysed: {len(data)}"
    )

    print(
        f"False negatives: {len(false_negatives)}"
    )

    print(
        f"Training histories: {len(history_results)}"
    )

    print(
        f"Fold summaries: {len(fold_summaries)}"
    )

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    print(
        "\nOriginal predictions and model checkpoints were not modified."
    )


if __name__ == "__main__":

    main()