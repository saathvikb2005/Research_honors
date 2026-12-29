
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


# ============================================================
# STEP 20K-C
# TRAINING DYNAMICS AND EVIDENCE STABILITY
# READ-ONLY DIAGNOSTIC
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP20H = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
)

OOF_FILE = STEP20H / "ecd_mil_v2_oof_predictions.csv"

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20k_c_training_dynamics_evidence_stability"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]

EXPECTED_PATIENTS = 122

EPS = 1e-12


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def safe_float(value):

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value):
        return None

    return value


def normalize_name(name):

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).strip().lower(),
    ).strip("_")


def recursive_find_key(obj, target_names):

    if isinstance(obj, dict):

        for key, value in obj.items():

            if normalize_name(key) in target_names:
                return value

        for value in obj.values():

            result = recursive_find_key(
                value,
                target_names,
            )

            if result is not None:
                return result

    elif isinstance(obj, list):

        for value in obj:

            result = recursive_find_key(
                value,
                target_names,
            )

            if result is not None:
                return result

    return None


def load_json(path):

    if not path.exists():
        return {}

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as f:
            return json.load(f)

    except Exception as exc:

        print(
            f"WARNING: Could not read {path.name}: {exc}"
        )

        return {}


# ============================================================
# 2. LOAD TRAINING HISTORIES
# ============================================================

def load_fold_history(fold):

    folder = STEP20H / f"fold_{fold}"

    history_path = (
        folder / "training_history.csv"
    )

    if not history_path.exists():
        raise FileNotFoundError(history_path)

    history = pd.read_csv(history_path)

    if history.empty:
        raise RuntimeError(
            f"Fold {fold}: empty training history."
        )

    history.columns = [
        str(c).strip()
        for c in history.columns
    ]

    history["_fold"] = fold

    # Find epoch column.
    epoch_candidates = [
        c for c in history.columns
        if normalize_name(c) in {
            "epoch",
            "epochs",
            "epoch_number",
        }
    ]

    if not epoch_candidates:
        raise RuntimeError(
            f"Fold {fold}: no epoch column found. "
            f"Columns: {list(history.columns)}"
        )

    epoch_col = epoch_candidates[0]

    history[epoch_col] = pd.to_numeric(
        history[epoch_col],
        errors="raise",
    )

    history = history.sort_values(
        epoch_col
    ).reset_index(drop=True)

    history["_epoch"] = history[epoch_col]

    # Convert numeric-looking columns.
    for column in history.columns:

        if column in {
            "_fold",
            "_epoch",
            epoch_col,
        }:
            continue

        converted = pd.to_numeric(
            history[column],
            errors="coerce",
        )

        if converted.notna().sum() > 0:
            history[column] = converted

    return history, folder


# ============================================================
# 3. IDENTIFY LOSS COLUMNS
# ============================================================

def find_column(df, include_terms, exclude_terms=None):

    exclude_terms = exclude_terms or []

    for column in df.columns:

        name = normalize_name(column)

        if not all(
            term in name
            for term in include_terms
        ):
            continue

        if any(
            term in name
            for term in exclude_terms
        ):
            continue

        return column

    return None


def identify_history_columns(history):

    columns = list(history.columns)

    result = {

        "epoch": "_epoch",

        "train_total_loss": None,

        "validation_total_loss": None,

        "train_ce": None,

        "validation_ce": None,

        "train_kl": None,

        "validation_kl": None,

        "learning_rate": None,
    }

    # Search common naming variants.
    for column in columns:

        name = normalize_name(column)

        if name.startswith("_"):
            continue

        is_train = (
            "train" in name
            or "training" in name
        )

        is_val = (
            "val" in name
            or "valid" in name
        )

        is_loss = (
            "loss" in name
            or "objective" in name
        )

        is_ce = (
            "ce" in name
            or "classification" in name
            or "expected" in name
        )

        is_kl = (
            "kl" in name
            or "regularization" in name
        )

        if is_train and is_loss and not is_ce and not is_kl:

            if result["train_total_loss"] is None:
                result["train_total_loss"] = column

        if is_val and is_loss and not is_ce and not is_kl:

            if result["validation_total_loss"] is None:
                result["validation_total_loss"] = column

        if is_train and is_ce:

            if result["train_ce"] is None:
                result["train_ce"] = column

        if is_val and is_ce:

            if result["validation_ce"] is None:
                result["validation_ce"] = column

        if is_train and is_kl:

            if result["train_kl"] is None:
                result["train_kl"] = column

        if is_val and is_kl:

            if result["validation_kl"] is None:
                result["validation_kl"] = column

        if (
            "lr" in name
            or "learning_rate" in name
        ):
            if result["learning_rate"] is None:
                result["learning_rate"] = column

    return result


# ============================================================
# 4. BEST EPOCH AND CHECKPOINT METADATA
# ============================================================

def inspect_fold_metadata(fold, folder, history, columns):

    summary_candidates = [
        folder / "fold_summary.json",
        folder / "training_summary.json",
        folder / "summary.json",
    ]

    summary = {}

    for path in summary_candidates:

        if path.exists():
            summary = load_json(path)
            break

    best_epoch = recursive_find_key(
        summary,
        {
            "best_epoch",
            "selected_epoch",
            "best_validation_epoch",
        },
    )

    best_epoch_source = "fold_summary"

    if best_epoch is None:

        checkpoint_candidates = [
            folder / "best_model.pt",
            folder / "last_training_state.pt",
        ]

        # We deliberately do not load checkpoint tensors here.
        # Training history is the read-only source of epoch
        # dynamics; checkpoint existence is recorded separately.

        val_col = columns["validation_total_loss"]

        if val_col is not None:

            valid = history[
                history[val_col].notna()
            ]

            if not valid.empty:

                idx = valid[val_col].idxmin()

                best_epoch = int(
                    history.loc[idx, "_epoch"]
                )

                best_epoch_source = (
                    "inferred_minimum_validation_loss"
                )

    if best_epoch is not None:

        best_epoch = int(best_epoch)

    best_checkpoint = (
        folder / "best_model.pt"
    )

    last_checkpoint = (
        folder / "last_training_state.pt"
    )

    return {

        "fold": fold,

        "best_epoch": best_epoch,

        "best_epoch_source": best_epoch_source,

        "history_epochs": int(len(history)),

        "best_checkpoint_exists": (
            best_checkpoint.exists()
        ),

        "last_checkpoint_exists": (
            last_checkpoint.exists()
        ),

        "best_checkpoint_size_mb": (
            round(
                best_checkpoint.stat().st_size
                / (1024 ** 2),
                3,
            )
            if best_checkpoint.exists()
            else None
        ),

        "summary_keys": (
            sorted(summary.keys())
            if isinstance(summary, dict)
            else []
        ),
    }


# ============================================================
# 5. EXTRACT EPOCH-LEVEL TRAINING DYNAMICS
# ============================================================

def build_epoch_table(histories, column_maps):

    frames = []

    for fold, history in histories.items():

        columns = column_maps[fold]

        selected = pd.DataFrame()

        selected["fold"] = history["_fold"]
        selected["epoch"] = history["_epoch"]

        for output_name, source_name in columns.items():

            if (
                output_name in {
                    "epoch",
                    "learning_rate",
                }
                and source_name is None
            ):
                continue

            if source_name is None:
                continue

            if source_name not in history.columns:
                continue

            selected[output_name] = pd.to_numeric(
                history[source_name],
                errors="coerce",
            )

        # Preserve all numeric history fields too.
        for column in history.columns:

            if column.startswith("_"):
                continue

            if column in selected.columns:
                continue

            if pd.api.types.is_numeric_dtype(
                history[column]
            ):
                selected[
                    f"raw_{normalize_name(column)}"
                ] = history[column]

        frames.append(selected)

    return pd.concat(
        frames,
        ignore_index=True,
    )


# ============================================================
# 6. TRAINING / VALIDATION LOSS SUMMARY
# ============================================================

def calculate_fold_training_summary(
    fold,
    history,
    columns,
    metadata,
):

    best_epoch = metadata["best_epoch"]

    result = {

        "fold": fold,

        "epochs_recorded": len(history),

        "best_epoch": best_epoch,

        "best_epoch_source": (
            metadata["best_epoch_source"]
        ),

        "best_checkpoint_exists": (
            metadata["best_checkpoint_exists"]
        ),
    }

    val_col = columns["validation_total_loss"]
    train_col = columns["train_total_loss"]

    if best_epoch is not None:

        best_rows = history[
            history["_epoch"] == best_epoch
        ]

    else:
        best_rows = pd.DataFrame()

    if best_rows.empty:

        result["best_epoch_found_in_history"] = False

    else:

        result["best_epoch_found_in_history"] = True

        if train_col is not None:

            result["train_loss_at_best_epoch"] = (
                safe_float(
                    best_rows.iloc[0][train_col]
                )
            )

        if val_col is not None:

            result["validation_loss_at_best_epoch"] = (
                safe_float(
                    best_rows.iloc[0][val_col]
                )
            )

    if train_col is not None:

        valid_train = history[
            train_col
        ].dropna()

        if not valid_train.empty:

            result["first_train_loss"] = float(
                valid_train.iloc[0]
            )

            result["minimum_train_loss"] = float(
                valid_train.min()
            )

            result["final_train_loss"] = float(
                valid_train.iloc[-1]
            )

    if val_col is not None:

        valid_val = history[
            val_col
        ].dropna()

        if not valid_val.empty:

            result["first_validation_loss"] = float(
                valid_val.iloc[0]
            )

            result["minimum_validation_loss"] = float(
                valid_val.min()
            )

            result["final_validation_loss"] = float(
                valid_val.iloc[-1]
            )

            if best_epoch is not None:

                min_row = history.loc[
                    history[val_col].idxmin()
                ]

                result["minimum_validation_loss_epoch"] = int(
                    min_row["_epoch"]
                )

    # Training-validation gap at selected epoch.
    if (
        "train_loss_at_best_epoch" in result
        and "validation_loss_at_best_epoch" in result
        and result["train_loss_at_best_epoch"] is not None
        and result["validation_loss_at_best_epoch"] is not None
    ):

        result["validation_minus_train_gap_at_best"] = (
            result["validation_loss_at_best_epoch"]
            - result["train_loss_at_best_epoch"]
        )

    # Classification and KL components, if recorded.
    for key in [
        "train_ce",
        "validation_ce",
        "train_kl",
        "validation_kl",
        "learning_rate",
    ]:

        column = columns.get(key)

        if column is None or best_rows.empty:
            continue

        result[f"{key}_at_best_epoch"] = safe_float(
            best_rows.iloc[0][column]
        )

    return result


# ============================================================
# 7. OOF EVIDENCE DIAGNOSTICS
# ============================================================

def load_oof():

    if not OOF_FILE.exists():
        raise FileNotFoundError(OOF_FILE)

    df = pd.read_csv(OOF_FILE)

    required = {
        "patient_id",
        "label",
        "fold",
        "probability_positive",
        "alpha_negative",
        "alpha_positive",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"OOF file missing columns: {sorted(missing)}"
        )

    df["patient_id"] = (
        df["patient_id"].astype(str)
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    df["fold"] = pd.to_numeric(
        df["fold"],
        errors="raise",
    ).astype(int)

    df["alpha_negative"] = pd.to_numeric(
        df["alpha_negative"],
        errors="raise",
    )

    df["alpha_positive"] = pd.to_numeric(
        df["alpha_positive"],
        errors="raise",
    )

    df["probability_positive"] = pd.to_numeric(
        df["probability_positive"],
        errors="raise",
    )

    if len(df) != EXPECTED_PATIENTS:
        raise RuntimeError(
            f"Expected {EXPECTED_PATIENTS} OOF rows; "
            f"found {len(df)}."
        )

    if df["patient_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate patient IDs in OOF predictions."
        )

    if not np.isfinite(
        df[
            [
                "alpha_negative",
                "alpha_positive",
                "probability_positive",
            ]
        ].to_numpy(dtype=float)
    ).all():
        raise FloatingPointError(
            "Non-finite OOF evidence."
        )

    # Correct class-index reconstruction.
    df["evidence_negative"] = (
        df["alpha_negative"] - 1.0
    ).clip(lower=0)

    df["evidence_positive"] = (
        df["alpha_positive"] - 1.0
    ).clip(lower=0)

    df["total_evidence"] = (
        df["evidence_negative"]
        + df["evidence_positive"]
    )

    df["positive_evidence_share"] = (
        df["evidence_positive"]
        / df["total_evidence"].clip(lower=EPS)
    )

    df["insufficiency"] = (
        2.0 / (2.0 + df["total_evidence"])
    )

    df["logit"] = np.log(
        df["alpha_positive"]
        / df["alpha_negative"]
    )

    df["predicted_label"] = (
        df["probability_positive"] >= 0.5
    ).astype(int)

    df["error"] = (
        df["predicted_label"] != df["label"]
    ).astype(int)

    return df


# ============================================================
# 8. FOLD-WISE OOF EVIDENCE SUMMARY
# ============================================================

def build_oof_fold_summary(oof):

    rows = []

    for fold, group in oof.groupby("fold"):

        positive = group[
            group["label"] == 1
        ]

        negative = group[
            group["label"] == 0
        ]

        row = {

            "fold": int(fold),

            "patients": len(group),

            "positive_patients": len(positive),

            "negative_patients": len(negative),

            "errors": int(group["error"].sum()),

            "false_negatives": int(
                (
                    (group["label"] == 1)
                    & (group["predicted_label"] == 0)
                ).sum()
            ),

            "false_positives": int(
                (
                    (group["label"] == 0)
                    & (group["predicted_label"] == 1)
                ).sum()
            ),
        }

        for field in [
            "probability_positive",
            "logit",
            "evidence_positive",
            "evidence_negative",
            "total_evidence",
            "positive_evidence_share",
            "insufficiency",
        ]:

            row[f"{field}_actual_positive_mean"] = (
                float(positive[field].mean())
            )

            row[f"{field}_actual_negative_mean"] = (
                float(negative[field].mean())
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 9. TRAINING HISTORY TREND SUMMARY
# ============================================================

def calculate_trend(history, column):

    if column is None:
        return None

    values = history[
        ["_epoch", column]
    ].dropna()

    if len(values) < 2:
        return None

    x = values["_epoch"].to_numpy(dtype=float)
    y = values[column].to_numpy(dtype=float)

    slope = np.polyfit(
        x,
        y,
        1,
    )[0]

    return float(slope)


def build_trend_summary(histories, column_maps):

    rows = []

    for fold, history in histories.items():

        columns = column_maps[fold]

        train_col = columns["train_total_loss"]
        val_col = columns["validation_total_loss"]

        rows.append({

            "fold": fold,

            "train_loss_slope": calculate_trend(
                history,
                train_col,
            ),

            "validation_loss_slope": calculate_trend(
                history,
                val_col,
            ),

            "train_loss_column": train_col,

            "validation_loss_column": val_col,

            "available_history_columns": "; ".join(
                str(c)
                for c in history.columns
                if not c.startswith("_")
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-C — TRAINING DYNAMICS AND EVIDENCE STABILITY")
    print("=" * 88)

    print("Step20H:", STEP20H)
    print("OOF:", OOF_FILE)
    print("Output:", OUTPUT)

    if not STEP20H.exists():
        raise FileNotFoundError(STEP20H)

    histories = {}
    column_maps = {}
    metadata_rows = []
    fold_training_rows = []

    # --------------------------------------------------------
    # LOAD FIVE FOLD HISTORIES
    # --------------------------------------------------------

    for fold in FOLDS:

        print("\n" + "=" * 88)
        print(f"FOLD {fold}")
        print("=" * 88)

        history, folder = load_fold_history(fold)

        columns = identify_history_columns(
            history
        )

        metadata = inspect_fold_metadata(
            fold,
            folder,
            history,
            columns,
        )

        histories[fold] = history
        column_maps[fold] = columns

        metadata_rows.append(metadata)

        print(
            "Epochs recorded:",
            len(history),
        )

        print(
            "Available columns:",
            list(history.columns),
        )

        print(
            "Identified loss columns:",
            json.dumps(
                columns,
                indent=4,
            ),
        )

        print(
            "Selected best epoch:",
            metadata["best_epoch"],
        )

        print(
            "Best epoch source:",
            metadata["best_epoch_source"],
        )

        fold_training_rows.append(
            calculate_fold_training_summary(
                fold,
                history,
                columns,
                metadata,
            )
        )

    # --------------------------------------------------------
    # COMBINE TRAINING HISTORIES
    # --------------------------------------------------------

    epoch_df = build_epoch_table(
        histories,
        column_maps,
    )

    training_summary_df = pd.DataFrame(
        fold_training_rows
    )

    metadata_df = pd.DataFrame(
        metadata_rows
    )

    trend_df = build_trend_summary(
        histories,
        column_maps,
    )

    # --------------------------------------------------------
    # OOF EVIDENCE
    # --------------------------------------------------------

    oof = load_oof()

    oof_fold_df = build_oof_fold_summary(
        oof
    )

    # --------------------------------------------------------
    # MERGE TRAINING AND OOF FOLD DIAGNOSIS
    # --------------------------------------------------------

    merged_fold_df = training_summary_df.merge(
        oof_fold_df,
        on="fold",
        how="left",
        validate="one_to_one",
    )

    merged_fold_df = merged_fold_df.merge(
        trend_df[
            [
                "fold",
                "train_loss_slope",
                "validation_loss_slope",
            ]
        ],
        on="fold",
        how="left",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # CHECK LOSS COMPONENT AVAILABILITY
    # --------------------------------------------------------

    component_availability = {}

    for key in [
        "train_ce",
        "validation_ce",
        "train_kl",
        "validation_kl",
    ]:

        available = [
            fold
            for fold in FOLDS
            if column_maps[fold].get(key) is not None
        ]

        component_availability[key] = {

            "available_folds": available,

            "fold_count": len(available),

            "available_in_all_folds": (
                len(available) == len(FOLDS)
            ),
        }

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    epoch_df.to_csv(
        OUTPUT / "step20k_c_epoch_level_training_history.csv",
        index=False,
    )

    training_summary_df.to_csv(
        OUTPUT / "step20k_c_fold_training_summary.csv",
        index=False,
    )

    metadata_df.to_csv(
        OUTPUT / "step20k_c_checkpoint_metadata.csv",
        index=False,
    )

    trend_df.to_csv(
        OUTPUT / "step20k_c_training_trends.csv",
        index=False,
    )

    oof.to_csv(
        OUTPUT / "step20k_c_oof_evidence_reconstructed.csv",
        index=False,
    )

    oof_fold_df.to_csv(
        OUTPUT / "step20k_c_oof_fold_evidence_summary.csv",
        index=False,
    )

    merged_fold_df.to_csv(
        OUTPUT / "step20k_c_training_vs_oof_fold_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SUMMARY JSON
    # --------------------------------------------------------

    summary = {

        "step": "20K-C",

        "status": "COMPLETED",

        "folds": FOLDS,

        "training_histories_read": len(histories),

        "oof_patients": len(oof),

        "best_epoch_metadata": metadata_rows,

        "identified_history_columns": {
            str(fold): column_maps[fold]
            for fold in FOLDS
        },

        "loss_component_availability": (
            component_availability
        ),

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "read_only": True,

        "outputs": [
            "step20k_c_epoch_level_training_history.csv",
            "step20k_c_fold_training_summary.csv",
            "step20k_c_checkpoint_metadata.csv",
            "step20k_c_training_trends.csv",
            "step20k_c_oof_evidence_reconstructed.csv",
            "step20k_c_oof_fold_evidence_summary.csv",
            "step20k_c_training_vs_oof_fold_comparison.csv",
        ],
    }

    with (
        OUTPUT / "step20k_c_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            default=str,
        )

    # --------------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("FOLD TRAINING SUMMARY")
    print("=" * 88)

    print(
        training_summary_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("TRAINING TREND SUMMARY")
    print("=" * 88)

    print(
        trend_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("OOF EVIDENCE BY FOLD")
    print("=" * 88)

    print(
        oof_fold_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("TRAINING VS OOF COMPARISON")
    print("=" * 88)

    print(
        merged_fold_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("LOSS COMPONENT AVAILABILITY")
    print("=" * 88)

    print(
        json.dumps(
            component_availability,
            indent=4,
        )
    )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP_20K_C_COMPLETED")


if __name__ == "__main__":
    main()
