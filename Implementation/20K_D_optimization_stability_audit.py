
from pathlib import Path
import json
import numpy as np
import pandas as pd


# ============================================================
# STEP 20K-D
# OPTIMIZATION STABILITY AUDIT
# READ-ONLY
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP20H = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20k_d_optimization_stability_audit"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]


# ============================================================
# 1. HELPERS
# ============================================================

def norm(name):
    return (
        str(name).strip().lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def numeric_column(df, candidates):

    lookup = {
        norm(c): c
        for c in df.columns
    }

    for candidate in candidates:

        key = norm(candidate)

        if key in lookup:
            return lookup[key]

    return None


def safe_number(value):

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value):
        return None

    return value


def load_json(path):

    if not path.exists():
        return {}

    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        print(f"WARNING: Could not read {path.name}: {exc}")
        return {}


def find_nested_value(obj, names):

    targets = {norm(x) for x in names}

    if isinstance(obj, dict):

        for key, value in obj.items():

            if norm(key) in targets:
                return value

        for value in obj.values():

            result = find_nested_value(value, names)

            if result is not None:
                return result

    elif isinstance(obj, list):

        for value in obj:

            result = find_nested_value(value, names)

            if result is not None:
                return result

    return None


# ============================================================
# 2. LOAD HISTORY AND SUMMARY
# ============================================================

def load_fold(fold):

    folder = STEP20H / f"fold_{fold}"

    history_path = folder / "training_history.csv"

    if not history_path.exists():
        raise FileNotFoundError(history_path)

    history = pd.read_csv(history_path)

    if history.empty:
        raise RuntimeError(f"Fold {fold}: empty history.")

    epoch_col = numeric_column(
        history,
        ["epoch", "epoch_number"],
    )

    if epoch_col is None:
        raise RuntimeError(
            f"Fold {fold}: epoch column missing."
        )

    history[epoch_col] = pd.to_numeric(
        history[epoch_col],
        errors="raise",
    )

    history = history.sort_values(
        epoch_col
    ).reset_index(drop=True)

    history["fold"] = fold
    history["epoch_number"] = history[epoch_col]

    numeric_candidates = [
        "kl_weight",
        "train_loss",
        "train_expected_ce",
        "train_kl",
        "successful_updates",
        "skipped_updates",
        "runtime_seconds",
        "learning_rate",
        "validation_loss",
        "validation_accuracy",
        "validation_sensitivity",
        "validation_specificity",
        "validation_auc",
        "learning_rate_after_scheduler",
        "gradscaler_scale",
        "best_so_far",
    ]

    for candidate in numeric_candidates:

        column = numeric_column(
            history,
            [candidate],
        )

        if column is not None:
            history[candidate] = pd.to_numeric(
                history[column],
                errors="coerce",
            )

    summary = {}

    for filename in [
        "fold_summary.json",
        "training_summary.json",
        "summary.json",
    ]:

        path = folder / filename

        if path.exists():
            summary = load_json(path)
            break

    return history, summary, folder


# ============================================================
# 3. EPOCH-LEVEL DIAGNOSTICS
# ============================================================

def epoch_diagnostics(fold, history):

    rows = []

    for _, row in history.iterrows():

        record = {
            "fold": fold,
            "epoch": int(row["epoch_number"]),
        }

        fields = [
            "kl_weight",
            "train_loss",
            "train_expected_ce",
            "train_kl",
            "successful_updates",
            "skipped_updates",
            "runtime_seconds",
            "learning_rate",
            "validation_loss",
            "validation_accuracy",
            "validation_sensitivity",
            "validation_specificity",
            "validation_auc",
            "learning_rate_after_scheduler",
            "gradscaler_scale",
            "best_so_far",
        ]

        for field in fields:

            if field in history.columns:
                record[field] = safe_number(row[field])

        # Calculate skip fraction when counts are available.
        successful = record.get("successful_updates")
        skipped = record.get("skipped_updates")

        if successful is not None and skipped is not None:

            total = successful + skipped

            record["total_update_attempts"] = total

            record["skipped_update_fraction"] = (
                skipped / total if total > 0 else None
            )

        rows.append(record)

    return pd.DataFrame(rows)


# ============================================================
# 4. FOLD-LEVEL OPTIMIZATION SUMMARY
# ============================================================

def summarize_fold(fold, history, summary, folder):

    result = {
        "fold": fold,
        "epochs_recorded": len(history),
    }

    # Best epoch from summary.
    best_epoch = find_nested_value(
        summary,
        [
            "best_epoch",
            "selected_epoch",
            "best_validation_epoch",
        ],
    )

    if best_epoch is not None:
        best_epoch = int(best_epoch)

    result["best_epoch"] = best_epoch

    # Update totals.
    for field in [
        "successful_updates",
        "skipped_updates",
    ]:

        if field in history.columns:

            values = pd.to_numeric(
                history[field],
                errors="coerce",
            ).dropna()

            result[f"{field}_total"] = (
                int(values.sum())
                if not values.empty
                else None
            )

    successful = result.get("successful_updates_total")
    skipped = result.get("skipped_updates_total")

    if successful is not None and skipped is not None:

        attempts = successful + skipped

        result["total_update_attempts"] = attempts

        result["overall_skipped_fraction"] = (
            skipped / attempts if attempts else None
        )

    # Scaler behaviour.
    if "gradscaler_scale" in history.columns:

        scaler = history[
            "gradscaler_scale"
        ].dropna()

        if not scaler.empty:

            result["gradscaler_first"] = float(
                scaler.iloc[0]
            )

            result["gradscaler_last"] = float(
                scaler.iloc[-1]
            )

            result["gradscaler_min"] = float(
                scaler.min()
            )

            result["gradscaler_max"] = float(
                scaler.max()
            )

            result["gradscaler_changed"] = bool(
                scaler.nunique() > 1
            )

    # Learning rate.
    for field in [
        "learning_rate",
        "learning_rate_after_scheduler",
    ]:

        if field in history.columns:

            values = history[field].dropna()

            if not values.empty:

                result[f"{field}_first"] = float(
                    values.iloc[0]
                )

                result[f"{field}_last"] = float(
                    values.iloc[-1]
                )

                result[f"{field}_minimum"] = float(
                    values.min()
                )

                result[f"{field}_unique_values"] = int(
                    values.nunique()
                )

    # KL schedule.
    if "kl_weight" in history.columns:

        values = history["kl_weight"].dropna()

        if not values.empty:

            result["kl_weight_first"] = float(
                values.iloc[0]
            )

            result["kl_weight_last"] = float(
                values.iloc[-1]
            )

            result["kl_weight_unique_values"] = int(
                values.nunique()
            )

            result["kl_weight_monotonic_non_decreasing"] = bool(
                values.is_monotonic_increasing
            )

    # Validation performance.
    for field in [
        "validation_loss",
        "validation_sensitivity",
        "validation_specificity",
        "validation_auc",
    ]:

        if field in history.columns:

            values = history[field].dropna()

            if not values.empty:

                result[f"{field}_first"] = float(
                    values.iloc[0]
                )

                result[f"{field}_best"] = float(
                    values.min()
                    if field == "validation_loss"
                    else values.max()
                )

                result[f"{field}_last"] = float(
                    values.iloc[-1]
                )

    # Best checkpoint epoch validation row.
    if best_epoch is not None:

        best_rows = history[
            history["epoch_number"] == best_epoch
        ]

        if not best_rows.empty:

            best_row = best_rows.iloc[0]

            for field in [
                "validation_loss",
                "validation_sensitivity",
                "validation_specificity",
                "validation_auc",
                "train_loss",
                "train_expected_ce",
                "train_kl",
                "kl_weight",
                "learning_rate",
                "gradscaler_scale",
            ]:

                if field in history.columns:

                    result[
                        f"{field}_at_best_epoch"
                    ] = safe_number(best_row[field])

    # Checkpoint existence.
    result["best_checkpoint_exists"] = (
        folder / "best_model.pt"
    ).exists()

    result["last_checkpoint_exists"] = (
        folder / "last_training_state.pt"
    ).exists()

    return result


# ============================================================
# 5. SCHEDULER AND TRAINING EVENT AUDIT
# ============================================================

def scheduler_events(epoch_df):

    rows = []

    for fold, group in epoch_df.groupby("fold"):

        group = group.sort_values("epoch")

        lr_col = "learning_rate_after_scheduler"

        if lr_col not in group.columns:
            lr_col = "learning_rate"

        if lr_col not in group.columns:
            continue

        previous = None

        for _, row in group.iterrows():

            current = safe_number(row.get(lr_col))

            if current is None:
                continue

            if previous is not None and current < previous - 1e-15:

                rows.append({

                    "fold": int(fold),

                    "epoch": int(row["epoch"]),

                    "event": "learning_rate_reduction",

                    "previous_lr": previous,

                    "new_lr": current,

                    "relative_reduction": (
                        (previous - current) / previous
                        if previous > 0
                        else None
                    ),
                })

            previous = current

    return pd.DataFrame(rows)


# ============================================================
# 6. VALIDATION CHECKPOINT SELECTION
# ============================================================

def validation_selection_audit(epoch_df, fold_summary):

    rows = []

    for fold, group in epoch_df.groupby("fold"):

        group = group.sort_values("epoch")

        summary_row = fold_summary[
            fold_summary["fold"] == fold
        ].iloc[0]

        selected_epoch = summary_row["best_epoch"]

        if pd.isna(selected_epoch):
            selected_epoch = None
        else:
            selected_epoch = int(selected_epoch)

        if "validation_loss" in group.columns:

            valid = group[
                group["validation_loss"].notna()
            ]

            if not valid.empty:

                min_row = valid.loc[
                    valid["validation_loss"].idxmin()
                ]

                min_loss_epoch = int(
                    min_row["epoch"]
                )

                min_loss = float(
                    min_row["validation_loss"]
                )

            else:
                min_loss_epoch = None
                min_loss = None

        else:
            min_loss_epoch = None
            min_loss = None

        selected_row = group[
            group["epoch"] == selected_epoch
        ] if selected_epoch is not None else pd.DataFrame()

        record = {

            "fold": int(fold),

            "selected_best_epoch": selected_epoch,

            "minimum_validation_loss_epoch": min_loss_epoch,

            "minimum_validation_loss": min_loss,

            "selected_epoch_matches_minimum_val_loss": (
                selected_epoch == min_loss_epoch
                if selected_epoch is not None
                and min_loss_epoch is not None
                else None
            ),
        }

        if not selected_row.empty:

            selected = selected_row.iloc[0]

            for field in [
                "validation_loss",
                "validation_sensitivity",
                "validation_specificity",
                "validation_auc",
                "successful_updates",
                "skipped_updates",
                "gradscaler_scale",
                "learning_rate",
                "kl_weight",
            ]:

                if field in group.columns:

                    record[
                        f"{field}_at_selected_epoch"
                    ] = safe_number(selected[field])

        # Best validation sensitivity/AUC are diagnostic only.
        # They are not used to select a checkpoint.
        for field in [
            "validation_sensitivity",
            "validation_auc",
        ]:

            if field in group.columns:

                valid = group[field].dropna()

                if not valid.empty:

                    record[
                        f"{field}_maximum_diagnostic_only"
                    ] = float(valid.max())

                    record[
                        f"{field}_maximum_epoch_diagnostic_only"
                    ] = int(
                        group.loc[
                            group[field].idxmax(),
                            "epoch",
                        ]
                    )

        rows.append(record)

    return pd.DataFrame(rows)


# ============================================================
# 7. CONSERVATIVE FOLD FLAGS
# ============================================================

def classify_fold(row):

    flags = []

    epochs = row.get("epochs_recorded")

    best_epoch = row.get("best_epoch")

    if (
        best_epoch is not None
        and not pd.isna(best_epoch)
        and int(best_epoch) == 1
    ):
        flags.append("best_checkpoint_at_epoch_1")

    skipped_fraction = row.get(
        "overall_skipped_fraction"
    )

    if (
        skipped_fraction is not None
        and not pd.isna(skipped_fraction)
        and skipped_fraction > 0.05
    ):
        flags.append("skipped_updates_over_5_percent")

    scaler_changed = row.get(
        "gradscaler_changed"
    )

    if scaler_changed is True:
        flags.append("gradscaler_scale_changed")

    if (
        epochs is not None
        and not pd.isna(epochs)
        and int(epochs) <= 8
    ):
        flags.append("short_training_run")

    return ";".join(flags) if flags else "no_flag_from_rules"


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-D — OPTIMIZATION STABILITY AUDIT")
    print("=" * 88)

    print("Input:", STEP20H)
    print("Output:", OUTPUT)

    histories = {}
    summaries = {}
    folders = {}

    epoch_frames = []
    fold_rows = []

    # --------------------------------------------------------
    # Read each fold
    # --------------------------------------------------------

    for fold in FOLDS:

        print("\n" + "=" * 88)
        print(f"FOLD {fold}")
        print("=" * 88)

        history, summary, folder = load_fold(fold)

        histories[fold] = history
        summaries[fold] = summary
        folders[fold] = folder

        epoch_df = epoch_diagnostics(
            fold,
            history,
        )

        epoch_frames.append(epoch_df)

        fold_rows.append(
            summarize_fold(
                fold,
                history,
                summary,
                folder,
            )
        )

        print("Epochs:", len(history))

        print(
            "Successful updates:",
            int(
                history["successful_updates"].sum()
            ) if "successful_updates" in history.columns
            else "NOT_RECORDED",
        )

        print(
            "Skipped updates:",
            int(
                history["skipped_updates"].sum()
            ) if "skipped_updates" in history.columns
            else "NOT_RECORDED",
        )

        if "gradscaler_scale" in history.columns:

            print(
                "GradScaler values:",
                history["gradscaler_scale"]
                .dropna()
                .unique()
                .tolist(),
            )

        if "learning_rate_after_scheduler" in history.columns:

            print(
                "Learning rates after scheduler:",
                history["learning_rate_after_scheduler"]
                .dropna()
                .unique()
                .tolist(),
            )

        if "kl_weight" in history.columns:

            print(
                "KL weights:",
                history["kl_weight"]
                .dropna()
                .unique()
                .tolist(),
            )

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    epoch_df = pd.concat(
        epoch_frames,
        ignore_index=True,
    )

    fold_summary = pd.DataFrame(
        fold_rows
    )

    # --------------------------------------------------------
    # Additional analyses
    # --------------------------------------------------------

    scheduler_df = scheduler_events(
        epoch_df
    )

    selection_df = validation_selection_audit(
        epoch_df,
        fold_summary,
    )

    fold_summary["diagnostic_flags"] = (
        fold_summary.apply(
            classify_fold,
            axis=1,
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    epoch_df.to_csv(
        OUTPUT / "step20k_d_epoch_optimization_diagnostics.csv",
        index=False,
    )

    fold_summary.to_csv(
        OUTPUT / "step20k_d_fold_optimization_summary.csv",
        index=False,
    )

    scheduler_df.to_csv(
        OUTPUT / "step20k_d_scheduler_events.csv",
        index=False,
    )

    selection_df.to_csv(
        OUTPUT / "step20k_d_checkpoint_selection_audit.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Summary JSON
    # --------------------------------------------------------

    summary = {

        "step": "20K-D",

        "status": "COMPLETED",

        "read_only": True,

        "folds": FOLDS,

        "total_epochs": int(len(epoch_df)),

        "total_successful_updates": (
            int(fold_summary["successful_updates_total"].sum())
            if "successful_updates_total" in fold_summary.columns
            and fold_summary["successful_updates_total"].notna().any()
            else None
        ),

        "total_skipped_updates": (
            int(fold_summary["skipped_updates_total"].sum())
            if "skipped_updates_total" in fold_summary.columns
            and fold_summary["skipped_updates_total"].notna().any()
            else None
        ),

        "learning_rate_reduction_events": len(
            scheduler_df
        ),

        "fold_diagnostic_flags": {
            str(row["fold"]): row["diagnostic_flags"]
            for _, row in fold_summary.iterrows()
        },

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "outputs": [
            "step20k_d_epoch_optimization_diagnostics.csv",
            "step20k_d_fold_optimization_summary.csv",
            "step20k_d_scheduler_events.csv",
            "step20k_d_checkpoint_selection_audit.csv",
        ],
    }

    with (
        OUTPUT / "step20k_d_summary.json"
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
    # Terminal report
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("FOLD OPTIMIZATION SUMMARY")
    print("=" * 88)

    print(
        fold_summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("CHECKPOINT SELECTION AUDIT")
    print("=" * 88)

    print(
        selection_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("LEARNING RATE REDUCTION EVENTS")
    print("=" * 88)

    if scheduler_df.empty:
        print("No recorded learning-rate reductions.")
    else:
        print(
            scheduler_df.to_string(
                index=False
            )
        )

    print("\n" + "=" * 88)
    print("TOTALS")
    print("=" * 88)

    print(
        "Successful updates:",
        summary["total_successful_updates"],
    )

    print(
        "Skipped updates:",
        summary["total_skipped_updates"],
    )

    print(
        "Learning-rate reductions:",
        summary["learning_rate_reduction_events"],
    )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP_20K_D_COMPLETED")


if __name__ == "__main__":
    main()
