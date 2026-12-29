
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ============================================================
# STEP 20K-E
# CHECKPOINT SELECTION AND OBJECTIVE ALIGNMENT
# READ-ONLY DIAGNOSTIC
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP20H = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20k_e_checkpoint_objective_alignment"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]

# ============================================================
# 1. HELPERS
# ============================================================

def normalize(value):
    return (
        str(value).strip().lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )

def find_column(df, aliases):

    lookup = {
        normalize(column): column
        for column in df.columns
    }

    for alias in aliases:

        key = normalize(alias)

        if key in lookup:
            return lookup[key]

    # Conservative partial matching.
    for column in df.columns:

        name = normalize(column)

        for alias in aliases:

            key = normalize(alias)

            if key and key in name:
                return column

    return None

def as_float(value):

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value):
        return None

    return value

def spearman_result(x, y):

    data = pd.DataFrame({
        "x": pd.to_numeric(x, errors="coerce"),
        "y": pd.to_numeric(y, errors="coerce"),
    }).dropna()

    if len(data) < 4:
        return {
            "n_epochs": len(data),
            "rho": None,
            "p_value": None,
            "note": "Insufficient epoch observations",
        }

    if data["x"].nunique() < 2 or data["y"].nunique() < 2:
        return {
            "n_epochs": len(data),
            "rho": None,
            "p_value": None,
            "note": "One variable is constant",
        }

    result = spearmanr(
        data["x"],
        data["y"],
    )

    return {
        "n_epochs": len(data),
        "rho": float(result.statistic),
        "p_value": float(result.pvalue),
        "note": (
            "Descriptive epoch-level association; "
            "epochs are not independent observations."
        ),
    }

def read_fold_history(fold):

    folder = STEP20H / f"fold_{fold}"

    path = folder / "training_history.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise RuntimeError(
            f"Fold {fold}: empty training history."
        )

    epoch_col = find_column(
        df,
        ["epoch", "epoch_number"],
    )

    if epoch_col is None:
        raise RuntimeError(
            f"Fold {fold}: epoch column not found. "
            f"Columns: {list(df.columns)}"
        )

    df["epoch"] = pd.to_numeric(
        df[epoch_col],
        errors="raise",
    ).astype(int)

    df = df.sort_values(
        "epoch"
    ).reset_index(drop=True)

    # Identify columns without assuming every history
    # contains all loss components.
    aliases = {
        "train_total": [
            "train_loss",
            "training_loss",
            "train_total_loss",
        ],
        "train_ce": [
            "train_expected_ce",
            "train_ce",
            "train_classification_loss",
        ],
        "train_kl": [
            "train_kl",
            "train_kl_loss",
        ],
        "kl_weight": [
            "kl_weight",
            "current_kl_weight",
            "annealing_weight",
        ],
        "validation_total": [
            "validation_loss",
            "val_loss",
            "validation_total_loss",
        ],
        "validation_sensitivity": [
            "validation_sensitivity",
            "val_sensitivity",
            "validation_recall",
        ],
        "validation_specificity": [
            "validation_specificity",
            "val_specificity",
        ],
        "validation_auc": [
            "validation_auc",
            "val_auc",
            "validation_roc_auc",
        ],
        "validation_accuracy": [
            "validation_accuracy",
            "val_accuracy",
        ],
    }

    column_map = {}

    for key, names in aliases.items():

        column_map[key] = find_column(
            df,
            names,
        )

        source = column_map[key]

        if source is not None:

            df[key] = pd.to_numeric(
                df[source],
                errors="coerce",
            )

    # Checkpoint selected by the recorded minimum validation loss.
    summary = {}

    summary_path = folder / "fold_summary.json"

    if summary_path.exists():

        with summary_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            summary = json.load(f)

    selected_epoch = summary.get("best_epoch")

    if selected_epoch is None:

        if "validation_total" not in df.columns:
            raise RuntimeError(
                f"Fold {fold}: cannot identify selected epoch."
            )

        valid = df.dropna(
            subset=["validation_total"]
        )

        selected_epoch = int(
            valid.loc[
                valid["validation_total"].idxmin(),
                "epoch",
            ]
        )

    selected_epoch = int(selected_epoch)

    df["fold"] = fold

    return df, column_map, selected_epoch

# ============================================================
# 2. LOAD ALL FOLDS
# ============================================================

def load_all():

    histories = {}
    column_maps = {}
    selected_epochs = {}

    for fold in FOLDS:

        df, mapping, selected_epoch = (
            read_fold_history(fold)
        )

        histories[fold] = df
        column_maps[fold] = mapping
        selected_epochs[fold] = selected_epoch

        print("\nFold", fold)
        print("Epochs:", len(df))
        print("Selected epoch:", selected_epoch)
        print(
            "Identified columns:",
            json.dumps(mapping, indent=2),
        )

    return histories, column_maps, selected_epochs

# ============================================================
# 3. BUILD NORMALIZED EPOCH TABLE
# ============================================================

def build_epoch_table(histories, column_maps):

    frames = []

    for fold, df in histories.items():

        result = pd.DataFrame({
            "fold": fold,
            "epoch": df["epoch"],
        })

        for field in [
            "train_total",
            "train_ce",
            "train_kl",
            "kl_weight",
            "validation_total",
            "validation_sensitivity",
            "validation_specificity",
            "validation_auc",
            "validation_accuracy",
        ]:

            if field in df.columns:
                result[field] = df[field]

        # Reconstruct weighted training objective.
        if {
            "train_ce",
            "train_kl",
            "kl_weight",
        }.issubset(result.columns):

            result["reconstructed_train_objective"] = (
                result["train_ce"]
                + result["kl_weight"] * result["train_kl"]
            )

        if {
            "train_total",
            "reconstructed_train_objective",
        }.issubset(result.columns):

            result["train_objective_difference"] = (
                result["train_total"]
                - result["reconstructed_train_objective"]
            )

        frames.append(result)

    return pd.concat(
        frames,
        ignore_index=True,
    )

# ============================================================
# 4. CHECKPOINT SELECTION ALIGNMENT
# ============================================================

def checkpoint_alignment(
    histories,
    selected_epochs,
):

    rows = []

    for fold, df in histories.items():

        selected_epoch = selected_epochs[fold]

        selected = df[
            df["epoch"] == selected_epoch
        ]

        if selected.empty:
            raise RuntimeError(
                f"Fold {fold}: selected epoch absent."
            )

        selected = selected.iloc[0]

        row = {
            "fold": fold,
            "epochs": len(df),
            "selected_epoch": selected_epoch,
        }

        # Minimum validation loss.
        if "validation_total" in df.columns:

            valid = df.dropna(
                subset=["validation_total"]
            )

            minimum = valid.loc[
                valid["validation_total"].idxmin()
            ]

            row["minimum_val_loss_epoch"] = int(
                minimum["epoch"]
            )

            row["minimum_val_loss"] = float(
                minimum["validation_total"]
            )

            row["selected_val_loss"] = as_float(
                selected["validation_total"]
            )

            row["selected_is_minimum_val_loss"] = (
                selected_epoch == int(minimum["epoch"])
            )

        # Maximum validation sensitivity — diagnostic only.
        if "validation_sensitivity" in df.columns:

            valid = df.dropna(
                subset=["validation_sensitivity"]
            )

            maximum = valid.loc[
                valid["validation_sensitivity"].idxmax()
            ]

            row["maximum_sensitivity_epoch_diagnostic"] = int(
                maximum["epoch"]
            )

            row["maximum_sensitivity_diagnostic_only"] = float(
                maximum["validation_sensitivity"]
            )

            row["selected_sensitivity"] = as_float(
                selected["validation_sensitivity"]
            )

        # Maximum validation AUC — diagnostic only.
        if "validation_auc" in df.columns:

            valid = df.dropna(
                subset=["validation_auc"]
            )

            maximum = valid.loc[
                valid["validation_auc"].idxmax()
            ]

            row["maximum_auc_epoch_diagnostic"] = int(
                maximum["epoch"]
            )

            row["maximum_auc_diagnostic_only"] = float(
                maximum["validation_auc"]
            )

            row["selected_auc"] = as_float(
                selected["validation_auc"]
            )

        # Loss components at selected epoch.
        for field in [
            "train_total",
            "train_ce",
            "train_kl",
            "kl_weight",
            "validation_total",
            "validation_sensitivity",
            "validation_specificity",
            "validation_auc",
        ]:

            if field in df.columns:

                row[f"{field}_at_selected"] = as_float(
                    selected[field]
                )

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 5. EPOCH-LEVEL OBJECTIVE ALIGNMENT
# ============================================================

def objective_alignment_correlations(epoch_df):

    rows = []

    pairs = [
        (
            "validation_total",
            "validation_sensitivity",
            "validation_loss_vs_sensitivity",
        ),
        (
            "validation_total",
            "validation_auc",
            "validation_loss_vs_auc",
        ),
        (
            "validation_total",
            "validation_specificity",
            "validation_loss_vs_specificity",
        ),
        (
            "train_total",
            "validation_total",
            "training_loss_vs_validation_loss",
        ),
        (
            "train_ce",
            "validation_sensitivity",
            "training_ce_vs_validation_sensitivity",
        ),
        (
            "train_kl",
            "validation_sensitivity",
            "training_kl_vs_validation_sensitivity",
        ),
        (
            "kl_weight",
            "validation_sensitivity",
            "kl_weight_vs_validation_sensitivity",
        ),
    ]

    for fold, group in epoch_df.groupby("fold"):

        for x_col, y_col, name in pairs:

            if x_col not in group.columns:
                continue

            if y_col not in group.columns:
                continue

            result = spearman_result(
                group[x_col],
                group[y_col],
            )

            rows.append({

                "fold": int(fold),

                "comparison": name,

                "x_variable": x_col,

                "y_variable": y_col,

                **result,
            })

    return pd.DataFrame(rows)

# ============================================================
# 6. LOSS COMPONENT ANALYSIS
# ============================================================

def loss_component_summary(epoch_df):

    rows = []

    for fold, group in epoch_df.groupby("fold"):

        row = {
            "fold": int(fold),
        }

        if "train_ce" in group.columns:

            row["first_train_ce"] = as_float(
                group["train_ce"].iloc[0]
            )

            row["minimum_train_ce"] = as_float(
                group["train_ce"].min()
            )

            row["final_train_ce"] = as_float(
                group["train_ce"].iloc[-1]
            )

        if "train_kl" in group.columns:

            row["first_train_kl"] = as_float(
                group["train_kl"].iloc[0]
            )

            row["minimum_train_kl"] = as_float(
                group["train_kl"].min()
            )

            row["final_train_kl"] = as_float(
                group["train_kl"].iloc[-1]
            )

        if "kl_weight" in group.columns:

            row["first_kl_weight"] = as_float(
                group["kl_weight"].iloc[0]
            )

            row["final_kl_weight"] = as_float(
                group["kl_weight"].iloc[-1]
            )

        if "reconstructed_train_objective" in group.columns:

            row["first_reconstructed_objective"] = as_float(
                group["reconstructed_train_objective"].iloc[0]
            )

            row["minimum_reconstructed_objective"] = as_float(
                group["reconstructed_train_objective"].min()
            )

            row["final_reconstructed_objective"] = as_float(
                group["reconstructed_train_objective"].iloc[-1]
            )

        if "train_objective_difference" in group.columns:

            row["max_abs_objective_reconstruction_error"] = (
                float(
                    group[
                        "train_objective_difference"
                    ].abs().max()
                )
            )

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 7. WITHIN-FOLD EPOCH TRAJECTORY
# ============================================================

def build_trajectory_summary(epoch_df):

    rows = []

    for fold, group in epoch_df.groupby("fold"):

        group = group.sort_values("epoch")

        row = {
            "fold": int(fold),
            "epochs": len(group),
        }

        for field in [
            "validation_total",
            "validation_sensitivity",
            "validation_auc",
            "train_total",
            "train_ce",
            "train_kl",
            "kl_weight",
        ]:

            if field not in group.columns:
                continue

            values = group[field].dropna()

            if values.empty:
                continue

            row[f"{field}_first"] = float(
                values.iloc[0]
            )

            row[f"{field}_last"] = float(
                values.iloc[-1]
            )

            row[f"{field}_minimum"] = float(
                values.min()
            )

            row[f"{field}_maximum"] = float(
                values.max()
            )

            row[f"{field}_range"] = float(
                values.max() - values.min()
            )

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-E — CHECKPOINT OBJECTIVE ALIGNMENT")
    print("=" * 88)

    print("Input:", STEP20H)
    print("Output:", OUTPUT)

    histories, column_maps, selected_epochs = load_all()

    epoch_df = build_epoch_table(
        histories,
        column_maps,
    )

    alignment_df = checkpoint_alignment(
        histories,
        selected_epochs,
    )

    correlation_df = objective_alignment_correlations(
        epoch_df
    )

    loss_df = loss_component_summary(
        epoch_df
    )

    trajectory_df = build_trajectory_summary(
        epoch_df
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    epoch_df.to_csv(
        OUTPUT / "step20k_e_epoch_objective_table.csv",
        index=False,
    )

    alignment_df.to_csv(
        OUTPUT / "step20k_e_checkpoint_alignment.csv",
        index=False,
    )

    correlation_df.to_csv(
        OUTPUT / "step20k_e_epoch_alignment_correlations.csv",
        index=False,
    )

    loss_df.to_csv(
        OUTPUT / "step20k_e_loss_component_summary.csv",
        index=False,
    )

    trajectory_df.to_csv(
        OUTPUT / "step20k_e_validation_trajectory_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {

        "step": "20K-E",

        "status": "COMPLETED",

        "folds": FOLDS,

        "epochs_analyzed": int(len(epoch_df)),

        "selected_epochs": {
            str(fold): int(epoch)
            for fold, epoch in selected_epochs.items()
        },

        "selection_rule_in_existing_training": (
            "Minimum inner-validation evidential loss."
        ),

        "validation_sensitivity_used_for_new_selection": False,

        "validation_auc_used_for_new_selection": False,

        "heldout_oof_used_for_selection": False,

        "new_checkpoints_created": False,

        "retraining_performed": False,

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "outputs": [
            "step20k_e_epoch_objective_table.csv",
            "step20k_e_checkpoint_alignment.csv",
            "step20k_e_epoch_alignment_correlations.csv",
            "step20k_e_loss_component_summary.csv",
            "step20k_e_validation_trajectory_summary.csv",
        ],
    }

    with (
        OUTPUT / "step20k_e_summary.json"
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
    # Terminal output
    # --------------------------------------------------------

    print("\n" + "=" * 88)
    print("CHECKPOINT ALIGNMENT")
    print("=" * 88)

    print(
        alignment_df.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("LOSS COMPONENT SUMMARY")
    print("=" * 88)

    print(
        loss_df.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("EPOCH-LEVEL ALIGNMENT CORRELATIONS")
    print("=" * 88)

    print(
        correlation_df.to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("VALIDATION TRAJECTORY")
    print("=" * 88)

    print(
        trajectory_df.to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP_20K_E_COMPLETED")

if __name__ == "__main__":
    main()