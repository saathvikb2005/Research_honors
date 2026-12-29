
from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ============================================================
# STEP 20K-F
# VALIDATION PROBABILITY TRAJECTORY AUDIT
# READ-ONLY
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP20H = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20k_f_validation_probability_trajectory_audit"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]

EXPECTED_VALIDATION_PATIENTS_PER_FOLD = 15

EPS = 1e-12

# ============================================================
# 1. HELPERS
# ============================================================

def norm(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")

def find_column(df, aliases):

    lookup = {
        norm(column): column
        for column in df.columns
    }

    for alias in aliases:

        key = norm(alias)

        if key in lookup:
            return lookup[key]

    return None

def numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )

def safe_auc(labels, probabilities):

    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if len(np.unique(labels)) != 2:
        return None

    return float(
        roc_auc_score(
            labels,
            probabilities,
        )
    )

def safe_mean(series):

    values = numeric(series).dropna()

    if values.empty:
        return None

    return float(values.mean())

def safe_quantile(series, q):

    values = numeric(series).dropna()

    if values.empty:
        return None

    return float(values.quantile(q))

def write_json(path, data):

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            default=str,
        )

# ============================================================
# 2. LOAD EPOCH-LEVEL TRAINING HISTORIES
# ============================================================

def load_history(fold):

    folder = STEP20H / f"fold_{fold}"

    path = folder / "training_history.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    epoch_col = find_column(
        df,
        ["epoch", "epoch_number"],
    )

    if epoch_col is None:
        raise RuntimeError(
            f"Fold {fold}: epoch column missing."
        )

    df["epoch"] = numeric(
        df[epoch_col]
    ).astype(int)

    aliases = {
        "validation_loss": [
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
        "validation_accuracy": [
            "validation_accuracy",
            "val_accuracy",
        ],
        "validation_auc": [
            "validation_auc",
            "val_auc",
            "validation_roc_auc",
        ],
        "train_loss": [
            "train_loss",
            "training_loss",
            "train_total_loss",
        ],
    }

    for target, candidates in aliases.items():

        source = find_column(
            df,
            candidates,
        )

        if source is not None:
            df[target] = numeric(df[source])

    df["fold"] = fold

    return df

# ============================================================
# 3. SEARCH FOR SAVED VALIDATION PREDICTIONS
# ============================================================

def discover_validation_prediction_files():

    candidates = []

    excluded_terms = [
        "heldout",
        "held_out",
        "test",
        "oof",
        "out_of_fold",
        "external",
    ]

    for fold in FOLDS:

        folder = STEP20H / f"fold_{fold}"

        if not folder.exists():
            continue

        for path in folder.rglob("*.csv"):

            filename = norm(path.stem)

            # Avoid using training histories as prediction files.
            if "training_history" in filename:
                continue

            # Do not mistake held-out or OOF predictions
            # for internal-validation predictions.
            if any(
                term in filename
                for term in excluded_terms
            ):
                continue

            # Prefer explicitly named validation prediction files.
            has_validation_name = (
                "validation" in filename
                or "valid" in filename
                or "val_" in filename
            )

            if not has_validation_name:
                continue

            try:
                preview = pd.read_csv(
                    path,
                    nrows=5,
                )
            except Exception:
                continue

            patient_col = find_column(
                preview,
                ["patient_id", "case_uid", "patient"],
            )

            label_col = find_column(
                preview,
                ["label", "target", "ground_truth"],
            )

            probability_col = find_column(
                preview,
                [
                    "probability_positive",
                    "positive_probability",
                    "prob_positive",
                    "probability",
                    "prob",
                ],
            )

            if (
                patient_col is None
                or label_col is None
                or probability_col is None
            ):
                continue

            candidates.append({
                "fold": fold,
                "path": str(path),
                "patient_column": patient_col,
                "label_column": label_col,
                "probability_column": probability_col,
            })

    return candidates

# ============================================================
# 4. READ AND NORMALIZE VALIDATION PREDICTIONS
# ============================================================

def load_validation_prediction(candidate):

    path = Path(candidate["path"])

    df = pd.read_csv(path)

    patient_col = candidate["patient_column"]
    label_col = candidate["label_column"]
    probability_col = candidate["probability_column"]

    epoch_col = find_column(
        df,
        ["epoch", "epoch_number", "checkpoint_epoch"],
    )

    result = pd.DataFrame({

        "fold": candidate["fold"],

        "patient_id": df[patient_col].astype(str),

        "label": numeric(
            df[label_col]
        ),

        "probability_positive": numeric(
            df[probability_col]
        ),
    })

    if epoch_col is not None:

        result["epoch"] = numeric(
            df[epoch_col]
        )

    else:

        # A single prediction file may represent the selected
        # checkpoint. Do not assign an invented epoch.
        result["epoch"] = np.nan

    result["source_file"] = str(path)

    result = result.dropna(
        subset=[
            "patient_id",
            "label",
            "probability_positive",
        ]
    )

    result["label"] = result["label"].astype(int)

    if not set(result["label"].unique()).issubset({0, 1}):
        raise ValueError(
            f"Unexpected labels in {path}"
        )

    if not np.isfinite(
        result["probability_positive"].to_numpy()
    ).all():
        raise ValueError(
            f"Non-finite probabilities in {path}"
        )

    if (
        (result["probability_positive"] < 0).any()
        or (result["probability_positive"] > 1).any()
    ):
        raise ValueError(
            f"Probabilities outside [0,1] in {path}"
        )

    return result

# ============================================================
# 5. VALIDATE AND ANALYSE PREDICTION RECORDS
# ============================================================

def analyze_prediction_group(group):

    group = group.copy()

    y = group["label"].to_numpy(dtype=int)

    p = group[
        "probability_positive"
    ].to_numpy(dtype=float)

    predicted = (p >= 0.5).astype(int)

    tp = int(((y == 1) & (predicted == 1)).sum())
    tn = int(((y == 0) & (predicted == 0)).sum())
    fp = int(((y == 0) & (predicted == 1)).sum())
    fn = int(((y == 1) & (predicted == 0)).sum())

    positives = group[
        group["label"] == 1
    ]["probability_positive"]

    negatives = group[
        group["label"] == 0
    ]["probability_positive"]

    return {

        "patients": len(group),

        "positive_patients": int((y == 1).sum()),

        "negative_patients": int((y == 0).sum()),

        "positive_probability_mean": safe_mean(positives),

        "negative_probability_mean": safe_mean(negatives),

        "positive_probability_median": safe_quantile(
            positives, 0.50
        ),

        "negative_probability_median": safe_quantile(
            negatives, 0.50
        ),

        "positive_probability_q10": safe_quantile(
            positives, 0.10
        ),

        "positive_probability_q90": safe_quantile(
            positives, 0.90
        ),

        "negative_probability_q10": safe_quantile(
            negatives, 0.10
        ),

        "negative_probability_q90": safe_quantile(
            negatives, 0.90
        ),

        "mean_probability_gap": (
            safe_mean(positives)
            - safe_mean(negatives)
            if len(positives) and len(negatives)
            else None
        ),

        "roc_auc": safe_auc(y, p),

        "sensitivity_at_0_5": (
            tp / (tp + fn)
            if tp + fn > 0
            else None
        ),

        "specificity_at_0_5": (
            tn / (tn + fp)
            if tn + fp > 0
            else None
        ),

        "accuracy_at_0_5": (
            (tp + tn) / len(group)
            if len(group)
            else None
        ),

        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }

# ============================================================
# 6. BUILD PER-EPOCH PROBABILITY TRAJECTORY
# ============================================================

def build_probability_trajectory(predictions):

    rows = []

    if predictions.empty:
        return pd.DataFrame()

    known_epochs = predictions[
        predictions["epoch"].notna()
    ]

    if known_epochs.empty:
        return pd.DataFrame()

    for (fold, epoch), group in known_epochs.groupby(
        ["fold", "epoch"]
    ):

        metrics = analyze_prediction_group(group)

        rows.append({
            "fold": int(fold),
            "epoch": int(epoch),
            **metrics,
        })

    return pd.DataFrame(rows)

# ============================================================
# 7. AUDIT SINGLE-CHECKPOINT PREDICTIONS
# ============================================================

def build_single_checkpoint_summary(predictions):

    rows = []

    unknown_epoch = predictions[
        predictions["epoch"].isna()
    ]

    if unknown_epoch.empty:
        return pd.DataFrame()

    for fold, group in unknown_epoch.groupby("fold"):

        metrics = analyze_prediction_group(group)

        rows.append({
            "fold": int(fold),
            "epoch": None,
            **metrics,
            "interpretation": (
                "Prediction file has no epoch field; "
                "checkpoint epoch cannot be established "
                "from this file alone."
            ),
        })

    return pd.DataFrame(rows)

# ============================================================
# 8. EPOCH-LEVEL VALIDATION METRIC TRAJECTORY
# ============================================================

def build_history_trajectory(histories):

    frames = []

    for fold, df in histories.items():

        columns = [
            "fold",
            "epoch",
            "validation_loss",
            "validation_sensitivity",
            "validation_specificity",
            "validation_accuracy",
            "validation_auc",
            "train_loss",
        ]

        available = [
            column
            for column in columns
            if column in df.columns
        ]

        frames.append(
            df[available].copy()
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )

# ============================================================
# 9. CLASSIFY WHAT CAN BE CONCLUDED
# ============================================================

def assess_data_availability(
    candidates,
    predictions,
    trajectory,
):

    per_epoch_files = [
        candidate
        for candidate in candidates
        if "epoch" in pd.read_csv(
            candidate["path"],
            nrows=2,
        ).columns
    ]

    # Check normalized prediction records instead of relying
    # only on source column naming.
    known_epoch_count = (
        int(predictions["epoch"].notna().sum())
        if not predictions.empty
        else 0
    )

    folds_with_epoch_predictions = (
        sorted(
            predictions.loc[
                predictions["epoch"].notna(),
                "fold",
            ].unique().astype(int).tolist()
        )
        if known_epoch_count
        else []
    )

    if (
        len(folds_with_epoch_predictions) == 5
        and not trajectory.empty
    ):

        status = "PER_EPOCH_VALIDATION_PROBABILITIES_AVAILABLE"

    elif not predictions.empty:

        status = "VALIDATION_PREDICTIONS_PARTIALLY_AVAILABLE"

    else:

        status = "PER_EPOCH_VALIDATION_PROBABILITIES_NOT_FOUND"

    return {

        "status": status,

        "candidate_validation_prediction_files": len(candidates),

        "normalized_prediction_records": len(predictions),

        "records_with_known_epoch": known_epoch_count,

        "folds_with_epoch_predictions": (
            folds_with_epoch_predictions
        ),

        "per_epoch_probability_trajectory_available": (
            status == "PER_EPOCH_VALIDATION_PROBABILITIES_AVAILABLE"
        ),

        "history_metric_trajectory_available": True,

        "important_limitation": (
            "Validation metrics such as AUC and sensitivity "
            "cannot reconstruct patient-level probability "
            "distributions. Missing epoch predictions must "
            "not be fabricated."
        ),
    }

# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20K-F — VALIDATION PROBABILITY TRAJECTORY AUDIT")
    print("=" * 88)

    print("Step20H:", STEP20H)
    print("Output:", OUTPUT)

    if not STEP20H.exists():
        raise FileNotFoundError(STEP20H)

    # --------------------------------------------------------
    # A. Load histories
    # --------------------------------------------------------

    histories = {}

    for fold in FOLDS:

        histories[fold] = load_history(fold)

        print(
            f"Fold {fold}: "
            f"{len(histories[fold])} history epochs"
        )

    history_trajectory = build_history_trajectory(
        histories
    )

    # --------------------------------------------------------
    # B. Discover validation prediction files
    # --------------------------------------------------------

    candidates = (
        discover_validation_prediction_files()
    )

    print("\nValidation prediction files discovered:")
    print(len(candidates))

    for candidate in candidates:
        print(
            f"Fold {candidate['fold']}: "
            f"{candidate['path']}"
        )

    # --------------------------------------------------------
    # C. Load prediction records
    # --------------------------------------------------------

    prediction_frames = []

    for candidate in candidates:

        try:

            frame = load_validation_prediction(
                candidate
            )

            prediction_frames.append(frame)

        except Exception as exc:

            print(
                "WARNING: Skipping prediction file:",
                candidate["path"],
                "|",
                str(exc),
            )

    if prediction_frames:

        predictions = pd.concat(
            prediction_frames,
            ignore_index=True,
        )

    else:

        predictions = pd.DataFrame(
            columns=[
                "fold",
                "patient_id",
                "label",
                "probability_positive",
                "epoch",
                "source_file",
            ]
        )

    # --------------------------------------------------------
    # D. Detect duplicate patient/epoch records
    # --------------------------------------------------------

    if not predictions.empty:

        known = predictions[
            predictions["epoch"].notna()
        ]

        duplicate_mask = known.duplicated(
            subset=[
                "fold",
                "epoch",
                "patient_id",
            ],
            keep=False,
        )

        if duplicate_mask.any():

            duplicates = known.loc[
                duplicate_mask,
                [
                    "fold",
                    "epoch",
                    "patient_id",
                    "source_file",
                ],
            ]

            raise RuntimeError(
                "Duplicate patient predictions within "
                "the same fold and epoch:\n"
                + duplicates.to_string(index=False)
            )

    # --------------------------------------------------------
    # E. Build trajectories
    # --------------------------------------------------------

    probability_trajectory = (
        build_probability_trajectory(
            predictions
        )
    )

    single_checkpoint_summary = (
        build_single_checkpoint_summary(
            predictions
        )
    )

    availability = assess_data_availability(
        candidates,
        predictions,
        probability_trajectory,
    )

    # --------------------------------------------------------
    # F. Save all outputs
    # --------------------------------------------------------

    history_trajectory.to_csv(
        OUTPUT / "step20k_f_validation_metric_trajectory.csv",
        index=False,
    )

    predictions.to_csv(
        OUTPUT / "step20k_f_validation_prediction_inventory.csv",
        index=False,
    )

    probability_trajectory.to_csv(
        OUTPUT / "step20k_f_probability_trajectory.csv",
        index=False,
    )

    single_checkpoint_summary.to_csv(
        OUTPUT / "step20k_f_single_checkpoint_probability_summary.csv",
        index=False,
    )

    write_json(
        OUTPUT / "step20k_f_data_availability.json",
        availability,
    )

    # --------------------------------------------------------
    # G. Fold-level history summary
    # --------------------------------------------------------

    history_summary = []

    for fold, group in history_trajectory.groupby("fold"):

        row = {
            "fold": int(fold),
            "epochs": len(group),
        }

        for field in [
            "validation_loss",
            "validation_sensitivity",
            "validation_specificity",
            "validation_accuracy",
            "validation_auc",
        ]:

            if field not in group.columns:
                continue

            values = numeric(
                group[field]
            ).dropna()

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

        history_summary.append(row)

    history_summary_df = pd.DataFrame(
        history_summary
    )

    history_summary_df.to_csv(
        OUTPUT / "step20k_f_fold_history_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # H. Final report
    # --------------------------------------------------------

    summary = {

        "step": "20K-F",

        "status": "COMPLETED",

        "read_only": True,

        "folds": FOLDS,

        "data_availability": availability,

        "history_epochs": int(
            len(history_trajectory)
        ),

        "probability_trajectory_rows": int(
            len(probability_trajectory)
        ),

        "single_checkpoint_prediction_folds": (
            sorted(
                single_checkpoint_summary["fold"]
                .astype(int)
                .unique()
                .tolist()
            )
            if not single_checkpoint_summary.empty
            else []
        ),

        "threshold_changed": False,

        "checkpoint_changed": False,

        "retraining_performed": False,

        "heldout_oof_used_for_selection": False,

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "outputs": [
            "step20k_f_validation_metric_trajectory.csv",
            "step20k_f_validation_prediction_inventory.csv",
            "step20k_f_probability_trajectory.csv",
            "step20k_f_single_checkpoint_probability_summary.csv",
            "step20k_f_fold_history_summary.csv",
            "step20k_f_data_availability.json",
        ],
    }

    write_json(
        OUTPUT / "step20k_f_summary.json",
        summary,
    )

    print("\n" + "=" * 88)
    print("DATA AVAILABILITY")
    print("=" * 88)

    print(
        json.dumps(
            availability,
            indent=4,
        )
    )

    print("\n" + "=" * 88)
    print("FOLD HISTORY SUMMARY")
    print("=" * 88)

    print(
        history_summary_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 88)
    print("PER-EPOCH PROBABILITY TRAJECTORY")
    print("=" * 88)

    if probability_trajectory.empty:

        print(
            "No per-epoch validation probability records "
            "were found."
        )

        print(
            "No patient-level probability distributions "
            "have been fabricated."
        )

    else:

        print(
            probability_trajectory.to_string(
                index=False
            )
        )

    print("\n" + "=" * 88)
    print("SINGLE-CHECKPOINT VALIDATION PREDICTIONS")
    print("=" * 88)

    if single_checkpoint_summary.empty:

        print("No single-checkpoint validation predictions found.")

    else:

        print(
            single_checkpoint_summary.to_string(
                index=False
            )
        )

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nSTATUS: STEP_20K_F_COMPLETED")

if __name__ == "__main__":
    main()