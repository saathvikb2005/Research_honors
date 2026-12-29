
from pathlib import Path
import importlib.util
import json
import warnings

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# STEP 20G-C
# BEST VS LAST CHECKPOINT INFERENCE COMPARISON
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MODEL_FILE = ROOT / "20A_ecd_mil_resnet18.py"

BAG_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step06_primary_cohort_v2"
    / "patient_bags"
)

FOLD_FILE = (
    ROOT
    / "results"
    / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

TRAIN_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20d_ecd_mil_training"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20g_c_checkpoint_inference_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

AMP_ENABLED = DEVICE.type == "cuda"
ENCODER_CHUNK_SIZE = 1
CLASSIFICATION_THRESHOLD = 0.5


# ============================================================
# 1. ENVIRONMENT
# ============================================================

print("\n" + "=" * 75)
print("STEP 20G-C | ENVIRONMENT")
print("=" * 75)

print("Device:", DEVICE)
print("AMP enabled:", AMP_ENABLED)
print("Model file:", MODEL_FILE)
print("Bag directory:", BAG_DIR)
print("Fold file:", FOLD_FILE)
print("Training directory:", TRAIN_DIR)
print("Output directory:", OUTPUT_DIR)

if not MODEL_FILE.exists():
    raise FileNotFoundError(MODEL_FILE)

if not BAG_DIR.exists():
    raise FileNotFoundError(BAG_DIR)

if not FOLD_FILE.exists():
    raise FileNotFoundError(FOLD_FILE)


# ============================================================
# 2. LOAD ORIGINAL MODEL ARCHITECTURE
# ============================================================

print("\n" + "=" * 75)
print("LOADING ECD-MIL ARCHITECTURE")
print("=" * 75)

spec = importlib.util.spec_from_file_location(
    "ecd_mil_model",
    MODEL_FILE
)

if spec is None or spec.loader is None:
    raise RuntimeError("Could not load model module.")

model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_module)

if not hasattr(model_module, "ECDMILResNet18"):
    raise AttributeError(
        "ECDMILResNet18 was not found in the model module."
    )

print("ECDMILResNet18 imported successfully.")


# ============================================================
# 3. LOAD PRESERVED FOLD ASSIGNMENTS
# ============================================================

print("\n" + "=" * 75)
print("LOADING PRESERVED FOLD ASSIGNMENTS")
print("=" * 75)

fold_df = pd.read_csv(FOLD_FILE)

required_fold_columns = [
    "patient_id",
    "cohort",
    "label",
    "fold",
    "role",
]

missing = [
    c for c in required_fold_columns
    if c not in fold_df.columns
]

if missing:
    raise ValueError(
        f"Missing fold columns: {missing}"
    )

if fold_df["patient_id"].isna().any():
    raise ValueError("Missing patient IDs in fold assignments.")

if set(fold_df["fold"].unique()) != {1, 2, 3, 4, 5}:
    raise ValueError("Unexpected fold identifiers.")

print("Fold assignment rows:", len(fold_df))
print("Unique patients:", fold_df["patient_id"].nunique())

for fold in range(1, 6):

    test_rows = fold_df[
        (fold_df["fold"] == fold)
        & (fold_df["role"].astype(str).str.lower() == "test")
    ]

    print(
        f"Fold {fold}: "
        f"{len(test_rows)} held-out patients"
    )


# ============================================================
# 4. BAG LOADER
# ============================================================

def load_patient_bag(patient_id):

    bag_path = BAG_DIR / f"{patient_id}_bag.npz"

    if not bag_path.exists():
        raise FileNotFoundError(
            f"Patient bag missing: {bag_path}"
        )

    with np.load(
        bag_path,
        allow_pickle=False
    ) as data:

        if "images" not in data:
            raise KeyError(
                f"'images' field missing in {bag_path}"
            )

        images = np.asarray(
            data["images"],
            dtype=np.float32
        )

    if images.ndim != 4:
        raise ValueError(
            f"{patient_id}: expected 4D images, got {images.shape}"
        )

    if images.shape[1:] != (1, 224, 224):
        raise ValueError(
            f"{patient_id}: unexpected bag shape {images.shape}"
        )

    if images.shape[0] == 0:
        raise ValueError(
            f"{patient_id}: empty patient bag"
        )

    if not np.isfinite(images).all():
        raise ValueError(
            f"{patient_id}: non-finite image values"
        )

    return torch.from_numpy(images).to(DEVICE)


# ============================================================
# 5. LOAD CHECKPOINT
# ============================================================

def load_checkpoint_model(fold, checkpoint_type):

    fold_dir = TRAIN_DIR / f"fold_{fold}"

    if checkpoint_type == "best":
        checkpoint_path = fold_dir / "best_model.pt"

    elif checkpoint_type == "last":
        checkpoint_path = fold_dir / "last_training_state.pt"

    else:
        raise ValueError(checkpoint_type)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict missing in {checkpoint_path}"
        )

    model = model_module.ECDMILResNet18(
        encoder_chunk_size=ENCODER_CHUNK_SIZE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    metadata = {
        "fold": int(fold),
        "checkpoint_type": checkpoint_type,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_epoch": checkpoint.get("best_epoch"),
        "validation_loss": checkpoint.get("validation_loss"),
        "best_validation_loss": checkpoint.get(
            "best_validation_loss"
        ),
    }

    return model, metadata


# ============================================================
# 6. INFERENCE FOR ONE PATIENT
# ============================================================

def infer_patient(model, patient_id):

    ct_bag = load_patient_bag(patient_id)

    with torch.inference_mode():

        if AMP_ENABLED:

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True
            ):
                output = model(ct_bag)

        else:
            output = model(ct_bag)

    probability = (
        output["probability"]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    alpha = (
        output["alpha"]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    attention = (
        output["attention"]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    if len(probability) != 2 or len(alpha) != 2:
        raise ValueError(
            f"Unexpected probability/alpha shape for {patient_id}"
        )

    if len(attention) != ct_bag.shape[0]:
        raise ValueError(
            f"Attention length mismatch for {patient_id}"
        )

    if not np.isfinite(probability).all():
        raise ValueError(
            f"Non-finite probability for {patient_id}"
        )

    if not np.isfinite(alpha).all():
        raise ValueError(
            f"Non-finite alpha for {patient_id}"
        )

    attention = np.clip(attention, 0.0, None)

    attention_sum = attention.sum()

    if attention_sum > 0:
        attention = attention / attention_sum

    attention_entropy = -np.sum(
        attention * np.log(attention + 1e-12)
    )

    result = {
        "probability_negative": float(probability[0]),
        "probability_positive": float(probability[1]),
        "alpha_negative": float(alpha[0]),
        "alpha_positive": float(alpha[1]),
        "total_evidence": float(
            output["total_evidence"].detach().float().cpu().item()
        ),
        "insufficiency": float(
            output["insufficiency"].detach().float().cpu().item()
        ),
        "conflict": float(
            output["conflict"].detach().float().cpu().item()
        ),
        "raw_jsd": float(
            output["raw_jsd"].detach().float().cpu().item()
        ),
        "attention_entropy": float(attention_entropy),
        "slice_count": int(ct_bag.shape[0]),
    }

    return result


# ============================================================
# 7. METRICS
# ============================================================

def calculate_metrics(data, checkpoint_type, fold_label):

    y_true = data["label"].astype(int).to_numpy()

    y_prob = data[
        "probability_positive"
    ].astype(float).to_numpy()

    y_pred = (
        y_prob >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    auc = (
        roc_auc_score(y_true, y_prob)
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    return {
        "checkpoint_type": checkpoint_type,
        "fold": fold_label,
        "patients": int(len(data)),
        "positive_patients": int((y_true == 1).sum()),
        "negative_patients": int((y_true == 0).sum()),
        "threshold": CLASSIFICATION_THRESHOLD,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "specificity": float(
            tn / (tn + fp) if (tn + fp) else np.nan
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "roc_auc": float(auc),
        "brier_score": float(
            brier_score_loss(y_true, y_prob)
        ),
        "log_loss": float(
            log_loss(
                y_true,
                np.column_stack([
                    1.0 - y_prob,
                    y_prob
                ]),
                labels=[0, 1]
            )
        ),
        "mean_probability_positive": float(y_prob.mean()),
        "mean_total_evidence": float(
            data["total_evidence"].mean()
        ),
        "mean_insufficiency": float(
            data["insufficiency"].mean()
        ),
        "mean_conflict": float(
            data["conflict"].mean()
        ),
    }


# ============================================================
# 8. EVALUATE BEST AND LAST CHECKPOINTS
# ============================================================

print("\n" + "=" * 75)
print("RUNNING BEST VS LAST CHECKPOINT INFERENCE")
print("=" * 75)

all_predictions = []
all_metrics = []
checkpoint_metadata = []

for fold in range(1, 6):

    test_rows = fold_df[
        (fold_df["fold"] == fold)
        & (fold_df["role"].astype(str).str.lower() == "test")
    ].copy()

    test_rows = test_rows.sort_values(
        "patient_id"
    ).reset_index(drop=True)

    if len(test_rows) == 0:
        raise ValueError(
            f"No held-out patients found for Fold {fold}"
        )

    expected_ids = set(
        test_rows["patient_id"].astype(str)
    )

    print(f"\nFOLD {fold}: {len(test_rows)} held-out patients")

    for checkpoint_type in ["best", "last"]:

        print(f"\nEvaluating {checkpoint_type.upper()} checkpoint...")

        model, metadata = load_checkpoint_model(
            fold,
            checkpoint_type
        )

        checkpoint_metadata.append(metadata)

        fold_predictions = []

        for index, row in test_rows.iterrows():

            patient_id = str(row["patient_id"])

            prediction = infer_patient(
                model,
                patient_id
            )

            result = {
                "fold": int(fold),
                "patient_id": patient_id,
                "cohort": row["cohort"],
                "label": int(row["label"]),
                "checkpoint_type": checkpoint_type,
                **prediction,
            }

            result["predicted_label"] = int(
                result["probability_positive"]
                >= CLASSIFICATION_THRESHOLD
            )

            fold_predictions.append(result)

            if (index + 1) % 5 == 0 or index + 1 == len(test_rows):

                print(
                    f"  {index + 1}/{len(test_rows)} patients completed"
                )

        prediction_df = pd.DataFrame(fold_predictions)

        actual_ids = set(
            prediction_df["patient_id"].astype(str)
        )

        if actual_ids != expected_ids:
            raise RuntimeError(
                f"Patient mismatch in Fold {fold}, {checkpoint_type}"
            )

        if prediction_df["patient_id"].nunique() != len(test_rows):
            raise RuntimeError(
                f"Duplicate patient predictions in Fold {fold}"
            )

        metrics = calculate_metrics(
            prediction_df,
            checkpoint_type,
            fold
        )

        all_predictions.extend(fold_predictions)
        all_metrics.append(metrics)

        print(
            f"  AUC={metrics['roc_auc']:.4f}, "
            f"Sensitivity={metrics['sensitivity']:.4f}, "
            f"Specificity={metrics['specificity']:.4f}, "
            f"Brier={metrics['brier_score']:.4f}"
        )

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


# ============================================================
# 9. SAVE PREDICTIONS
# ============================================================

print("\n" + "=" * 75)
print("SAVING PREDICTIONS")
print("=" * 75)

predictions_df = pd.DataFrame(all_predictions)

best_predictions = predictions_df[
    predictions_df["checkpoint_type"] == "best"
].copy()

last_predictions = predictions_df[
    predictions_df["checkpoint_type"] == "last"
].copy()

best_predictions.to_csv(
    OUTPUT_DIR / "best_checkpoint_predictions.csv",
    index=False
)

last_predictions.to_csv(
    OUTPUT_DIR / "last_checkpoint_predictions.csv",
    index=False
)

# Ensure exact paired patient alignment.
pair_keys = ["fold", "patient_id"]

best_keys = set(
    map(tuple, best_predictions[pair_keys].to_numpy())
)

last_keys = set(
    map(tuple, last_predictions[pair_keys].to_numpy())
)

if best_keys != last_keys:
    raise RuntimeError(
        "Best and last checkpoint patient sets do not match."
    )

if len(best_predictions) != 122 or len(last_predictions) != 122:
    raise RuntimeError(
        "Expected 122 predictions for each checkpoint type."
    )


# ============================================================
# 10. FOLD-WISE AND POOLED METRICS
# ============================================================

print("\n" + "=" * 75)
print("FOLD-WISE AND POOLED METRICS")
print("=" * 75)

metrics_df = pd.DataFrame(all_metrics)

pooled_rows = []

for checkpoint_type in ["best", "last"]:

    subset = predictions_df[
        predictions_df["checkpoint_type"] == checkpoint_type
    ].copy()

    pooled_rows.append(
        calculate_metrics(
            subset,
            checkpoint_type,
            "POOLED_OOF"
        )
    )

pooled_df = pd.DataFrame(pooled_rows)

metrics_df = pd.concat(
    [metrics_df, pooled_df],
    ignore_index=True
)

metrics_df.to_csv(
    OUTPUT_DIR / "checkpoint_metrics.csv",
    index=False
)

print(metrics_df.to_string(index=False))


# ============================================================
# 11. PAIRED PATIENT-LEVEL COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("PAIRED PATIENT-LEVEL COMPARISON")
print("=" * 75)

paired = best_predictions.merge(
    last_predictions,
    on=pair_keys,
    suffixes=("_best", "_last"),
    validate="one_to_one"
)

if not (
    paired["label_best"] == paired["label_last"]
).all():
    raise RuntimeError(
        "Labels differ between paired checkpoint predictions."
    )

paired["probability_change_last_minus_best"] = (
    paired["probability_positive_last"]
    - paired["probability_positive_best"]
)

paired["best_correct"] = (
    paired["predicted_label_best"]
    == paired["label_best"]
)

paired["last_correct"] = (
    paired["predicted_label_last"]
    == paired["label_last"]
)

paired["correctness_transition"] = np.select(
    [
        paired["best_correct"] & paired["last_correct"],
        paired["best_correct"] & ~paired["last_correct"],
        ~paired["best_correct"] & paired["last_correct"],
    ],
    [
        "Both correct",
        "Best correct, last wrong",
        "Best wrong, last correct",
    ],
    default="Both wrong"
)

paired.to_csv(
    OUTPUT_DIR / "paired_patient_checkpoint_comparison.csv",
    index=False
)

transition_counts = (
    paired["correctness_transition"]
    .value_counts()
    .to_dict()
)

print("Correctness transitions:")
print(json.dumps(transition_counts, indent=4))

print("\nMean probability shift by fold:")

shift_summary = (
    paired.groupby("fold")[
        "probability_change_last_minus_best"
    ]
    .agg(["mean", "std", "min", "max"])
    .reset_index()
)

print(shift_summary.to_string(index=False))

shift_summary.to_csv(
    OUTPUT_DIR / "fold_probability_shift_summary.csv",
    index=False
)


# ============================================================
# 12. FOLD 4 AND 5 DIAGNOSTICS
# ============================================================

print("\n" + "=" * 75)
print("FOLD 4 AND FOLD 5 CHECKPOINT DIAGNOSTICS")
print("=" * 75)

focus = paired[
    paired["fold"].isin([4, 5])
].copy()

focus_columns = [
    "fold",
    "patient_id",
    "cohort_best",
    "label_best",
    "probability_positive_best",
    "probability_positive_last",
    "probability_change_last_minus_best",
    "total_evidence_best",
    "total_evidence_last",
    "insufficiency_best",
    "insufficiency_last",
    "best_correct",
    "last_correct",
    "correctness_transition",
]

print(
    focus[focus_columns].to_string(index=False)
)

focus[focus_columns].to_csv(
    OUTPUT_DIR / "fold4_fold5_checkpoint_comparison.csv",
    index=False
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

summary = {
    "step": "20G-C",
    "description": (
        "Paired inference comparison of best and last ECD-MIL checkpoints"
    ),
    "device": str(DEVICE),
    "amp_enabled": bool(AMP_ENABLED),
    "threshold": CLASSIFICATION_THRESHOLD,
    "patients_per_checkpoint": int(len(best_predictions)),
    "best_checkpoint_metrics": (
        pooled_df[
            pooled_df["checkpoint_type"] == "best"
        ].iloc[0].to_dict()
    ),
    "last_checkpoint_metrics": (
        pooled_df[
            pooled_df["checkpoint_type"] == "last"
        ].iloc[0].to_dict()
    ),
    "correctness_transitions": transition_counts,
    "mean_probability_shift_by_fold": (
        shift_summary.to_dict(orient="records")
    ),
    "checkpoint_metadata": checkpoint_metadata,
    "note": (
        "This is an evaluation-only comparison. No threshold was tuned, "
        "no checkpoint was overwritten, and no model was retrained."
    ),
}

with open(
    OUTPUT_DIR / "step20gc_final_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, default=str)


# ============================================================
# 14. COMPLETION
# ============================================================

print("\n" + "=" * 75)
print("STEP 20G-C COMPLETED")
print("=" * 75)

print("Output directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    if path.is_file():
        print(" -", path.name)

print("\nBest and last checkpoint inference completed.")
print("All predictions use the same preserved held-out patients.")
print("No original checkpoints, folds, or predictions were modified.")
