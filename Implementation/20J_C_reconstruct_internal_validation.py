
from pathlib import Path
import json
import gc
import hashlib
import importlib.util

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)

# ============================================================
# STEP 20J-C
# RECONSTRUCT INTERNAL VALIDATION PREDICTIONS
#
# Read-only:
# - Original Step20H checkpoints
# - Original fold assignments
# - Original patient bags
#
# Reconstructs the internal validation split.
# Verifies against stored validation losses and held-out OOF.
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP20H = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
)

MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"

BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

FOLD_FILE = (
    STEP20H / "input_fold_assignments_audit_copy.csv"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20j_c_validation_reconstruction"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]
SEED = 42
VALIDATION_FRACTION = 0.15
AMP_ENABLED = True
ENCODER_CHUNK_SIZE = 1

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ------------------------------------------------------------
# UTILITIES
# ------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_architecture():
    if not MODEL_SCRIPT.exists():
        raise FileNotFoundError(MODEL_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "ecd_mil_step20j",
        MODEL_SCRIPT
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_patient_index():
    if not BAG_DIR.exists():
        raise FileNotFoundError(BAG_DIR)

    index = {}

    for path in sorted(BAG_DIR.glob("*_bag.npz")):
        with np.load(path, allow_pickle=False) as data:
            required = {
                "images", "label", "patient_id", "cohort"
            }

            if not required.issubset(data.files):
                continue

            patient_id = str(np.asarray(data["patient_id"]).item())
            label = int(np.asarray(data["label"]).item())
            cohort = str(np.asarray(data["cohort"]).item())

            if patient_id in index:
                raise RuntimeError(
                    f"Duplicate patient bag: {patient_id}"
                )

            index[patient_id] = {
                "patient_id": patient_id,
                "label": label,
                "cohort": cohort,
                "path": path,
            }

    return index


def load_bag(patient):
    with np.load(patient["path"], allow_pickle=False) as data:
        images = np.asarray(data["images"], dtype=np.float32)

    if images.ndim != 4 or images.shape[1:] != (1, 224, 224):
        raise ValueError(
            f"Invalid bag shape for {patient['patient_id']}: "
            f"{images.shape}"
        )

    if not np.isfinite(images).all():
        raise ValueError(
            f"Non-finite image values: {patient['patient_id']}"
        )

    return torch.from_numpy(
        np.ascontiguousarray(images)
    )


def predict_one(model, patient):
    x = load_bag(patient).to(DEVICE)

    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=AMP_ENABLED and DEVICE.type == "cuda",
        ):
            output = model(x)

    probability = output["probability"].detach().float().cpu()
    alpha = output["alpha"].detach().float().cpu()

    if probability.shape != (2,) or alpha.shape != (2,):
        raise ValueError(
            f"Invalid model output for {patient['patient_id']}"
        )

    if not torch.isfinite(probability).all():
        raise FloatingPointError(
            f"Non-finite probability: {patient['patient_id']}"
        )

    if abs(float(probability.sum()) - 1.0) > 1e-4:
        raise ValueError(
            f"Probability sum mismatch: {patient['patient_id']}"
        )

    result = {
        "patient_id": patient["patient_id"],
        "cohort": patient["cohort"],
        "label": int(patient["label"]),
        "probability_negative": float(probability[0]),
        "probability_positive": float(probability[1]),
        "alpha_negative": float(alpha[0]),
        "alpha_positive": float(alpha[1]),
        "negative_class_evidence": float(alpha[0] - 1.0),
        "positive_class_evidence": float(alpha[1] - 1.0),
        "total_evidence": float(alpha.sum() - 2.0),
        "insufficiency": float(
            output["insufficiency"].detach().float().cpu().item()
        ),
        "conflict": float(
            output["conflict"].detach().float().cpu().item()
        ),
        "raw_jsd": float(
            output["raw_jsd"].detach().float().cpu().item()
        ),
        "slice_count": int(len(x)),
    }

    del x, output
    return result


def calculate_metrics(df):
    y = df["label"].to_numpy(dtype=int)
    p = df["probability_positive"].to_numpy(dtype=float)
    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "patients": len(df),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(
            log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))
        ),
    }


# ------------------------------------------------------------
# 1. INPUT VALIDATION
# ------------------------------------------------------------

print("=" * 88)
print("STEP 20J-C — INTERNAL VALIDATION RECONSTRUCTION")
print("=" * 88)

for path in [STEP20H, MODEL_SCRIPT, BAG_DIR, FOLD_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)

print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Step20H:", STEP20H)
print("Fold assignments:", FOLD_FILE)
print("Patient bags:", BAG_DIR)

# ------------------------------------------------------------
# 2. LOAD ARCHITECTURE AND DATA
# ------------------------------------------------------------

architecture = load_architecture()
patient_index = load_patient_index()

folds_df = pd.read_csv(FOLD_FILE)

required_columns = {
    "patient_id", "cohort", "label", "fold", "role"
}

missing = required_columns - set(folds_df.columns)
if missing:
    raise ValueError(f"Missing fold columns: {sorted(missing)}")

folds_df["patient_id"] = folds_df["patient_id"].astype(str)
folds_df["cohort"] = folds_df["cohort"].astype(str)
folds_df["label"] = pd.to_numeric(
    folds_df["label"], errors="raise"
).astype(int)
folds_df["fold"] = pd.to_numeric(
    folds_df["fold"], errors="raise"
).astype(int)
folds_df["role"] = (
    folds_df["role"].astype(str).str.strip().str.lower()
)

folds_df = folds_df[
    folds_df["cohort"].isin({
        "CPTAC-PDA", "TCIA-Pancreas-CT"
    })
].copy()

if len(patient_index) != 122:
    raise RuntimeError(
        f"Expected 122 bags, found {len(patient_index)}"
    )

if folds_df["patient_id"].nunique() != 122:
    raise RuntimeError("Fold file does not contain 122 unique patients.")

if len(folds_df) != 610:
    raise RuntimeError(
        f"Expected 610 fold rows, found {len(folds_df)}"
    )

for row in folds_df.itertuples():
    patient = patient_index.get(row.patient_id)

    if patient is None:
        raise RuntimeError(f"Missing bag: {row.patient_id}")

    if patient["label"] != int(row.label):
        raise RuntimeError(f"Label mismatch: {row.patient_id}")

    if patient["cohort"] != row.cohort:
        raise RuntimeError(f"Cohort mismatch: {row.patient_id}")

print("Patient bags:", len(patient_index))
print("Fold assignment rows:", len(folds_df))

# ------------------------------------------------------------
# 3. LOAD STORED STEP20H OOF
# ------------------------------------------------------------

oof_path = STEP20H / "ecd_mil_v2_oof_predictions.csv"

if not oof_path.exists():
    raise FileNotFoundError(oof_path)

stored_oof = pd.read_csv(oof_path)

if len(stored_oof) != 122:
    raise RuntimeError("Unexpected Step20H OOF row count.")

# ------------------------------------------------------------
# 4. RECONSTRUCT VALIDATION SPLITS AND INFERENCE
# ------------------------------------------------------------

all_validation = []
all_test_rechecks = []
fold_reports = []

for fold in FOLDS:
    print("\n" + "=" * 88)
    print(f"FOLD {fold}")
    print("=" * 88)

    fold_df = folds_df[
        folds_df["fold"] == fold
    ].copy()

    train_ids = fold_df.loc[
        fold_df["role"] == "train",
        "patient_id"
    ].tolist()

    test_ids = fold_df.loc[
        fold_df["role"] == "test",
        "patient_id"
    ].tolist()

    if set(train_ids) & set(test_ids):
        raise RuntimeError(f"Fold {fold}: train/test overlap.")

    train_patients = [
        patient_index[pid] for pid in train_ids
    ]

    test_patients = [
        patient_index[pid] for pid in test_ids
    ]

    train_labels = [
        patient["label"] for patient in train_patients
    ]

    training_seed = SEED + fold

    inner_train, validation = train_test_split(
        train_patients,
        test_size=VALIDATION_FRACTION,
        random_state=training_seed,
        stratify=train_labels,
    )

    validation_ids = {
        p["patient_id"] for p in validation
    }

    test_id_set = set(test_ids)

    if validation_ids & test_id_set:
        raise RuntimeError(
            f"Fold {fold}: validation/test overlap."
        )

    if len(validation) != 15:
        raise RuntimeError(
            f"Fold {fold}: expected 15 validation patients, "
            f"found {len(validation)}"
        )

    print(
        f"Inner train={len(inner_train)} | "
        f"Validation={len(validation)} | "
        f"Held-out={len(test_patients)}"
    )

    print(
        "Validation class counts:",
        {
            0: sum(p["label"] == 0 for p in validation),
            1: sum(p["label"] == 1 for p in validation),
        }
    )

    checkpoint_path = (
        STEP20H / f"fold_{fold}" / "best_model.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model = architecture.ECDMILResNet18(
        encoder_chunk_size=ENCODER_CHUNK_SIZE
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    # --------------------------------------------------------
    # INTERNAL VALIDATION INFERENCE
    # --------------------------------------------------------

    validation_rows = []

    for index, patient in enumerate(validation, start=1):
        result = predict_one(model, patient)
        result["fold"] = fold
        result["split"] = "internal_validation"
        validation_rows.append(result)

        if index % 5 == 0 or index == len(validation):
            print(
                f"Validation inference: "
                f"{index}/{len(validation)}"
            )

    validation_df = pd.DataFrame(validation_rows)

    # BCE validation loss used for checkpoint selection.
    val_labels = validation_df["label"].to_numpy(dtype=float)
    val_probs = validation_df["probability_positive"].to_numpy(dtype=float)

    reconstructed_val_loss = float(
        log_loss(
            val_labels,
            np.clip(val_probs, 1e-7, 1 - 1e-7),
            labels=[0, 1],
        )
    )

    history_path = (
        STEP20H / f"fold_{fold}" / "training_history.csv"
    )

    history = pd.read_csv(history_path)

    best_epoch = int(checkpoint.get(
        "best_epoch",
        history.loc[history["validation_loss"].idxmin(), "epoch"]
    ))

    best_history_rows = history[
        history["epoch"] == best_epoch
    ]

    if best_history_rows.empty:
        raise RuntimeError(
            f"Fold {fold}: best epoch missing from history."
        )

    recorded_val_loss = float(
        best_history_rows.iloc[0]["validation_loss"]
    )

    val_loss_difference = abs(
        reconstructed_val_loss - recorded_val_loss
    )

    val_metrics = calculate_metrics(validation_df)

    # --------------------------------------------------------
    # HELD-OUT RE-INFERENCE CHECK
    # --------------------------------------------------------

    test_rows = []

    for index, patient in enumerate(test_patients, start=1):
        result = predict_one(model, patient)
        result["fold"] = fold
        test_rows.append(result)

        if index % 10 == 0 or index == len(test_patients):
            print(
                f"Held-out recheck: "
                f"{index}/{len(test_patients)}"
            )

    test_df = pd.DataFrame(test_rows)

    saved_fold_path = (
        STEP20H / f"fold_{fold}" / "heldout_test_predictions.csv"
    )

    saved_fold = pd.read_csv(saved_fold_path)

    merged = test_df.merge(
        saved_fold,
        on=["fold", "patient_id"],
        suffixes=("_new", "_saved"),
        validate="one_to_one",
    )

    probability_difference = np.abs(
        merged["probability_positive_new"].to_numpy()
        - merged["probability_positive_saved"].to_numpy()
    )

    max_test_probability_difference = float(
        probability_difference.max()
    )

    fold_report = {
        "fold": fold,
        "training_seed": training_seed,
        "inner_training_patients": len(inner_train),
        "validation_patients": len(validation),
        "heldout_patients": len(test_patients),
        "best_epoch": best_epoch,
        "reconstructed_validation_loss": reconstructed_val_loss,
        "recorded_validation_loss": recorded_val_loss,
        "validation_loss_absolute_difference": val_loss_difference,
        "validation_metrics": val_metrics,
        "max_heldout_probability_difference": (
            max_test_probability_difference
        ),
        "validation_split_patient_ids": sorted(validation_ids),
        "validation_loss_match": val_loss_difference < 0.01,
        "heldout_prediction_match": (
            max_test_probability_difference < 1e-4
        ),
    }

    fold_reports.append(fold_report)
    all_validation.extend(validation_rows)
    all_test_rechecks.extend(test_rows)

    print("\nValidation loss comparison:")
    print("Recorded:", recorded_val_loss)
    print("Reconstructed:", reconstructed_val_loss)
    print("Absolute difference:", val_loss_difference)

    print("\nReconstructed validation metrics:")
    print(json.dumps(val_metrics, indent=4))

    print(
        "\nMaximum held-out probability difference:",
        max_test_probability_difference
    )

    print(
        "Validation loss match:",
        fold_report["validation_loss_match"]
    )

    print(
        "Held-out prediction match:",
        fold_report["heldout_prediction_match"]
    )

    del model, checkpoint
    clear_memory()

# ------------------------------------------------------------
# 5. SAVE RECONSTRUCTED RESULTS
# ------------------------------------------------------------

validation_df = pd.DataFrame(all_validation)
test_recheck_df = pd.DataFrame(all_test_rechecks)

validation_df.to_csv(
    OUTPUT / "step20j_reconstructed_internal_validation_predictions.csv",
    index=False,
)

test_recheck_df.to_csv(
    OUTPUT / "step20j_reconstructed_heldout_predictions.csv",
    index=False,
)

pd.DataFrame(fold_reports).to_csv(
    OUTPUT / "step20j_fold_reconstruction_checks.csv",
    index=False,
)

# ------------------------------------------------------------
# 6. GLOBAL VALIDATION SUMMARY
# ------------------------------------------------------------

global_validation_metrics = calculate_metrics(validation_df)

global_summary = {
    "validation_patients": len(validation_df),
    "validation_positive_patients": int(
        (validation_df["label"] == 1).sum()
    ),
    "validation_negative_patients": int(
        (validation_df["label"] == 0).sum()
    ),
    "metrics_at_0_5": global_validation_metrics,
    "fold_checks": fold_reports,
    "all_validation_losses_match": all(
        r["validation_loss_match"] for r in fold_reports
    ),
    "all_heldout_predictions_match": all(
        r["heldout_prediction_match"] for r in fold_reports
    ),
    "threshold_policy": (
        "Existing threshold 0.5 only. No threshold tuning performed."
    ),
    "data_integrity": (
        "Original checkpoints, OOF predictions, folds, and bags "
        "were read-only."
    ),
}

with open(
    OUTPUT / "step20j_c_reconstruction_summary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(global_summary, f, indent=4, default=str)

print("\n" + "=" * 88)
print("STEP 20J-C FINAL STATUS")
print("=" * 88)

print("Reconstructed validation patients:", len(validation_df))
print(
    "Validation loss checks:",
    sum(r["validation_loss_match"] for r in fold_reports),
    "/ 5"
)
print(
    "Held-out prediction checks:",
    sum(r["heldout_prediction_match"] for r in fold_reports),
    "/ 5"
)

print("\nGlobal internal validation metrics:")
print(json.dumps(global_validation_metrics, indent=4))

print("\nOutput directory:", OUTPUT)

if (
    global_summary["all_validation_losses_match"]
    and global_summary["all_heldout_predictions_match"]
):
    print("STATUS: RECONSTRUCTION_VERIFIED")
else:
    print("STATUS: RECONSTRUCTION_REQUIRES_REVIEW")

print("Original Step20H files remain unchanged.")
