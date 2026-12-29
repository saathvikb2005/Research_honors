
from pathlib import Path
import copy
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import resnet18
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# STEP 09: TRAIN MODEL 1 — RESNET18 + ATTENTION MIL
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INDEX_DIR = ROOT / "results" / "model_development" / "step07_dataset_index"
MODEL_DIR = ROOT / "results" / "model_development" / "step08_model1_attention_mil"

INDEX_PATH = INDEX_DIR / "patient_dataset_index.csv"
FOLD_PATH = INDEX_DIR / "five_fold_dataset_index.csv"

OUTPUT_DIR = ROOT / "results" / "model_development" / "step09_model1_training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 20
PATIENCE = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

MAX_TRAIN_SLICES = 8
TRAIN_CHUNK_SIZE = 2
INFERENCE_CHUNK_SIZE = 2
VALIDATION_FRACTION = 0.15

FEATURE_DIM = 512
ATTENTION_DIM = 128
DROPOUT = 0.25

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# MODEL
# ============================================================

class ResNet18SliceEncoder(nn.Module):

    def __init__(self, dropout=0.25):
        super().__init__()

        backbone = resnet18(weights=None)

        backbone.conv1 = nn.Conv2d(
            1, 64, kernel_size=7,
            stride=2, padding=3, bias=False
        )

        self.encoder = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.encoder(x)
        x = torch.flatten(x, 1)
        return self.dropout(x)


class GatedAttentionMIL(nn.Module):

    def __init__(self, feature_dim=512, attention_dim=128):
        super().__init__()

        self.tanh_layer = nn.Linear(feature_dim, attention_dim)
        self.sigmoid_layer = nn.Linear(feature_dim, attention_dim)
        self.score_layer = nn.Linear(attention_dim, 1)

    def forward(self, features):

        a = torch.tanh(self.tanh_layer(features))
        b = torch.sigmoid(self.sigmoid_layer(features))

        scores = self.score_layer(a * b).squeeze(-1)

        weights = torch.softmax(scores, dim=0)

        patient_features = torch.sum(
            weights.unsqueeze(-1) * features,
            dim=0
        )

        return patient_features, weights


class ResNet18AttentionMIL(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = ResNet18SliceEncoder(DROPOUT)

        self.attention = GatedAttentionMIL(
            FEATURE_DIM,
            ATTENTION_DIM
        )

        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(FEATURE_DIM, 1)
        )

    def encode_bag(self, bag, chunk_size):

        chunks = []

        for start in range(0, bag.shape[0], chunk_size):
            end = min(start + chunk_size, bag.shape[0])

            features = self.encoder(bag[start:end])
            chunks.append(features)

        return torch.cat(chunks, dim=0)

    def forward(self, bag, chunk_size):

        features = self.encode_bag(bag, chunk_size)

        patient_features, attention_weights = self.attention(
            features
        )

        logit = self.classifier(
            patient_features.unsqueeze(0)
        ).squeeze()

        return logit, attention_weights


# ============================================================
# DATA LOADING
# ============================================================

def load_bag(row):

    path = Path(row["bag_path"])

    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        array = data[str(row["bag_key"])].astype(np.float32)

    if array.ndim != 4 or array.shape[1:] != (1, 224, 224):
        raise ValueError(
            f"Invalid bag shape for {row['patient_id']}: {array.shape}"
        )

    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite data: {row['patient_id']}")

    return torch.from_numpy(array)


def sample_training_slices(bag, maximum, rng):

    count = bag.shape[0]

    if count <= maximum:
        return bag

    # Randomly select slices without replacement.
    indices = np.sort(
        rng.choice(count, size=maximum, replace=False)
    )

    return bag[indices]


def predict_patient(model, bag):

    model.eval()

    bag = bag.to(DEVICE)

    with torch.inference_mode():

        logit, attention = model(
            bag,
            INFERENCE_CHUNK_SIZE
        )

        probability = torch.sigmoid(logit).item()

    return float(probability)


# ============================================================
# VALIDATION METRICS
# ============================================================

def calculate_metrics(labels, probabilities):

    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    sensitivity = (
        tp / (tp + fn) if (tp + fn) else 0.0
    )

    specificity = (
        tn / (tn + fp) if (tn + fp) else 0.0
    )

    auc = None

    if len(np.unique(labels)) == 2:
        auc = float(roc_auc_score(labels, probabilities))

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# VALIDATE INPUT FILES
# ============================================================

print("=" * 72)
print("STEP 09: MODEL 1 TRAINING")
print("=" * 72)

if not INDEX_PATH.exists():
    raise FileNotFoundError(INDEX_PATH)

if not FOLD_PATH.exists():
    raise FileNotFoundError(FOLD_PATH)

patient_index = pd.read_csv(INDEX_PATH)
fold_index = pd.read_csv(FOLD_PATH)

# Step 07 merged index uses label_fold and cohort_fold.
if "label" not in fold_index.columns and "label_fold" in fold_index.columns:
    fold_index = fold_index.rename(
        columns={"label_fold": "label"}
    )

if "cohort" not in fold_index.columns and "cohort_fold" in fold_index.columns:
    fold_index = fold_index.rename(
        columns={"cohort_fold": "cohort"}
    )

print("\nFold index columns:")
print(fold_index.columns.tolist())

if len(patient_index) != 122:
    raise ValueError("Expected 122 patient records.")

if len(fold_index) != 610:
    raise ValueError("Expected 610 fold assignments.")

if patient_index["patient_id"].duplicated().any():
    raise ValueError("Duplicate patients in patient index.")

if set(fold_index["fold"].unique()) != {1, 2, 3, 4, 5}:
    raise ValueError("Unexpected fold numbers.")

print("Patient records:", len(patient_index))
print("Fold assignment rows:", len(fold_index))
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# VERIFY FOLD DATA AGAINST PATIENT INDEX
# ============================================================

fold_index["label"] = fold_index["label"].astype(int)
patient_index["label"] = patient_index["label"].astype(int)

for patient_id in patient_index["patient_id"]:

    matching = fold_index[
        fold_index["patient_id"] == patient_id
    ]

    if len(matching) != 5:
        raise ValueError(
            f"{patient_id} does not have five fold assignments."
        )

    expected_label = int(
        patient_index.loc[
            patient_index["patient_id"] == patient_id,
            "label"
        ].iloc[0]
    )

    if not (matching["label"] == expected_label).all():
        raise ValueError(f"Label mismatch: {patient_id}")


# ============================================================
# TRAINING FUNCTION FOR ONE FOLD
# ============================================================

def train_one_fold(fold_number):

    print("\n" + "=" * 72)
    print(f"TRAINING FOLD {fold_number}")
    print("=" * 72)

    fold_data = fold_index[
        fold_index["fold"] == fold_number
    ].copy()

    train_pool = fold_data[
        fold_data["role"] == "train"
    ].copy()

    test_data = fold_data[
        fold_data["role"] == "test"
    ].copy()

    if len(train_pool) + len(test_data) != 122:
        raise ValueError("Unexpected fold patient count.")

    if train_pool["patient_id"].isin(
        test_data["patient_id"]
    ).any():
        raise ValueError("Train/test patient leakage.")

    # Internal validation split uses only fold training patients.
    train_data, val_data = train_test_split(
        train_pool,
        test_size=VALIDATION_FRACTION,
        random_state=SEED + fold_number,
        stratify=train_pool["label"]
    )

    train_data = train_data.reset_index(drop=True)
    val_data = val_data.reset_index(drop=True)
    test_data = test_data.reset_index(drop=True)

    print("Training patients:", len(train_data))
    print("Validation patients:", len(val_data))
    print("Test patients:", len(test_data))

    # Fresh model for every fold.
    set_seed(SEED + fold_number)

    model = ResNet18AttentionMIL().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []

    fold_start = time.time()

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        model.train()

        epoch_rng = np.random.default_rng(
            SEED + fold_number * 1000 + epoch
        )

        training_losses = []

        shuffled = train_data.sample(
            frac=1,
            random_state=SEED + fold_number * 100 + epoch
        )

        # One patient bag per optimization step.
        for _, row in shuffled.iterrows():

            bag = load_bag(row)

            bag = sample_training_slices(
                bag,
                MAX_TRAIN_SLICES,
                epoch_rng
            )

            bag = bag.to(DEVICE)

            label = torch.tensor(
                float(row["label"]),
                dtype=torch.float32,
                device=DEVICE
            )

            optimizer.zero_grad(set_to_none=True)

            logit, _ = model(
                bag,
                TRAIN_CHUNK_SIZE
            )

            loss = criterion(logit, label)

            loss.backward()

            # Gradient clipping.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            training_losses.append(float(loss.item()))

            del bag, logit, loss

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ----------------------------------------------------
        # INTERNAL VALIDATION — COMPLETE PATIENT BAGS
        # ----------------------------------------------------

        model.eval()

        val_labels = []
        val_probabilities = []

        with torch.inference_mode():

            for _, row in val_data.iterrows():

                bag = load_bag(row)

                probability = predict_patient(
                    model,
                    bag
                )

                val_labels.append(int(row["label"]))
                val_probabilities.append(probability)

                del bag

        val_labels_array = np.asarray(val_labels)
        val_probs_array = np.asarray(val_probabilities)

        val_probs_tensor = torch.tensor(
            val_probs_array,
            dtype=torch.float32
        )

        val_labels_tensor = torch.tensor(
            val_labels_array,
            dtype=torch.float32
        )

        val_loss = float(
            nn.functional.binary_cross_entropy(
                val_probs_tensor.clamp(1e-7, 1 - 1e-7),
                val_labels_tensor
            ).item()
        )

        train_loss = float(np.mean(training_losses))

        metrics = calculate_metrics(
            val_labels,
            val_probabilities
        )

        record = {
            "fold": fold_number,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_accuracy": metrics["accuracy"],
            "validation_balanced_accuracy": metrics["balanced_accuracy"],
            "validation_auc": metrics["auc"],
        }

        history.append(record)

        print(
            f"Fold {fold_number} | "
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss={train_loss:.4f} | "
            f"Val loss={val_loss:.4f} | "
            f"Val AUC={metrics['auc']}"
        )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}. "
                f"Best epoch: {best_epoch}"
            )

            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)
    model.eval()

    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    fold_dir = OUTPUT_DIR / f"fold_{fold_number}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = fold_dir / "best_model.pt"

    torch.save(
        {
            "fold": fold_number,
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "architecture": "ResNet18_GatedAttention_MIL",
            "training_max_slices": MAX_TRAIN_SLICES,
            "training_chunk_size": TRAIN_CHUNK_SIZE,
            "inference_chunk_size": INFERENCE_CHUNK_SIZE,
            "seed": SEED + fold_number,
        },
        checkpoint_path
    )

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    history_path = fold_dir / "training_history.csv"

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    # --------------------------------------------------------
    # FINAL TEST — COMPLETE TEST BAGS
    # --------------------------------------------------------

    test_labels = []
    test_probabilities = []
    test_predictions = []

    with torch.inference_mode():

        for _, row in test_data.iterrows():

            bag = load_bag(row)

            probability = predict_patient(
                model,
                bag
            )

            prediction = int(probability >= 0.5)

            test_labels.append(int(row["label"]))
            test_probabilities.append(probability)
            test_predictions.append(prediction)

            del bag

    test_metrics = calculate_metrics(
        test_labels,
        test_probabilities
    )

    prediction_table = test_data[
        ["patient_id", "cohort", "label"]
    ].copy()

    prediction_table["probability"] = test_probabilities
    prediction_table["prediction"] = test_predictions

    prediction_table.to_csv(
        fold_dir / "test_predictions.csv",
        index=False
    )

    elapsed = time.time() - fold_start

    fold_result = {
        "fold": fold_number,
        "status": "PASS",
        "training_patients": int(len(train_data)),
        "validation_patients": int(len(val_data)),
        "test_patients": int(len(test_data)),
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_val_loss),
        "test_metrics": test_metrics,
        "checkpoint": str(checkpoint_path.resolve()),
        "elapsed_seconds": round(elapsed, 2),
    }

    with open(
        fold_dir / "fold_result.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(fold_result, f, indent=4)

    print("\nFOLD", fold_number, "TEST RESULTS")
    print(json.dumps(test_metrics, indent=4))

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return fold_result


# ============================================================
# RUN ALL FIVE FOLDS
# ============================================================

all_results = []

for fold_number in range(1, 6):

    result = train_one_fold(fold_number)

    all_results.append(result)

    # Save progress after each completed fold.
    with open(
        OUTPUT_DIR / "training_progress.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(all_results, f, indent=4)


# ============================================================
# FINAL SUMMARY
# ============================================================

results_df = pd.DataFrame([
    {
        "fold": r["fold"],
        "best_epoch": r["best_epoch"],
        "best_validation_loss": r["best_validation_loss"],
        "test_accuracy": r["test_metrics"]["accuracy"],
        "test_balanced_accuracy": r["test_metrics"]["balanced_accuracy"],
        "test_sensitivity": r["test_metrics"]["sensitivity"],
        "test_specificity": r["test_metrics"]["specificity"],
        "test_auc": r["test_metrics"]["auc"],
    }
    for r in all_results
])

results_df.to_csv(
    OUTPUT_DIR / "five_fold_training_results.csv",
    index=False
)

summary = {
    "step": "09",
    "model": "ResNet18 + Gated Attention MIL",
    "status": "PASS",
    "completed_folds": len(all_results),
    "training_max_slices": MAX_TRAIN_SLICES,
    "train_chunk_size": TRAIN_CHUNK_SIZE,
    "inference_chunk_size": INFERENCE_CHUNK_SIZE,
    "epochs_max": EPOCHS,
    "early_stopping_patience": PATIENCE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "fold_results": all_results,
    "interpretation_warning": (
        "Primary cohort has complete source-label confounding. "
        "Performance cannot establish PDAC-specific discrimination."
    ),
}

with open(
    OUTPUT_DIR / "step09_final_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

print("\n" + "=" * 72)
print("STEP 09 FINAL SUMMARY")
print("=" * 72)

print(results_df.to_string(index=False))

print("\nCompleted folds:", len(all_results))
print("Output directory:", OUTPUT_DIR)
print("\nSTEP 09: PASS")
    