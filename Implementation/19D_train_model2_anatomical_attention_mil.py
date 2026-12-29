
from pathlib import Path
import json
import random
import time
import copy

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.optim import AdamW

from torchvision.models import resnet18

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    log_loss,
)

# ============================================================
# STEP 19D — MODEL 2 TRAINING
# Anatomical Context-Enhanced Attention MIL
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INDEX_DIR = (
    ROOT / "results" / "model_development"
    / "step19c_model2_dataset_index"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step19d_model2_training"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_INDEX_PATH = (
    INDEX_DIR / "model2_patient_dataset_index.csv"
)

FOLD_INDEX_PATH = (
    INDEX_DIR / "model2_five_fold_dataset_index.csv"
)

# ============================================================
# TRAINING CONFIGURATION
# Matched to Model 1 Step 09
# ============================================================

SEED = 42

N_FOLDS = 5

EPOCHS = 20

PATIENCE = 5

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

VALIDATION_FRACTION = 0.15

MAX_TRAIN_SLICES = 8

TRAIN_CHUNK_SIZE = 2

INFERENCE_CHUNK_SIZE = 2

FEATURE_DIM = 512

ATTENTION_DIM = 128

DROPOUT = 0.25

GRADIENT_CLIP = 1.0

INPUT_CHANNELS = 2

IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class ResNet18AnatomicalEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        backbone = resnet18(weights=None)

        backbone.conv1 = nn.Conv2d(
            in_channels=INPUT_CHANNELS,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        self.feature_extractor = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):

        features = self.feature_extractor(x)

        features = torch.flatten(
            features,
            start_dim=1,
        )

        return self.dropout(features)

class GatedAttentionMIL(nn.Module):

    def __init__(self):

        super().__init__()

        self.attention_tanh = nn.Linear(
            FEATURE_DIM,
            ATTENTION_DIM,
        )

        self.attention_sigmoid = nn.Linear(
            FEATURE_DIM,
            ATTENTION_DIM,
        )

        self.attention_score = nn.Linear(
            ATTENTION_DIM,
            1,
        )

    def forward(self, features):

        tanh_features = torch.tanh(
            self.attention_tanh(features)
        )

        sigmoid_features = torch.sigmoid(
            self.attention_sigmoid(features)
        )

        gated_features = (
            tanh_features * sigmoid_features
        )

        scores = self.attention_score(
            gated_features
        ).squeeze(-1)

        attention = torch.softmax(
            scores,
            dim=0,
        )

        patient_features = torch.sum(
            attention.unsqueeze(-1) * features,
            dim=0,
        )

        return patient_features, attention

class ResNet18AnatomicalAttentionMIL(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = ResNet18AnatomicalEncoder()

        self.attention = GatedAttentionMIL()

        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(FEATURE_DIM, 1),
        )

    def forward(
        self,
        bag,
        chunk_size=INFERENCE_CHUNK_SIZE,
        return_attention=False,
    ):

        if bag.ndim != 4:
            raise ValueError(
                f"Expected [N,2,224,224], got {bag.shape}"
            )

        if bag.shape[1:] != (
            INPUT_CHANNELS,
            IMAGE_SIZE,
            IMAGE_SIZE,
        ):
            raise ValueError(
                f"Unexpected input shape: {bag.shape}"
            )

        feature_chunks = []

        for start in range(
            0,
            bag.shape[0],
            chunk_size,
        ):

            end = min(
                start + chunk_size,
                bag.shape[0],
            )

            features = self.encoder(
                bag[start:end]
            )

            feature_chunks.append(features)

        slice_features = torch.cat(
            feature_chunks,
            dim=0,
        )

        patient_features, attention = (
            self.attention(slice_features)
        )

        logit = self.classifier(
            patient_features.unsqueeze(0)
        ).squeeze()

        if return_attention:

            return {
                "logit": logit,
                "probability": torch.sigmoid(logit),
                "attention": attention,
                "slice_features": slice_features,
            }

        return logit

# ============================================================
# DATA LOADING
# ============================================================

def load_patient_bag(row):

    bag_path = Path(str(row["bag_path"]))

    if not bag_path.is_file():

        raise FileNotFoundError(bag_path)

    with np.load(
        bag_path,
        allow_pickle=False,
    ) as data:

        images = data[str(row["bag_key"])].astype(
            np.float32,
            copy=True,
        )

        stored_patient_id = str(
            data["patient_id"].item()
        )

    if stored_patient_id != str(row["patient_id"]):

        raise ValueError(
            f"Patient mismatch: {row['patient_id']}"
        )

    if images.ndim != 4 or images.shape[1:] != (
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
    ):

        raise ValueError(
            f"Invalid bag shape for {row['patient_id']}: "
            f"{images.shape}"
        )

    if not np.isfinite(images).all():

        raise ValueError(
            f"Non-finite values: {row['patient_id']}"
        )

    if images[:, 0].min() < 0 or images[:, 0].max() > 1:

        raise ValueError(
            f"CT range violation: {row['patient_id']}"
        )

    if not np.isin(
        np.unique(images[:, 1]),
        [0.0, 1.0],
    ).all():

        raise ValueError(
            f"Non-binary pancreas mask: {row['patient_id']}"
        )

    return torch.from_numpy(images)

# ============================================================
# SLICE SAMPLING
# ============================================================

def sample_training_slices(
    bag,
    rng,
    max_slices=MAX_TRAIN_SLICES,
):

    n_slices = bag.shape[0]

    if n_slices <= max_slices:
        return bag

    selected = rng.choice(
        n_slices,
        size=max_slices,
        replace=False,
    )

    selected = np.sort(selected)

    return bag[selected]

# ============================================================
# PATIENT PREDICTION
# ============================================================

def predict_patient(
    model,
    row,
):

    model.eval()

    bag = load_patient_bag(row).to(DEVICE)

    with torch.inference_mode():

        logit = model(
            bag,
            chunk_size=INFERENCE_CHUNK_SIZE,
        )

        probability = torch.sigmoid(logit)

    result = {
        "patient_id": str(row["patient_id"]),
        "label": int(row["label"]),
        "probability": float(probability.cpu().item()),
        "prediction": int(
            probability.cpu().item() >= 0.5
        ),
    }

    del bag
    del logit
    del probability

    return result

# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "sensitivity": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "specificity": float(
            tn / (tn + fp)
            if (tn + fp) > 0 else 0.0
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ) if len(np.unique(y_true)) == 2 else None,

        "brier_score": float(
            np.mean(
                (probabilities - y_true) ** 2
            )
        ),

        "log_loss": float(
            log_loss(
                y_true,
                np.clip(
                    probabilities,
                    1e-7,
                    1 - 1e-7,
                ),
                labels=[0, 1],
            )
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "n_patients": int(len(y_true)),

    }

    return metrics

# ============================================================
# ONE FOLD TRAINING
# ============================================================

def train_one_fold(
    fold,
    patient_index,
    fold_index,
):

    print("\n" + "=" * 75)
    print(f"MODEL 2 — FOLD {fold}")
    print("=" * 75)

    fold_output = (
        OUTPUT_DIR / f"fold_{fold}"
    )

    fold_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    fold_data = fold_index[
        fold_index["fold"] == fold
    ].copy()

    train_pool = fold_data[
        fold_data["role"] == "train"
    ].copy()

    test_data = fold_data[
        fold_data["role"] == "test"
    ].copy()

    if len(train_pool) == 0 or len(test_data) == 0:

        raise ValueError(
            f"Fold {fold} has an empty train or test set."
        )

    # --------------------------------------------------------
    # INTERNAL VALIDATION SPLIT
    # Same strategy and seed as Model 1.
    # --------------------------------------------------------

    train_data, validation_data = train_test_split(
        train_pool,
        test_size=VALIDATION_FRACTION,
        random_state=SEED + fold,
        stratify=train_pool["label"],
    )

    train_data = train_data.reset_index(drop=True)

    validation_data = validation_data.reset_index(
        drop=True
    )

    test_data = test_data.reset_index(drop=True)

    print(
        "Train patients:",
        len(train_data),
    )

    print(
        "Validation patients:",
        len(validation_data),
    )

    print(
        "Test patients:",
        len(test_data),
    )

    # --------------------------------------------------------
    # FRESH MODEL PER FOLD
    # --------------------------------------------------------

    set_seed(SEED + fold)

    model = ResNet18AnatomicalAttentionMIL().to(
        DEVICE
    )

    criterion = nn.BCEWithLogitsLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_validation_loss = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    best_state = None

    history = []

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        model.train()

        train_losses = []

        # Same patient shuffle strategy as Model 1.
        shuffled_train = train_data.sample(
            frac=1.0,
            random_state=(
                SEED + fold * 100 + epoch
            ),
        ).reset_index(drop=True)

        epoch_rng = np.random.default_rng(
            SEED + fold * 1000 + epoch
        )

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        for _, row in shuffled_train.iterrows():

            optimizer.zero_grad(set_to_none=True)

            bag = load_patient_bag(row)

            bag = sample_training_slices(
                bag,
                epoch_rng,
            )

            bag = bag.to(DEVICE)

            label = torch.tensor(
                float(row["label"]),
                dtype=torch.float32,
                device=DEVICE,
            )

            logit = model(
                bag,
                chunk_size=TRAIN_CHUNK_SIZE,
            )

            loss = criterion(
                logit.reshape(1),
                label.reshape(1),
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRADIENT_CLIP,
            )

            optimizer.step()

            train_losses.append(
                float(loss.detach().cpu().item())
            )

            del bag
            del logit
            del loss

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mean_train_loss = float(
            np.mean(train_losses)
        )

        # ----------------------------------------------------
        # VALIDATION
        # Complete patient bags, no random slice sampling.
        # ----------------------------------------------------

        model.eval()

        validation_losses = []

        validation_probabilities = []

        validation_labels = []

        with torch.inference_mode():

            for _, row in validation_data.iterrows():

                bag = load_patient_bag(row).to(
                    DEVICE
                )

                label = torch.tensor(
                    float(row["label"]),
                    dtype=torch.float32,
                    device=DEVICE,
                )

                logit = model(
                    bag,
                    chunk_size=INFERENCE_CHUNK_SIZE,
                )

                loss = criterion(
                    logit.reshape(1),
                    label.reshape(1),
                )

                probability = torch.sigmoid(logit)

                validation_losses.append(
                    float(loss.cpu().item())
                )

                validation_probabilities.append(
                    float(probability.cpu().item())
                )

                validation_labels.append(
                    int(row["label"])
                )

                del bag
                del logit
                del probability
                del loss

        mean_validation_loss = float(
            np.mean(validation_losses)
        )

        validation_predictions = (
            np.asarray(validation_probabilities) >= 0.5
        ).astype(int)

        validation_accuracy = float(
            accuracy_score(
                validation_labels,
                validation_predictions,
            )
        )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        improved = (
            mean_validation_loss
            < best_validation_loss
        )

        if improved:

            best_validation_loss = (
                mean_validation_loss
            )

            best_epoch = epoch

            epochs_without_improvement = 0

            best_state = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "model_state_dict": best_state,
                    "optimizer_state_dict": (
                        optimizer.state_dict()
                    ),
                    "best_validation_loss": (
                        best_validation_loss
                    ),
                    "architecture": (
                        "ResNet18_Anatomical_GatedAttention_MIL"
                    ),
                    "input_channels": INPUT_CHANNELS,
                    "feature_dim": FEATURE_DIM,
                    "attention_dim": ATTENTION_DIM,
                    "dropout": DROPOUT,
                    "seed": SEED + fold,
                },
                fold_output / "best_model.pt",
            )

        else:

            epochs_without_improvement += 1

        epoch_seconds = (
            time.time() - epoch_start
        )

        epoch_record = {

            "fold": fold,

            "epoch": epoch,

            "train_loss": mean_train_loss,

            "validation_loss": mean_validation_loss,

            "validation_accuracy": (
                validation_accuracy
            ),

            "best_validation_loss": (
                best_validation_loss
            ),

            "best_epoch": best_epoch,

            "improved": bool(improved),

            "epoch_seconds": round(
                epoch_seconds,
                3,
            ),

        }

        history.append(epoch_record)

        print(
            f"Fold {fold} | "
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss={mean_train_loss:.5f} | "
            f"Val Loss={mean_validation_loss:.5f} | "
            f"Val Acc={validation_accuracy:.4f} | "
            f"Best Epoch={best_epoch}"
        )

        # Save fold history progressively.
        pd.DataFrame(history).to_csv(
            fold_output / "training_history.csv",
            index=False,
        )

        progress = {

            "fold": fold,

            "current_epoch": epoch,

            "best_epoch": best_epoch,

            "best_validation_loss": (
                best_validation_loss
            ),

            "epochs_without_improvement": (
                epochs_without_improvement
            ),

            "status": "TRAINING",

        }

        with open(
            fold_output / "fold_progress.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                progress,
                file,
                indent=4,
            )

        if epochs_without_improvement >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}."
            )

            break

    # --------------------------------------------------------
    # LOAD BEST CHECKPOINT
    # --------------------------------------------------------

    checkpoint_path = (
        fold_output / "best_model.pt"
    )

    if not checkpoint_path.is_file():

        raise RuntimeError(
            f"Best checkpoint missing for fold {fold}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------------------------------
    # HELD-OUT TEST PREDICTIONS
    # --------------------------------------------------------

    test_predictions = []

    for _, row in test_data.iterrows():

        prediction = predict_patient(
            model,
            row,
        )

        prediction["fold"] = fold

        prediction["cohort"] = str(
            row["cohort"]
        )

        test_predictions.append(
            prediction
        )

    test_prediction_df = pd.DataFrame(
        test_predictions
    )

    test_prediction_df.to_csv(
        fold_output / "test_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FOLD TEST METRICS
    # --------------------------------------------------------

    fold_metrics = calculate_metrics(
        test_prediction_df["label"],
        test_prediction_df["probability"],
    )

    fold_result = {

        "fold": fold,

        "best_epoch": best_epoch,

        "epochs_completed": len(history),

        "best_validation_loss": (
            best_validation_loss
        ),

        "train_patients": len(train_data),

        "validation_patients": len(validation_data),

        "test_patients": len(test_data),

        "test_metrics": fold_metrics,

        "checkpoint": str(
            checkpoint_path.resolve()
        ),

        "status": "COMPLETED",

    }

    with open(
        fold_output / "fold_result.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            fold_result,
            file,
            indent=4,
        )

    print("\nFOLD TEST RESULTS")

    for key, value in fold_metrics.items():

        print(f"{key}: {value}")

    print(
        f"\nFOLD {fold} COMPLETED | "
        f"Best epoch: {best_epoch}"
    )

    del model
    del optimizer

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    return fold_result, test_predictions

# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    start_time = time.time()

    print("=" * 75)
    print("STEP 19D — MODEL 2 FIVE-FOLD TRAINING")
    print("=" * 75)

    print("Device:", DEVICE)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print("\nTRAINING CONFIGURATION")

    print("Folds:", N_FOLDS)
    print("Maximum epochs:", EPOCHS)
    print("Early stopping patience:", PATIENCE)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Validation fraction:", VALIDATION_FRACTION)
    print("Maximum training slices:", MAX_TRAIN_SLICES)
    print("Training chunk size:", TRAIN_CHUNK_SIZE)
    print("Inference chunk size:", INFERENCE_CHUNK_SIZE)
    print("Input channels:", INPUT_CHANNELS)

    # --------------------------------------------------------
    # LOAD INDEXES
    # --------------------------------------------------------

    if not PATIENT_INDEX_PATH.is_file():
        raise FileNotFoundError(PATIENT_INDEX_PATH)

    if not FOLD_INDEX_PATH.is_file():
        raise FileNotFoundError(FOLD_INDEX_PATH)

    patient_index = pd.read_csv(
        PATIENT_INDEX_PATH
    )

    fold_index = pd.read_csv(
        FOLD_INDEX_PATH
    )

    if len(patient_index) != 122:
        raise ValueError(
            "Expected 122 patients."
        )

    if len(fold_index) != 610:
        raise ValueError(
            "Expected 610 fold assignment rows."
        )

    if patient_index["patient_id"].duplicated().any():
        raise ValueError(
            "Duplicate patient IDs."
        )

    if not set(fold_index["fold"].unique()) == {
        1, 2, 3, 4, 5
    }:
        raise ValueError(
            "Unexpected fold numbers."
        )

    # --------------------------------------------------------
    # VERIFY PATIENT/FOLD INDEX CONSISTENCY
    # --------------------------------------------------------

    patient_ids = set(
        patient_index["patient_id"].astype(str)
    )

    fold_patient_ids = set(
        fold_index["patient_id"].astype(str)
    )

    if patient_ids != fold_patient_ids:

        raise ValueError(
            "Patient IDs differ between indexes."
        )

    print("\nDATASET VALIDATION")

    print("Patients:", len(patient_index))

    print("Fold rows:", len(fold_index))

    print(
        "Cohort distribution:\n",
        patient_index["cohort"].value_counts(),
    )

    print(
        "Label distribution:\n",
        patient_index["label"].value_counts(),
    )

    # --------------------------------------------------------
    # FOLD DISTRIBUTION
    # --------------------------------------------------------

    print("\nFOLD DISTRIBUTION")

    print(
        fold_index.groupby(
            ["fold", "role"]
        ).size()
    )

    # --------------------------------------------------------
    # RUN FIVE FOLDS
    # --------------------------------------------------------

    all_fold_results = []

    all_oof_predictions = []

    for fold in range(1, N_FOLDS + 1):

        fold_result, fold_predictions = train_one_fold(
            fold=fold,
            patient_index=patient_index,
            fold_index=fold_index,
        )

        all_fold_results.append(
            fold_result
        )

        all_oof_predictions.extend(
            fold_predictions
        )

        # Save progress after every completed fold.
        progress_summary = {

            "completed_folds": [
                x["fold"] for x in all_fold_results
            ],

            "total_folds": N_FOLDS,

            "status": "IN_PROGRESS",

        }

        with open(
            OUTPUT_DIR / "training_progress.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                progress_summary,
                file,
                indent=4,
            )

    # --------------------------------------------------------
    # OOF PREDICTIONS
    # --------------------------------------------------------

    oof_df = pd.DataFrame(
        all_oof_predictions
    )

    oof_df = oof_df.sort_values(
        "patient_id"
    ).reset_index(drop=True)

    if len(oof_df) != 122:

        raise RuntimeError(
            f"Expected 122 OOF predictions, got {len(oof_df)}"
        )

    if oof_df["patient_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate OOF patient predictions."
        )

    if set(oof_df["patient_id"].astype(str)) != patient_ids:

        raise RuntimeError(
            "OOF patient set does not match primary cohort."
        )

    oof_df.to_csv(
        OUTPUT_DIR / "all_122_oof_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # POOLED OOF METRICS
    # --------------------------------------------------------

    pooled_metrics = calculate_metrics(
        oof_df["label"],
        oof_df["probability"],
    )

    with open(
        OUTPUT_DIR / "step19d_oof_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            pooled_metrics,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FOLD RESULTS
    # --------------------------------------------------------

    fold_results_df = pd.DataFrame([
        {
            "fold": result["fold"],
            "best_epoch": result["best_epoch"],
            "epochs_completed": result["epochs_completed"],
            "best_validation_loss": result[
                "best_validation_loss"
            ],
            **result["test_metrics"],
        }
        for result in all_fold_results
    ])

    fold_results_df.to_csv(
        OUTPUT_DIR / "five_fold_training_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # COHORT-WISE OOF ANALYSIS
    # --------------------------------------------------------

    cohort_metrics = []

    for cohort, group in oof_df.groupby("cohort"):

        probabilities = group["probability"].to_numpy()

        labels = group["label"].to_numpy()

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        cohort_metrics.append({

            "cohort": cohort,

            "patients": int(len(group)),

            "label_0": int((labels == 0).sum()),

            "label_1": int((labels == 1).sum()),

            "mean_probability": float(
                probabilities.mean()
            ),

            "accuracy": float(
                accuracy_score(labels, predictions)
            ),

            "sensitivity": float(
                recall_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),

        })

    cohort_metrics_df = pd.DataFrame(
        cohort_metrics
    )

    cohort_metrics_df.to_csv(
        OUTPUT_DIR / "cohort_oof_probability_analysis.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    elapsed_seconds = time.time() - start_time

    summary = {

        "step": "19D",

        "model": (
            "Model 2 — ResNet18 Anatomical "
            "Gated Attention MIL"
        ),

        "status": "COMPLETED",

        "device": str(DEVICE),

        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),

        "training_configuration": {

            "folds": N_FOLDS,

            "epochs": EPOCHS,

            "patience": PATIENCE,

            "learning_rate": LEARNING_RATE,

            "weight_decay": WEIGHT_DECAY,

            "validation_fraction": VALIDATION_FRACTION,

            "maximum_training_slices": MAX_TRAIN_SLICES,

            "training_chunk_size": TRAIN_CHUNK_SIZE,

            "inference_chunk_size": INFERENCE_CHUNK_SIZE,

            "feature_dimension": FEATURE_DIM,

            "attention_dimension": ATTENTION_DIM,

            "dropout": DROPOUT,

            "input_channels": INPUT_CHANNELS,

        },

        "patients": len(patient_index),

        "oof_predictions": len(oof_df),

        "fold_results": all_fold_results,

        "pooled_oof_metrics": pooled_metrics,

        "cohort_analysis": cohort_metrics,

        "elapsed_seconds": round(
            elapsed_seconds,
            2,
        ),

        "research_limitations": [

            "The primary cohort has complete source-label confounding.",

            "Pooled metrics do not establish PDAC-specific discrimination.",

            "The five fold models have overlapping training sets.",

            "Pancreas masks are additional anatomical inputs and may not be available at deployment.",

            "No tumour masks were used as model inputs.",

            "The OOF metrics describe the primary cohort only.",

        ],

        "model1_files_modified": False,

        "preserved_folds_modified": False,

        "tumor_masks_used_as_input": False,

    }

    with open(
        OUTPUT_DIR / "step19d_final_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("STEP 19D — FINAL TRAINING SUMMARY")

    print("=" * 75)

    print("Completed folds:", len(all_fold_results))

    print("OOF predictions:", len(oof_df))

    print("\nPOOLED OOF METRICS")

    for key, value in pooled_metrics.items():

        print(f"{key}: {value}")

    print("\nFOLD RESULTS")

    print(
        fold_results_df[
            [
                "fold",
                "best_epoch",
                "accuracy",
                "balanced_accuracy",
                "sensitivity",
                "specificity",
                "roc_auc",
                "f1",
            ]
        ].to_string(index=False)
    )

    print("\nCOHORT OOF ANALYSIS")

    print(
        cohort_metrics_df.to_string(index=False)
    )

    print("\nOUTPUT DIRECTORY:")

    print(OUTPUT_DIR)

    print("\nIMPORTANT RESEARCH NOTES:")

    print(
        "Primary cohort source-label confounding remains."
    )

    print(
        "Pooled metrics are not proof of PDAC-specific discrimination."
    )

    print(
        "Fold models are correlated because their training sets overlap."
    )

    print(
        "No tumour masks were used as model inputs."
    )

    print(
        "Original Model 1 files were not modified."
    )

    print("\nSTEP 19D: COMPLETED")

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()