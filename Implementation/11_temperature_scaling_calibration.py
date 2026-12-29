
from pathlib import Path
import json
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision.models import resnet18
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss, log_loss
from scipy.optimize import minimize_scalar


# ============================================================
# STEP 11: TEMPERATURE SCALING CALIBRATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INDEX_DIR = ROOT / "results" / "model_development" / "step07_dataset_index"
STEP09_DIR = ROOT / "results" / "model_development" / "step09_model1_training"
STEP10_DIR = ROOT / "results" / "model_development" / "step10_oof_audit"

OUTPUT_DIR = ROOT / "results" / "model_development" / "step11_calibration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOLD_INDEX_PATH = INDEX_DIR / "five_fold_dataset_index.csv"
OOF_PATH = STEP10_DIR / "all_122_oof_predictions.csv"

SEED = 42
VALIDATION_FRACTION = 0.15

FEATURE_DIM = 512
ATTENTION_DIM = 128
DROPOUT = 0.25

INFERENCE_CHUNK_SIZE = 2
ECE_BINS = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MODEL ARCHITECTURE — SAME AS STEP 09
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

        self.tanh_layer = nn.Linear(
            feature_dim, attention_dim
        )

        self.sigmoid_layer = nn.Linear(
            feature_dim, attention_dim
        )

        self.score_layer = nn.Linear(
            attention_dim, 1
        )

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

    def forward(self, bag, chunk_size):

        features = []

        for start in range(
            0, bag.shape[0], chunk_size
        ):

            end = min(
                start + chunk_size,
                bag.shape[0]
            )

            features.append(
                self.encoder(bag[start:end])
            )

        features = torch.cat(features, dim=0)

        patient_features, attention = self.attention(
            features
        )

        logit = self.classifier(
            patient_features.unsqueeze(0)
        ).squeeze()

        return logit, attention


# ============================================================
# LOAD PATIENT BAG
# ============================================================

def load_bag(row):

    path = Path(row["bag_path"])

    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:

        bag = data[str(row["bag_key"])].astype(
            np.float32
        )

    if bag.ndim != 4:
        raise ValueError(
            f"Invalid bag dimensions: {row['patient_id']}"
        )

    if bag.shape[1:] != (1, 224, 224):
        raise ValueError(
            f"Unexpected bag shape: {bag.shape}"
        )

    if not np.isfinite(bag).all():
        raise ValueError(
            f"Non-finite bag values: {row['patient_id']}"
        )

    return torch.from_numpy(bag)


# ============================================================
# GENERATE PATIENT LOGITS
# ============================================================

def get_patient_logit(model, row):

    bag = load_bag(row).to(DEVICE)

    with torch.inference_mode():

        logit, _ = model(
            bag,
            INFERENCE_CHUNK_SIZE
        )

    result = float(logit.item())

    del bag

    return result


# ============================================================
# CALIBRATION FUNCTIONS
# ============================================================

def sigmoid(x):

    x = np.asarray(x, dtype=np.float64)

    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def calculate_ece(labels, probabilities, bins=10):

    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    confidence = np.maximum(
        probabilities,
        1.0 - probabilities
    )

    predictions = (probabilities >= 0.5).astype(int)

    correctness = (
        predictions == labels
    ).astype(float)

    ece = 0.0

    edges = np.linspace(0.0, 1.0, bins + 1)

    for i in range(bins):

        if i == bins - 1:

            mask = (
                (confidence >= edges[i])
                & (confidence <= edges[i + 1])
            )

        else:

            mask = (
                (confidence >= edges[i])
                & (confidence < edges[i + 1])
            )

        if mask.sum() == 0:
            continue

        bin_accuracy = correctness[mask].mean()
        bin_confidence = confidence[mask].mean()

        ece += (
            mask.mean()
            * abs(bin_accuracy - bin_confidence)
        )

    return float(ece)


def calculate_calibration_metrics(labels, probabilities):

    labels = np.asarray(labels, dtype=int)

    probabilities = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-7,
        1 - 1e-7
    )

    return {
        "patients": int(len(labels)),
        "brier_score": float(
            brier_score_loss(labels, probabilities)
        ),
        "log_loss": float(
            log_loss(labels, probabilities, labels=[0, 1])
        ),
        "ece_10_bins": calculate_ece(
            labels,
            probabilities,
            ECE_BINS
        ),
        "mean_probability": float(
            probabilities.mean()
        ),
        "mean_confidence": float(
            np.maximum(
                probabilities,
                1 - probabilities
            ).mean()
        )
    }


def fit_temperature(validation_logits, validation_labels):

    logits = np.asarray(
        validation_logits,
        dtype=np.float64
    )

    labels = np.asarray(
        validation_labels,
        dtype=np.float64
    )

    if len(np.unique(labels)) != 2:
        raise ValueError(
            "Calibration validation set must contain both classes."
        )

    def objective(log_temperature):

        temperature = np.exp(log_temperature)

        probabilities = sigmoid(
            logits / temperature
        )

        probabilities = np.clip(
            probabilities,
            1e-7,
            1 - 1e-7
        )

        return log_loss(
            labels,
            probabilities,
            labels=[0, 1]
        )

    result = minimize_scalar(
        objective,
        bounds=(-4.0, 4.0),
        method="bounded",
        options={"xatol": 1e-8}
    )

    if not result.success:
        raise RuntimeError(
            "Temperature optimization failed."
        )

    return float(np.exp(result.x))


# ============================================================
# LOAD ORIGINAL FOLD ASSIGNMENTS AND OOF RESULTS
# ============================================================

print("=" * 72)
print("STEP 11: TEMPERATURE SCALING CALIBRATION")
print("=" * 72)

fold_index = pd.read_csv(FOLD_INDEX_PATH)
oof = pd.read_csv(OOF_PATH)

if "label" not in fold_index.columns:
    if "label_fold" in fold_index.columns:
        fold_index = fold_index.rename(
            columns={"label_fold": "label"}
        )
    else:
        raise ValueError("Missing label in fold index.")

if "cohort" not in fold_index.columns:
    if "cohort_fold" in fold_index.columns:
        fold_index = fold_index.rename(
            columns={"cohort_fold": "cohort"}
        )
    else:
        raise ValueError("Missing cohort in fold index.")

fold_index["label"] = fold_index["label"].astype(int)
oof["label"] = oof["label"].astype(int)

if len(oof) != 122:
    raise ValueError("Expected 122 OOF predictions.")

if oof["patient_id"].nunique() != 122:
    raise ValueError("Duplicate OOF patient IDs.")

print("OOF predictions:", len(oof))
print("Device:", DEVICE)


# ============================================================
# PROCESS EACH FOLD
# ============================================================

all_calibrated_predictions = []
fold_results = []

for fold_number in range(1, 6):

    print("\n" + "=" * 72)
    print(f"CALIBRATING FOLD {fold_number}")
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

    # Reconstruct exactly the original Step 09 split.
    train_data, validation_data = train_test_split(
        train_pool,
        test_size=VALIDATION_FRACTION,
        random_state=SEED + fold_number,
        stratify=train_pool["label"]
    )

    validation_data = validation_data.reset_index(
        drop=True
    )

    test_data = test_data.reset_index(
        drop=True
    )

    print(
        "Validation patients:",
        len(validation_data)
    )

    print(
        "Held-out test patients:",
        len(test_data)
    )

    # --------------------------------------------------------
    # LOAD BEST CHECKPOINT
    # --------------------------------------------------------

    checkpoint_path = (
        STEP09_DIR
        / f"fold_{fold_number}"
        / "best_model.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if checkpoint["fold"] != fold_number:
        raise ValueError(
            "Checkpoint fold mismatch."
        )

    model = ResNet18AttentionMIL().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------------------------------
    # VALIDATION LOGITS
    # --------------------------------------------------------

    validation_logits = []
    validation_labels = []

    for _, row in validation_data.iterrows():

        logit = get_patient_logit(
            model,
            row
        )

        validation_logits.append(logit)
        validation_labels.append(int(row["label"]))

    validation_logits = np.asarray(
        validation_logits
    )

    validation_labels = np.asarray(
        validation_labels
    )

    # --------------------------------------------------------
    # FIT TEMPERATURE USING VALIDATION ONLY
    # --------------------------------------------------------

    temperature = fit_temperature(
        validation_logits,
        validation_labels
    )

    validation_raw = sigmoid(
        validation_logits
    )

    validation_calibrated = sigmoid(
        validation_logits / temperature
    )

    validation_raw_metrics = calculate_calibration_metrics(
        validation_labels,
        validation_raw
    )

    validation_calibrated_metrics = calculate_calibration_metrics(
        validation_labels,
        validation_calibrated
    )

    print("Temperature:", round(temperature, 6))

    print(
        "Validation Brier:",
        round(validation_raw_metrics["brier_score"], 6),
        "->",
        round(
            validation_calibrated_metrics["brier_score"],
            6
        )
    )

    # --------------------------------------------------------
    # HELD-OUT TEST LOGITS
    # --------------------------------------------------------

    test_logits = []

    for _, row in test_data.iterrows():

        logit = get_patient_logit(
            model,
            row
        )

        test_logits.append(logit)

    test_logits = np.asarray(test_logits)

    raw_probabilities = sigmoid(test_logits)

    calibrated_probabilities = sigmoid(
        test_logits / temperature
    )

    # --------------------------------------------------------
    # VERIFY RAW PROBABILITIES AGAINST STEP 10
    # --------------------------------------------------------

    original = oof[
        oof["fold"] == fold_number
    ][["patient_id", "probability"]].copy()

    regenerated = pd.DataFrame({
        "patient_id": test_data["patient_id"].to_numpy(),
        "raw_probability": raw_probabilities
    })

    comparison = regenerated.merge(
        original,
        on="patient_id",
        how="inner",
        validate="one_to_one"
    )

    if len(comparison) != len(test_data):
        raise ValueError(
            "Missing original OOF probabilities."
        )

    max_difference = float(
        np.max(
            np.abs(
                comparison["raw_probability"].to_numpy()
                - comparison["probability"].to_numpy()
            )
        )
    )

    print(
        "Maximum raw probability difference:",
        f"{max_difference:.10f}"
    )

    if max_difference > 1e-5:
        raise ValueError(
            "Regenerated probabilities do not match Step 10."
        )

    # --------------------------------------------------------
    # TEST CALIBRATION METRICS
    # --------------------------------------------------------

    test_labels = test_data["label"].to_numpy(
        dtype=int
    )

    raw_metrics = calculate_calibration_metrics(
        test_labels,
        raw_probabilities
    )

    calibrated_metrics = calculate_calibration_metrics(
        test_labels,
        calibrated_probabilities
    )

    print("\nHeld-out test calibration:")
    print(
        "Raw Brier:",
        round(raw_metrics["brier_score"], 6)
    )

    print(
        "Calibrated Brier:",
        round(calibrated_metrics["brier_score"], 6)
    )

    print(
        "Raw ECE:",
        round(raw_metrics["ece_10_bins"], 6)
    )

    print(
        "Calibrated ECE:",
        round(calibrated_metrics["ece_10_bins"], 6)
    )

    # --------------------------------------------------------
    # SAVE FOLD PREDICTIONS
    # --------------------------------------------------------

    fold_predictions = test_data[
        ["patient_id", "cohort", "label"]
    ].copy()

    fold_predictions["fold"] = fold_number
    fold_predictions["raw_probability"] = raw_probabilities
    fold_predictions["temperature"] = temperature

    fold_predictions["calibrated_probability"] = (
        calibrated_probabilities
    )

    fold_predictions["raw_prediction"] = (
        raw_probabilities >= 0.5
    ).astype(int)

    fold_predictions["calibrated_prediction"] = (
        calibrated_probabilities >= 0.5
    ).astype(int)

    all_calibrated_predictions.append(
        fold_predictions
    )

    fold_result = {
        "fold": fold_number,
        "temperature": temperature,
        "validation_raw": validation_raw_metrics,
        "validation_calibrated": validation_calibrated_metrics,
        "test_raw": raw_metrics,
        "test_calibrated": calibrated_metrics,
        "raw_probability_max_difference": max_difference
    }

    fold_results.append(fold_result)

    fold_dir = OUTPUT_DIR / f"fold_{fold_number}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    fold_predictions.to_csv(
        fold_dir / "calibrated_test_predictions.csv",
        index=False
    )

    with open(
        fold_dir / "calibration_result.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(fold_result, f, indent=4)

    del model
    del checkpoint

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# POOLED CALIBRATION RESULTS
# ============================================================

calibrated_oof = pd.concat(
    all_calibrated_predictions,
    ignore_index=True
)

if len(calibrated_oof) != 122:
    raise ValueError(
        "Expected 122 calibrated OOF predictions."
    )

if calibrated_oof["patient_id"].nunique() != 122:
    raise ValueError(
        "Duplicate patients in calibrated OOF predictions."
    )

calibrated_oof = calibrated_oof.sort_values(
    ["fold", "patient_id"]
).reset_index(drop=True)

pooled_raw_metrics = calculate_calibration_metrics(
    calibrated_oof["label"],
    calibrated_oof["raw_probability"]
)

pooled_calibrated_metrics = calculate_calibration_metrics(
    calibrated_oof["label"],
    calibrated_oof["calibrated_probability"]
)

calibrated_oof.to_csv(
    OUTPUT_DIR / "all_122_calibrated_oof_predictions.csv",
    index=False
)

comparison = pd.DataFrame([
    {
        "probability_type": "Raw",
        **pooled_raw_metrics
    },
    {
        "probability_type": "Temperature calibrated",
        **pooled_calibrated_metrics
    }
])

comparison.to_csv(
    OUTPUT_DIR / "pooled_calibration_comparison.csv",
    index=False
)

fold_temperature_table = pd.DataFrame([
    {
        "fold": item["fold"],
        "temperature": item["temperature"],
        "raw_brier": item["test_raw"]["brier_score"],
        "calibrated_brier": item["test_calibrated"]["brier_score"],
        "raw_log_loss": item["test_raw"]["log_loss"],
        "calibrated_log_loss": item["test_calibrated"]["log_loss"],
        "raw_ece": item["test_raw"]["ece_10_bins"],
        "calibrated_ece": item["test_calibrated"]["ece_10_bins"],
    }
    for item in fold_results
])

fold_temperature_table.to_csv(
    OUTPUT_DIR / "fold_temperature_results.csv",
    index=False
)

summary = {
    "step": "11",
    "status": "PASS",
    "method": "Temperature scaling",
    "calibration_fit_data": (
        "Internal validation patients from each training fold"
    ),
    "held_out_test_used_for_fitting": False,
    "patient_count": int(len(calibrated_oof)),
    "fold_results": fold_results,
    "pooled_raw_metrics": pooled_raw_metrics,
    "pooled_calibrated_metrics": pooled_calibrated_metrics,
    "interpretation_warning": (
        "Calibration is assessed within a source-confounded cohort. "
        "It does not establish calibration under independent "
        "clinical or external distribution shift."
    )
}

with open(
    OUTPUT_DIR / "step11_calibration_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

print("\n" + "=" * 72)
print("STEP 11 FINAL SUMMARY")
print("=" * 72)

print(comparison.to_string(index=False))

print("\nFold temperatures:")
print(fold_temperature_table.to_string(index=False))

print("\nOutput directory:", OUTPUT_DIR)
print("STEP 11: PASS")
