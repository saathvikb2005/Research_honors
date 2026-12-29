
from pathlib import Path
import json
import time
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torchvision.models import resnet18


# ============================================================
# STEP 19B — MODEL 2 ARCHITECTURE
# PANCREAS ANATOMICAL CONTEXT-ENHANCED ATTENTION MIL
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INDEX_DIR = (
    ROOT / "results" / "model_development"
    / "step07_dataset_index"
)

ANATOMICAL_DIR = (
    ROOT / "results" / "model_development"
    / "step18a_anatomical_bags"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step19b_model2_architecture"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_INDEX_PATH = (
    INDEX_DIR / "patient_dataset_index.csv"
)

FOLD_INDEX_PATH = (
    INDEX_DIR / "five_fold_dataset_index.csv"
)

FEATURE_DIM = 512
ATTENTION_DIM = 128
DROPOUT_RATE = 0.25

INPUT_CHANNELS = 2
INPUT_HEIGHT = 224
INPUT_WIDTH = 224

SLICE_CHUNK_SIZE = 1

SEED = 42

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


set_seed(SEED)


# ============================================================
# MODEL 2 — RESNET-18 SLICE ENCODER
# ============================================================

class ResNet18AnatomicalEncoder(nn.Module):

    def __init__(
        self,
        dropout_rate=0.25,
    ):

        super().__init__()

        backbone = resnet18(weights=None)

        # Original ResNet-18 expects one RGB channel configuration
        # only after modification in Model 1.
        # Model 2 explicitly accepts two channels:
        # Channel 0 = CT
        # Channel 1 = pancreas mask.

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

        self.dropout = nn.Dropout(
            dropout_rate
        )

        self.feature_dim = FEATURE_DIM

    def forward(self, x):

        features = self.feature_extractor(x)

        features = torch.flatten(
            features,
            start_dim=1,
        )

        features = self.dropout(features)

        return features


# ============================================================
# GATED ATTENTION MIL
# ============================================================

class GatedAttentionMIL(nn.Module):

    def __init__(
        self,
        feature_dim=512,
        attention_dim=128,
    ):

        super().__init__()

        self.attention_tanh = nn.Linear(
            feature_dim,
            attention_dim,
        )

        self.attention_sigmoid = nn.Linear(
            feature_dim,
            attention_dim,
        )

        self.attention_score = nn.Linear(
            attention_dim,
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

        attention_weights = torch.softmax(
            scores,
            dim=0,
        )

        patient_representation = torch.sum(
            attention_weights.unsqueeze(-1)
            * features,
            dim=0,
        )

        return (
            patient_representation,
            attention_weights,
        )


# ============================================================
# COMPLETE MODEL 2
# ============================================================

class ResNet18AnatomicalAttentionMIL(nn.Module):

    def __init__(
        self,
        feature_dim=512,
        attention_dim=128,
        dropout_rate=0.25,
    ):

        super().__init__()

        self.encoder = ResNet18AnatomicalEncoder(
            dropout_rate=dropout_rate
        )

        self.attention = GatedAttentionMIL(
            feature_dim=feature_dim,
            attention_dim=attention_dim,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 1),
        )

    def forward(
        self,
        bag,
        chunk_size=1,
        return_attention=True,
    ):

        if bag.ndim != 4:

            raise ValueError(
                f"Expected 4D bag, received {bag.shape}"
            )

        if bag.shape[1] != INPUT_CHANNELS:

            raise ValueError(
                f"Expected 2 input channels, "
                f"received {bag.shape[1]}"
            )

        if bag.shape[2:] != (
            INPUT_HEIGHT,
            INPUT_WIDTH,
        ):

            raise ValueError(
                f"Unexpected image dimensions: {bag.shape}"
            )

        if bag.shape[0] < 1:
            raise ValueError("Empty patient bag.")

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

            chunk = bag[start:end]

            features = self.encoder(chunk)

            feature_chunks.append(features)

        slice_features = torch.cat(
            feature_chunks,
            dim=0,
        )

        patient_features, attention_weights = (
            self.attention(slice_features)
        )

        logit = self.classifier(
            patient_features.unsqueeze(0)
        ).squeeze(0).squeeze(-1)

        probability = torch.sigmoid(logit)

        if return_attention:

            return {
                "logit": logit,
                "probability": probability,
                "attention": attention_weights,
                "slice_features": slice_features,
            }

        return {
            "logit": logit,
            "probability": probability,
        }


# ============================================================
# DATA LOADING
# ============================================================

def load_anatomical_bag(patient_id):

    path = (
        ANATOMICAL_DIR
        / f"{patient_id}_anatomical_bag.npz"
    )

    if not path.is_file():

        raise FileNotFoundError(
            f"Anatomical bag missing: {path}"
        )

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        images = data["images"].astype(
            np.float32,
            copy=True,
        )

        stored_patient_id = str(
            data["patient_id"].item()
        )

    if stored_patient_id != patient_id:

        raise ValueError(
            f"Patient ID mismatch: {patient_id}"
        )

    if images.ndim != 4:

        raise ValueError(
            f"Invalid bag dimensions: {images.shape}"
        )

    if images.shape[1:] != (
        INPUT_CHANNELS,
        INPUT_HEIGHT,
        INPUT_WIDTH,
    ):

        raise ValueError(
            f"Invalid anatomical bag shape: {images.shape}"
        )

    if not np.isfinite(images).all():

        raise ValueError(
            f"Non-finite values in {patient_id}"
        )

    ct = images[:, 0]
    mask = images[:, 1]

    if ct.min() < 0 or ct.max() > 1:

        raise ValueError(
            f"CT intensity outside [0,1]: {patient_id}"
        )

    if not np.isin(
        np.unique(mask),
        [0.0, 1.0],
    ).all():

        raise ValueError(
            f"Mask is not binary: {patient_id}"
        )

    if mask.sum() <= 0:

        raise ValueError(
            f"Empty pancreas mask: {patient_id}"
        )

    return torch.from_numpy(images)


# ============================================================
# LOAD AND VALIDATE INDEX FILES
# ============================================================

print("=" * 72)
print("STEP 19B — MODEL 2 ARCHITECTURE")
print("=" * 72)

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
        "Expected exactly 122 primary patients."
    )

if patient_index["patient_id"].duplicated().any():

    raise ValueError(
        "Duplicate patient IDs in patient index."
    )

if len(fold_index) != 610:

    raise ValueError(
        "Expected 610 preserved fold assignments."
    )

if set(fold_index["fold"].unique()) != {
    1, 2, 3, 4, 5
}:

    raise ValueError(
        "Unexpected fold numbers."
    )

if not set(fold_index["role"].unique()).issubset({
    "train", "test"
}):

    raise ValueError(
        "Unexpected fold role."
    )

patient_ids = set(
    patient_index["patient_id"].astype(str)
)

fold_patient_ids = set(
    fold_index["patient_id"].astype(str)
)

if patient_ids != fold_patient_ids:

    raise ValueError(
        "Fold patient set does not match patient index."
    )

print("Primary patients:", len(patient_index))
print("Preserved fold rows:", len(fold_index))
print("Fold assignments: PASS")
print("Device:", DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# MODEL INITIALIZATION
# ============================================================

model = ResNet18AnatomicalAttentionMIL(
    feature_dim=FEATURE_DIM,
    attention_dim=ATTENTION_DIM,
    dropout_rate=DROPOUT_RATE,
).to(DEVICE)

model.eval()

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nModel initialized.")
print("Input channels:", INPUT_CHANNELS)
print("Feature dimension:", FEATURE_DIM)
print("Attention dimension:", ATTENTION_DIM)
print("Dropout:", DROPOUT_RATE)
print("Total parameters:", f"{total_parameters:,}")
print("Trainable parameters:", f"{trainable_parameters:,}")


# ============================================================
# SELECT POSITIVE AND NEGATIVE PATIENTS
# ============================================================

positive_rows = patient_index[
    patient_index["label"].astype(int) == 1
]

negative_rows = patient_index[
    patient_index["label"].astype(int) == 0
]

if positive_rows.empty or negative_rows.empty:

    raise ValueError(
        "Positive or negative patients unavailable."
    )

test_rows = [
    positive_rows.iloc[0],
    negative_rows.iloc[0],
]


# ============================================================
# FORWARD-PASS SMOKE TEST
# ============================================================

test_results = []

start_time = time.time()

for test_number, row in enumerate(
    test_rows,
    start=1,
):

    patient_id = str(row["patient_id"])
    label = int(row["label"])

    print("\n" + "-" * 72)

    print(
        f"TEST {test_number}: "
        f"{patient_id} | Label={label}"
    )

    print("-" * 72)

    bag = load_anatomical_bag(
        patient_id
    )

    print("Input bag shape:", tuple(bag.shape))

    bag = bag.to(DEVICE)

    with torch.inference_mode():

        output = model(
            bag,
            chunk_size=SLICE_CHUNK_SIZE,
            return_attention=True,
        )

    logit = float(
        output["logit"].cpu().item()
    )

    probability = float(
        output["probability"].cpu().item()
    )

    attention = (
        output["attention"].cpu().numpy()
    )

    features = output["slice_features"]

    attention_sum = float(
        attention.sum()
    )

    result = {
        "patient_id": patient_id,
        "label": label,
        "slice_count": int(bag.shape[0]),
        "input_shape": list(bag.shape),
        "feature_shape": list(features.shape),
        "logit": logit,
        "probability": probability,
        "attention_count": int(len(attention)),
        "attention_sum": attention_sum,
        "attention_min": float(attention.min()),
        "attention_max": float(attention.max()),
        "status": "PASS",
    }

    # --------------------------------------------------------
    # ASSERTIONS
    # --------------------------------------------------------

    assert bag.shape[1] == 2

    assert features.shape == (
        bag.shape[0],
        FEATURE_DIM,
    )

    assert len(attention) == bag.shape[0]

    assert np.isfinite(logit)

    assert np.isfinite(probability)

    assert 0.0 <= probability <= 1.0

    assert np.isfinite(attention).all()

    assert np.all(attention >= 0)

    assert np.isclose(
        attention_sum,
        1.0,
        atol=1e-5,
    )

    test_results.append(result)

    print("Feature shape:", tuple(features.shape))
    print("Attention weights:", len(attention))
    print("Attention sum:", attention_sum)
    print("Patient logit:", round(logit, 6))
    print("Probability:", round(probability, 6))
    print("Forward pass: PASS")

    del bag
    del output
    del features

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# SAVE INITIAL MODEL CHECKPOINT
# ============================================================

checkpoint_path = (
    OUTPUT_DIR
    / "model2_anatomical_attention_mil_initial.pt"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "architecture": (
            "ResNet18_Anatomical_GatedAttention_MIL"
        ),
        "input_channels": INPUT_CHANNELS,
        "channel_0": "CT",
        "channel_1": "Pancreas mask",
        "feature_dim": FEATURE_DIM,
        "attention_dim": ATTENTION_DIM,
        "dropout_rate": DROPOUT_RATE,
        "input_size": [
            INPUT_HEIGHT,
            INPUT_WIDTH,
        ],
        "chunk_size": SLICE_CHUNK_SIZE,
        "pretrained": False,
        "status": "INITIAL_UNTRAINED_MODEL",
    },
    checkpoint_path,
)


# ============================================================
# SAVE VALIDATION REPORT
# ============================================================

elapsed_seconds = time.time() - start_time

summary = {
    "step": "19B",
    "model": (
        "Pancreas Anatomical Context-Enhanced "
        "ResNet18 + Gated Attention MIL"
    ),
    "status": "PASS",
    "purpose": (
        "Architecture and forward-pass smoke test only"
    ),
    "device": str(DEVICE),
    "input_channels": INPUT_CHANNELS,
    "channel_0": "CT",
    "channel_1": "Pancreas mask",
    "input_size": [
        INPUT_HEIGHT,
        INPUT_WIDTH,
    ],
    "feature_dimension": FEATURE_DIM,
    "attention_dimension": ATTENTION_DIM,
    "dropout_rate": DROPOUT_RATE,
    "slice_chunk_size": SLICE_CHUNK_SIZE,
    "total_parameters": int(total_parameters),
    "trainable_parameters": int(trainable_parameters),
    "test_patients": test_results,
    "elapsed_seconds": round(
        elapsed_seconds,
        3,
    ),
    "checkpoint": str(
        checkpoint_path.resolve()
    ),
    "trained": False,
    "folds_modified": False,
    "model1_modified": False,
}

report_path = (
    OUTPUT_DIR
    / "step19b_model2_architecture_report.json"
)

with open(
    report_path,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=4,
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("STEP 19B FINAL SUMMARY")
print("=" * 72)

print("Model: Model 2 — Anatomical Attention MIL")
print("Device:", DEVICE)
print("Parameters:", f"{total_parameters:,}")
print("Input channels:", INPUT_CHANNELS)
print("Positive patient test: PASS")
print("Negative patient test: PASS")
print("Attention normalization: PASS")
print("Numerical stability: PASS")

print("\nCheckpoint:", checkpoint_path)
print("Report:", report_path)

print("\nIMPORTANT:")
print("The model is initialized but NOT trained.")
print("No performance metrics have been estimated.")
print("Original Model 1 files remain untouched.")
print("Preserved fold assignments remain untouched.")

print("\nSTEP 19B: PASS")
