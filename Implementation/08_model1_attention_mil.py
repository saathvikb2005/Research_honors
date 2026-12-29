
from pathlib import Path
import json
import time
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision.models import resnet18


# ============================================================
# STEP 08: RESNET-18 + ATTENTION MIL
# ARCHITECTURE AND FORWARD-PASS SMOKE TEST
# ============================================================

PROJECT_ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INDEX_DIR = (
    PROJECT_ROOT
    / "results"
    / "model_development"
    / "step07_dataset_index"
)

PATIENT_INDEX_PATH = INDEX_DIR / "patient_dataset_index.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "model_development"
    / "step08_model1_attention_mil"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Small slice chunks to reduce GPU memory usage.
SLICE_CHUNK_SIZE = 4

# Architecture settings.
FEATURE_DIM = 512
ATTENTION_DIM = 128
DROPOUT_RATE = 0.25

RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MODEL DEFINITION
# ============================================================

class ResNet18SliceEncoder(nn.Module):
    """
    Extracts a 512-dimensional feature vector
    from each single-channel CT slice.
    """

    def __init__(self, dropout_rate=0.25):
        super().__init__()

        backbone = resnet18(weights=None)

        # Convert RGB first convolution to grayscale.
        backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        # Remove the original ImageNet classifier.
        self.feature_extractor = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        self.dropout = nn.Dropout(dropout_rate)

        self.feature_dim = 512

    def forward(self, x):

        features = self.feature_extractor(x)

        features = torch.flatten(features, start_dim=1)

        features = self.dropout(features)

        return features


class GatedAttentionMIL(nn.Module):
    """
    Gated attention mechanism.

    Learns an attention score for each slice
    and generates one patient-level representation.
    """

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

        # features: [number_of_slices, feature_dim]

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
            attention_weights.unsqueeze(-1) * features,
            dim=0,
        )

        return patient_representation, attention_weights


class ResNet18AttentionMIL(nn.Module):
    """
    Patient-level ResNet-18 + Gated Attention MIL.

    Input:
        [N, 1, 224, 224]

    Output:
        One patient-level logit.
        One attention weight per slice.
    """

    def __init__(
        self,
        feature_dim=512,
        attention_dim=128,
        dropout_rate=0.25,
    ):
        super().__init__()

        self.encoder = ResNet18SliceEncoder(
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
        chunk_size=4,
        return_attention=True,
    ):
        """
        Encodes slices in chunks.

        The complete feature set is retained for
        attention aggregation. This smoke-test
        forward pass is intended for inference.
        """

        if bag.ndim != 4:
            raise ValueError(
                f"Expected [N,1,H,W], got {tuple(bag.shape)}"
            )

        if bag.shape[1] != 1:
            raise ValueError("Expected one CT input channel.")

        if bag.shape[0] == 0:
            raise ValueError("Patient bag is empty.")

        feature_chunks = []

        for start in range(0, bag.shape[0], chunk_size):

            end = min(
                start + chunk_size,
                bag.shape[0],
            )

            slice_chunk = bag[start:end]

            chunk_features = self.encoder(
                slice_chunk
            )

            feature_chunks.append(chunk_features)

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
# LOAD PATIENT INDEX
# ============================================================

print("=" * 72)
print("STEP 08: RESNET-18 + ATTENTION MIL")
print("=" * 72)

if not PATIENT_INDEX_PATH.exists():
    raise FileNotFoundError(
        f"Patient index not found: {PATIENT_INDEX_PATH}"
    )

patient_index = pd.read_csv(
    PATIENT_INDEX_PATH
)

required_columns = {
    "patient_id",
    "label",
    "bag_path",
    "bag_key",
    "slice_count",
}

missing_columns = (
    required_columns - set(patient_index.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing index columns: {sorted(missing_columns)}"
    )

if len(patient_index) != 122:
    raise ValueError(
        f"Expected 122 patients, found {len(patient_index)}"
    )

if patient_index["patient_id"].nunique() != 122:
    raise ValueError("Duplicate patient IDs in index.")

if set(patient_index["label"].astype(int).unique()) != {0, 1}:
    raise ValueError("Expected binary labels 0 and 1.")

print("\nPatient index loaded:", len(patient_index))
print("Label counts:")
print(patient_index["label"].value_counts().sort_index())

print("\nDevice:", DEVICE)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2,
        ),
        "GB",
    )


# ============================================================
# LOAD ONE PATIENT BAG
# ============================================================

def load_patient_bag(row):

    bag_path = Path(row["bag_path"])

    if not bag_path.exists():
        raise FileNotFoundError(bag_path)

    with np.load(
        bag_path,
        allow_pickle=False,
    ) as data:

        bag_key = str(row["bag_key"])

        if bag_key not in data.files:
            raise KeyError(
                f"Bag key {bag_key} not found in {bag_path.name}. "
                f"Available keys: {data.files}"
            )

        bag_array = data[bag_key].astype(
            np.float32,
            copy=True,
        )

    expected_slices = int(row["slice_count"])

    if bag_array.shape != (
        expected_slices,
        1,
        224,
        224,
    ):
        raise ValueError(
            f"Unexpected bag shape for {row['patient_id']}: "
            f"{bag_array.shape}"
        )

    if not np.isfinite(bag_array).all():
        raise ValueError(
            f"Non-finite values in {row['patient_id']}"
        )

    if bag_array.min() < -1e-5 or bag_array.max() > 1.00001:
        raise ValueError(
            f"Unexpected intensity range in {row['patient_id']}"
        )

    return torch.from_numpy(bag_array)


# ============================================================
# INITIALIZE MODEL
# ============================================================

model = ResNet18AttentionMIL(
    feature_dim=FEATURE_DIM,
    attention_dim=ATTENTION_DIM,
    dropout_rate=DROPOUT_RATE,
)

model = model.to(DEVICE)

# Smoke test only: inference mode.
model.eval()

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nModel initialized.")
print("Total parameters:", f"{total_parameters:,}")
print("Trainable parameters:", f"{trainable_parameters:,}")


# ============================================================
# SELECT ONE POSITIVE AND ONE NEGATIVE PATIENT
# ============================================================

positive_rows = patient_index[
    patient_index["label"].astype(int) == 1
]

negative_rows = patient_index[
    patient_index["label"].astype(int) == 0
]

if positive_rows.empty or negative_rows.empty:
    raise ValueError("Positive or negative cohort is empty.")

test_rows = [
    positive_rows.iloc[0],
    negative_rows.iloc[0],
]


# ============================================================
# FORWARD-PASS SMOKE TEST
# ============================================================

test_results = []

start_time = time.time()

for test_number, row in enumerate(test_rows, start=1):

    patient_id = str(row["patient_id"])
    label = int(row["label"])

    print("\n" + "-" * 72)
    print(
        f"TEST {test_number}: {patient_id} | Label={label}"
    )
    print("-" * 72)

    bag = load_patient_bag(row)

    print("Input bag shape:", tuple(bag.shape))

    bag = bag.to(DEVICE)

    with torch.inference_mode():

        output = model(
            bag,
            chunk_size=SLICE_CHUNK_SIZE,
            return_attention=True,
        )

    logit = float(output["logit"].cpu().item())

    probability = float(
        output["probability"].cpu().item()
    )

    attention = output["attention"].cpu().numpy()

    features = output["slice_features"]

    attention_sum = float(attention.sum())

    result = {
        "patient_id": patient_id,
        "label": label,
        "slice_count": int(bag.shape[0]),
        "feature_shape": list(features.shape),
        "logit": logit,
        "probability": probability,
        "attention_count": int(len(attention)),
        "attention_sum": attention_sum,
        "attention_min": float(attention.min()),
        "attention_max": float(attention.max()),
        "status": "PASS",
    }

    # Validate output dimensions and numerical stability.
    assert features.shape == (
        bag.shape[0],
        FEATURE_DIM,
    )

    assert len(attention) == bag.shape[0]

    assert np.isfinite(logit)
    assert np.isfinite(probability)

    assert 0.0 <= probability <= 1.0

    assert np.isfinite(attention).all()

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
    print("PDAC probability:", round(probability, 6))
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
    / "model1_resnet18_attention_mil_initial.pt"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "architecture": "ResNet18_GatedAttention_MIL",
        "feature_dim": FEATURE_DIM,
        "attention_dim": ATTENTION_DIM,
        "dropout_rate": DROPOUT_RATE,
        "input_channels": 1,
        "input_size": [224, 224],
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
    "step": "08",
    "model": "ResNet18 + Gated Attention MIL",
    "status": "PASS",
    "purpose": "Architecture and forward-pass smoke test only",
    "device": str(DEVICE),
    "slice_chunk_size": SLICE_CHUNK_SIZE,
    "feature_dimension": FEATURE_DIM,
    "attention_dimension": ATTENTION_DIM,
    "dropout_rate": DROPOUT_RATE,
    "total_parameters": int(total_parameters),
    "trainable_parameters": int(trainable_parameters),
    "test_patients": test_results,
    "elapsed_seconds": round(elapsed_seconds, 3),
    "checkpoint": str(checkpoint_path.resolve()),
    "trained": False,
}

report_path = (
    OUTPUT_DIR
    / "step08_model1_smoke_test_report.json"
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
print("STEP 08 FINAL SUMMARY")
print("=" * 72)

print("Model: ResNet-18 + Gated Attention MIL")
print("Device:", DEVICE)
print("Parameters:", f"{total_parameters:,}")
print("Positive patient test: PASS")
print("Negative patient test: PASS")
print("Attention normalization: PASS")
print("Numerical stability: PASS")
print("Checkpoint saved:", checkpoint_path)
print("Validation report:", report_path)

print("\nIMPORTANT:")
print("The model is initialized but NOT trained.")
print("No performance metrics have been estimated.")
print("\nSTEP 08: PASS")
