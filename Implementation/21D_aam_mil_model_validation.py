# 21D_aam_mil_model_validation.py

from pathlib import Path
import json
import gc
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


ROOT = Path(__file__).resolve().parent

CONFIG_PATH = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21c_configuration" /
    "step21c_aam_mil_config.json"
)

OUT_DIR = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21d_model_validation"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUT_DIR / "step21d_validation_report.json"


if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        "Step 21C configuration not found. Run Step 21C first."
    )

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

FEATURE_DIM = CONFIG["encoder"]["feature_dim"]
CHUNK_SIZE = CONFIG["encoder"]["slice_chunk_size"]
MIL_HIDDEN = CONFIG["mil"]["hidden_dim"]
DROPOUT = CONFIG["classifier"]["dropout"]
NUM_CLASSES = CONFIG["classifier"]["num_classes"]


class AAMMIL(nn.Module):
    """
    Adaptive Attention Multi-Instance Learning.

    Input:
        images: [number_of_slices, 1, 224, 224]
        positions: [number_of_slices], normalized to [0, 1]

    Output:
        patient-level logits and probabilities,
        slice-level attention and spatial attention maps.
    """

    def __init__(self):
        super().__init__()

        # Lightweight 2D CNN encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, FEATURE_DIM, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(FEATURE_DIM),
            nn.ReLU(inplace=True)
        )

        # Learn spatial importance within each slice feature map
        self.spatial_attention = nn.Conv2d(
            FEATURE_DIM, 1, kernel_size=1
        )

        # Encode relative slice position
        self.position_encoder = nn.Sequential(
            nn.Linear(1, FEATURE_DIM // 2),
            nn.ReLU(inplace=True),
            nn.Linear(FEATURE_DIM // 2, FEATURE_DIM)
        )

        self.feature_norm = nn.LayerNorm(FEATURE_DIM)

        # Gated MIL attention
        self.attention_tanh = nn.Linear(
            FEATURE_DIM, MIL_HIDDEN
        )
        self.attention_sigmoid = nn.Linear(
            FEATURE_DIM, MIL_HIDDEN
        )
        self.attention_score = nn.Linear(
            MIL_HIDDEN, 1
        )

        # Patient-level classifier
        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(FEATURE_DIM, NUM_CLASSES)
        )

    def _encode_chunk(self, images):
        """
        Encode a chunk of slices and calculate spatial attention.
        """

        feature_map = self.encoder(images)

        batch, channels, height, width = feature_map.shape

        spatial_logits = self.spatial_attention(feature_map)
        spatial_logits = spatial_logits.reshape(batch, -1)

        spatial_weights = torch.softmax(
            spatial_logits, dim=1
        )

        flattened_features = feature_map.reshape(
            batch, channels, -1
        )

        pooled_features = torch.sum(
            flattened_features *
            spatial_weights.unsqueeze(1),
            dim=2
        )

        spatial_map = spatial_weights.reshape(
            batch, 1, height, width
        )

        return pooled_features, spatial_map

    def forward(self, images, positions=None):
        if images.ndim != 4:
            raise ValueError(
                f"Expected [N,1,H,W], received {tuple(images.shape)}"
            )

        if images.shape[1:] != (1, 224, 224):
            raise ValueError(
                f"Expected [N,1,224,224], got {tuple(images.shape)}"
            )

        num_slices = images.shape[0]

        if num_slices < 1:
            raise ValueError("Patient bag cannot be empty.")

        if positions is None:
            positions = torch.linspace(
                0.0, 1.0,
                steps=num_slices,
                device=images.device,
                dtype=images.dtype
            )

        if positions.ndim != 1 or positions.shape[0] != num_slices:
            raise ValueError(
                "positions must have shape [number_of_slices]"
            )

        positions = positions.to(
            device=images.device,
            dtype=images.dtype
        ).clamp(0.0, 1.0)

        # Chunked slice encoding
        feature_chunks = []
        spatial_chunks = []

        for start in range(0, num_slices, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, num_slices)
            image_chunk = images[start:end]

            if self.training and torch.is_grad_enabled():
                pooled, spatial_map = checkpoint(
                    self._encode_chunk,
                    image_chunk,
                    use_reentrant=False
                )
            else:
                pooled, spatial_map = self._encode_chunk(
                    image_chunk
                )

            feature_chunks.append(pooled)
            spatial_chunks.append(spatial_map)

        slice_features = torch.cat(feature_chunks, dim=0)
        spatial_attention_maps = torch.cat(
            spatial_chunks, dim=0
        )

        # Add normalized slice-position information
        position_features = self.position_encoder(
            positions.unsqueeze(1)
        )

        slice_features = self.feature_norm(
            slice_features + position_features
        )

        # Gated attention over slices
        gated_features = (
            torch.tanh(self.attention_tanh(slice_features))
            *
            torch.sigmoid(self.attention_sigmoid(slice_features))
        )

        attention_logits = self.attention_score(
            gated_features
        ).squeeze(-1)

        slice_attention = torch.softmax(
            attention_logits, dim=0
        )

        # Aggregate slices into one patient representation
        patient_features = torch.sum(
            slice_features * slice_attention.unsqueeze(1),
            dim=0
        )

        logits = self.classifier(
            patient_features.unsqueeze(0)
        )

        probabilities = torch.softmax(logits, dim=1)

        return {
            "logits": logits,
            "probabilities": probabilities,
            "slice_attention": slice_attention,
            "spatial_attention": spatial_attention_maps
        }


def check(condition, description, checks):
    checks.append({
        "test": description,
        "status": "PASS" if condition else "FAIL"
    })

    print(
        f"[{'PASS' if condition else 'FAIL'}] {description}"
    )

    if not condition:
        raise RuntimeError(
            f"Validation failed: {description}"
        )


def main():
    checks = []

    print("=" * 68)
    print("STEP 21D - AAM-MIL MODEL VALIDATION")
    print("=" * 68)

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.empty_cache()

    model = AAMMIL().to(device)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print("Device:", device)
    print("Model parameters:", f"{parameter_count:,}")
    print("Slice chunk size:", CHUNK_SIZE)

    check(
        parameter_count > 0,
        "Model initialization",
        checks
    )

    check(
        model.classifier[-1].out_features == 2,
        "Two-class classifier configuration",
        checks
    )

    # ---------------------------------------------------------
    # TEST 1: Variable-length bags
    # ---------------------------------------------------------
    model.eval()

    for bag_size in (3, 7):
        images = torch.rand(
            bag_size, 1, 224, 224,
            device=device
        )

        positions = torch.linspace(
            0, 1, bag_size, device=device
        )

        with torch.no_grad():
            output = model(images, positions)

        check(
            tuple(output["logits"].shape) == (1, 2),
            f"Variable bag length ({bag_size} slices)",
            checks
        )

        check(
            tuple(output["probabilities"].shape) == (1, 2),
            f"Probability output shape ({bag_size} slices)",
            checks
        )

        check(
            torch.isfinite(output["probabilities"]).all().item(),
            f"Finite probabilities ({bag_size} slices)",
            checks
        )

        probability_sum = output["probabilities"].sum().item()

        check(
            abs(probability_sum - 1.0) < 1e-5,
            f"Probability sum equals 1 ({bag_size} slices)",
            checks
        )

        attention_sum = output["slice_attention"].sum().item()

        check(
            abs(attention_sum - 1.0) < 1e-5,
            f"Slice attention sums to 1 ({bag_size} slices)",
            checks
        )

        spatial_sums = output["spatial_attention"].sum(
            dim=(1, 2, 3)
        )

        check(
            torch.allclose(
                spatial_sums,
                torch.ones_like(spatial_sums),
                atol=1e-5
            ),
            f"Spatial attention sums to 1 ({bag_size} slices)",
            checks
        )

        del images, positions, output
        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # TEST 2: Gradient propagation
    # ---------------------------------------------------------
    model.train()
    model.zero_grad(set_to_none=True)

    train_images = torch.rand(
        4, 1, 224, 224,
        device=device
    )

    train_positions = torch.linspace(
        0, 1, 4, device=device
    )

    train_output = model(
        train_images,
        train_positions
    )

    target = torch.tensor([1], device=device)

    loss = F.cross_entropy(
        train_output["logits"],
        target
    )

    loss.backward()

    gradients_exist = any(
        p.grad is not None and
        torch.isfinite(p.grad).all().item() and
        p.grad.abs().sum().item() > 0
        for p in model.parameters()
        if p.requires_grad
    )

    check(
        gradients_exist,
        "Gradient propagation through model",
        checks
    )

    check(
        torch.isfinite(loss).item(),
        "Finite training loss",
        checks
    )

    del train_images, train_positions, train_output, loss
    model.zero_grad(set_to_none=True)
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # TEST 3: Position input validation
    # ---------------------------------------------------------
    model.eval()

    test_images = torch.rand(
        3, 1, 224, 224,
        device=device
    )

    invalid_position_rejected = False

    try:
        model(
            test_images,
            torch.tensor([0.0, 0.5], device=device)
        )
    except ValueError:
        invalid_position_rejected = True

    check(
        invalid_position_rejected,
        "Invalid position-vector rejection",
        checks
    )

    del test_images
    gc.collect()

    if device.type == "cuda":
        peak_memory_mb = (
            torch.cuda.max_memory_allocated() /
            (1024 ** 2)
        )
    else:
        peak_memory_mb = None

    failed = [
        item for item in checks
        if item["status"] != "PASS"
    ]

    report = {
        "step": "21D",
        "model": "AAM-MIL",
        "status": "COMPLETED" if not failed else "FAILED",
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda" else None
        ),
        "parameter_count": int(parameter_count),
        "slice_chunk_size": int(CHUNK_SIZE),
        "peak_gpu_memory_mb": (
            float(peak_memory_mb)
            if peak_memory_mb is not None else None
        ),
        "total_tests": len(checks),
        "passed_tests": sum(
            item["status"] == "PASS" for item in checks
        ),
        "failed_tests": len(failed),
        "checks": checks
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 68)
    print("STEP 21D SUMMARY")
    print("=" * 68)
    print(json.dumps(report, indent=4))
    print("\nREPORT:", REPORT_PATH)

    if failed:
        raise RuntimeError(
            "One or more Step 21D validation tests failed."
        )

    print("\nSTEP 21D COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()