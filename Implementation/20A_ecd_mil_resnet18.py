
from pathlib import Path
import json
import math
import random
import gc
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


# ============================================================
# STEP 20A
# ECD-MIL: RESNET-18 ARCHITECTURE IMPLEMENTATION
#
# Architecture:
#   Single-channel CT
#       -> ResNet-18
#       -> Gated Attention
#       -> Slice Evidence Head
#       -> Patient Evidence Aggregation
#       -> Dirichlet Prediction
#       -> Insufficiency + Directional Conflict
#
# This script performs architecture smoke tests only.
# No research dataset is loaded.
# No existing checkpoints are modified.
# ============================================================


# ============================================================
# 1. CONFIGURATION
# ============================================================

SCRIPT_NAME = "20A_ecd_mil_resnet18"

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20a_ecd_mil_architecture"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

IMAGE_SIZE = 224
INPUT_CHANNELS = 1

FEATURE_DIM = 512
ATTENTION_DIM = 128

DROPOUT = 0.25

KAPPA = 1.0
KL_WEIGHT = 0.1

# Small chunk size for the 2 GB MX570 GPU.
ENCODER_CHUNK_SIZE = 1

# Keep smoke tests deliberately small.
INFERENCE_BAG_LENGTHS = [1, 2, 4]
TRAINING_BAG_LENGTH = 2

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. DEVICE AND MEMORY UTILITIES
# ============================================================

def get_device_information():

    info = {
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "total_gpu_memory_gb": None,
    }

    if torch.cuda.is_available():

        properties = torch.cuda.get_device_properties(0)

        info["gpu_name"] = properties.name

        info["total_gpu_memory_gb"] = round(
            properties.total_memory / (1024 ** 3),
            3,
        )

    return info


def get_gpu_memory():

    if not torch.cuda.is_available():
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
        }

    return {
        "allocated_mb": round(
            torch.cuda.memory_allocated() / (1024 ** 2),
            2,
        ),
        "reserved_mb": round(
            torch.cuda.memory_reserved() / (1024 ** 2),
            2,
        ),
        "peak_allocated_mb": round(
            torch.cuda.max_memory_allocated() / (1024 ** 2),
            2,
        ),
    }


def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 3. ECD-MIL RESNET-18 ARCHITECTURE
# ============================================================

class ECDMILResNet18(nn.Module):

    """
    Evidence-Conflict Decomposition Multiple Instance Learning.

    Input:
        CT bag: [N, 1, 224, 224]

    Output:
        Patient-level:
            probability
            Dirichlet alpha
            positive evidence
            negative evidence
            total evidence
            insufficiency
            directional conflict

        Slice-level:
            attention
            evidence
            directional distributions
    """

    def __init__(
        self,
        feature_dim=FEATURE_DIM,
        attention_dim=ATTENTION_DIM,
        dropout=DROPOUT,
        kappa=KAPPA,
        encoder_chunk_size=ENCODER_CHUNK_SIZE,
    ):

        super().__init__()

        self.feature_dim = feature_dim
        self.kappa = float(kappa)
        self.encoder_chunk_size = int(encoder_chunk_size)

        # ----------------------------------------------------
        # ResNet-18 backbone
        # ----------------------------------------------------

        backbone = resnet18(weights=None)

        # Replace the RGB convolution with a single-channel
        # convolution for CT input.
        original_conv = backbone.conv1

        backbone.conv1 = nn.Conv2d(
            in_channels=INPUT_CHANNELS,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )

        # Remove the classification layer.
        self.encoder = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        # ----------------------------------------------------
        # Gated attention
        # ----------------------------------------------------

        self.attention_v = nn.Linear(
            feature_dim,
            attention_dim,
        )

        self.attention_u = nn.Linear(
            feature_dim,
            attention_dim,
        )

        self.attention_w = nn.Linear(
            attention_dim,
            1,
        )

        # ----------------------------------------------------
        # Slice-level evidence head
        # ----------------------------------------------------

        self.evidence_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    # --------------------------------------------------------
    # Encode images in chunks
    # --------------------------------------------------------

    def encode_slices(self, ct_bag):

        if ct_bag.ndim != 4:
            raise ValueError(
                "Expected CT bag shape [N, 1, 224, 224]."
            )

        if ct_bag.shape[0] < 1:
            raise ValueError("Empty patient bag is not allowed.")

        if ct_bag.shape[1] != INPUT_CHANNELS:
            raise ValueError("Expected exactly one input channel.")

        if tuple(ct_bag.shape[-2:]) != (
            IMAGE_SIZE,
            IMAGE_SIZE,
        ):
            raise ValueError(
                "Expected image dimensions 224 x 224."
            )

        if not torch.isfinite(ct_bag).all():
            raise ValueError("CT input contains non-finite values.")

        feature_chunks = []

        for start in range(
            0,
            ct_bag.shape[0],
            self.encoder_chunk_size,
        ):

            end = min(
                start + self.encoder_chunk_size,
                ct_bag.shape[0],
            )

            image_chunk = ct_bag[start:end]

            encoded = self.encoder(image_chunk)

            encoded = encoded.flatten(start_dim=1)

            feature_chunks.append(encoded)

        features = torch.cat(
            feature_chunks,
            dim=0,
        )

        return features

    # --------------------------------------------------------
    # Gated attention
    # --------------------------------------------------------

    def calculate_attention(self, features):

        gated_features = (
            torch.tanh(self.attention_v(features))
            *
            torch.sigmoid(self.attention_u(features))
        )

        logits = self.attention_w(
            gated_features
        ).squeeze(-1)

        attention = torch.softmax(
            logits,
            dim=0,
        )

        return attention

    # --------------------------------------------------------
    # Directional conflict
    # --------------------------------------------------------

    def calculate_directional_conflict(
        self,
        attention,
        evidence_positive,
        evidence_negative,
    ):

        eps = torch.finfo(attention.dtype).eps

        slice_evidence = (
            evidence_positive + evidence_negative
        )

        total_evidence = torch.sum(
            attention * slice_evidence
        )

        # Directional slice distributions.
        q_positive = torch.where(
            slice_evidence > 0,
            evidence_positive
            / slice_evidence.clamp_min(eps),
            torch.full_like(slice_evidence, 0.5),
        )

        q_negative = 1.0 - q_positive

        q = torch.stack(
            [q_positive, q_negative],
            dim=1,
        )

        # Evidence-aware slice weights.
        weighted_evidence = (
            attention * slice_evidence
        )

        r = (
            weighted_evidence
            / total_evidence.clamp_min(eps)
        )

        # Mean directional distribution.
        q_bar = torch.sum(
            r.unsqueeze(1) * q,
            dim=0,
        )

        # Weighted Jensen-Shannon divergence.
        kl_terms = torch.sum(
            q
            * (
                torch.log(q.clamp_min(eps))
                -
                torch.log(q_bar.clamp_min(eps)).unsqueeze(0)
            ),
            dim=1,
        )

        raw_jsd = torch.sum(
            r * kl_terms
        )

        raw_jsd = raw_jsd.clamp(
            min=0.0,
            max=math.log(2.0),
        )

        # Evidence gate.
        gate = (
            total_evidence
            / (total_evidence + self.kappa)
        )

        conflict = (
            gate * raw_jsd / math.log(2.0)
        )

        return {
            "slice_directions": q,
            "evidence_weights": r,
            "raw_jsd": raw_jsd,
            "conflict_gate": gate,
            "conflict": conflict,
        }

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    def forward(self, ct_bag):

        # 1. Slice feature extraction.
        features = self.encode_slices(ct_bag)

        # 2. Attention.
        attention = self.calculate_attention(features)

        # 3. Slice-level evidence.
        evidence = F.softplus(
            self.evidence_head(features)
        )

        evidence_positive = evidence[:, 0]
        evidence_negative = evidence[:, 1]

        # 4. Patient-level evidence aggregation.
        patient_positive = torch.sum(
            attention * evidence_positive
        )

        patient_negative = torch.sum(
            attention * evidence_negative
        )

        total_evidence = (
            patient_positive + patient_negative
        )

        # 5. Dirichlet parameters.
        alpha = torch.stack([
            1.0 + patient_negative,
            1.0 + patient_positive,
        ])

        alpha_sum = alpha.sum()

        probability = alpha / alpha_sum

        # 6. Evidence insufficiency.
        insufficiency = (
            2.0 / (2.0 + total_evidence)
        )

        # 7. Directional conflict.
        conflict_results = (
            self.calculate_directional_conflict(
                attention,
                evidence_positive,
                evidence_negative,
            )
        )

        return {
            "probability": probability,
            "alpha": alpha,
            "alpha_sum": alpha_sum,

            "positive_evidence": patient_positive,
            "negative_evidence": patient_negative,
            "total_evidence": total_evidence,

            "insufficiency": insufficiency,

            "attention": attention,
            "slice_evidence": evidence,

            "features": features,

            "slice_directions": (
                conflict_results["slice_directions"]
            ),

            "evidence_weights": (
                conflict_results["evidence_weights"]
            ),

            "raw_jsd": conflict_results["raw_jsd"],
            "conflict_gate": (
                conflict_results["conflict_gate"]
            ),
            "conflict": conflict_results["conflict"],
        }


# ============================================================
# 4. EVIDENTIAL LOSS
# ============================================================

def dirichlet_kl_to_uniform(alpha):

    alpha = alpha.clamp_min(1e-8)

    alpha_sum = alpha.sum(
        dim=-1,
        keepdim=True,
    )

    classes = alpha.shape[-1]

    class_tensor = torch.tensor(
        float(classes),
        dtype=alpha.dtype,
        device=alpha.device,
    )

    log_normalizer = (
        torch.lgamma(alpha_sum)
        - torch.lgamma(alpha).sum(
            dim=-1,
            keepdim=True,
        )
        - torch.lgamma(class_tensor)
    )

    uniform_log_normalizer = (
        -torch.lgamma(class_tensor)
    )

    digamma_difference = (
        torch.digamma(alpha)
        - torch.digamma(alpha_sum)
    )

    kl = (
        log_normalizer
        - uniform_log_normalizer
        +
        (
            (alpha - 1.0)
            * digamma_difference
        ).sum(
            dim=-1,
            keepdim=True,
        )
    )

    return kl.squeeze(-1)


def evidential_loss(
    alpha,
    label,
    kl_weight=KL_WEIGHT,
):

    alpha = alpha.unsqueeze(0)

    label = torch.tensor(
        [int(label)],
        dtype=torch.long,
        device=alpha.device,
    )

    target = F.one_hot(
        label,
        num_classes=2,
    ).to(dtype=alpha.dtype)

    alpha_sum = alpha.sum(
        dim=-1,
        keepdim=True,
    )

    # Expected categorical cross-entropy.
    expected_ce = (
        target
        * (
            torch.digamma(alpha_sum)
            - torch.digamma(alpha)
        )
    ).sum(dim=-1)

    # KL regularization with incorrect-class evidence removed.
    adjusted_alpha = (
        target + (1.0 - target) * alpha
    )

    kl = dirichlet_kl_to_uniform(
        adjusted_alpha
    )

    total = (
        expected_ce.mean()
        + kl_weight * kl.mean()
    )

    return {
        "total": total,
        "expected_ce": expected_ce.mean(),
        "kl": kl.mean(),
    }


# ============================================================
# 5. TEST UTILITIES
# ============================================================

TEST_RESULTS = []


def record(name, passed, detail=""):

    passed = bool(passed)

    TEST_RESULTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
        "detail": str(detail),
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | {name}"
        + (f" | {detail}" if detail else "")
    )


def finite_tensor(tensor):

    return bool(
        torch.isfinite(tensor).all().item()
    )


def output_is_valid(output, n):

    probability = output["probability"]

    return (
        probability.shape == (2,)
        and output["attention"].shape == (n,)
        and output["slice_evidence"].shape == (n, 2)

        and torch.all(
            output["slice_evidence"] >= 0
        ).item()

        and torch.all(
            output["alpha"] >= 1.0
        ).item()

        and abs(
            probability.sum().item() - 1.0
        ) < 1e-5

        and abs(
            output["attention"].sum().item() - 1.0
        ) < 1e-5

        and 0.0 <= output["insufficiency"].item() <= 1.0

        and 0.0 <= output["conflict"].item() <= 1.0

        and all(
            finite_tensor(value)
            for value in [
                output["probability"],
                output["alpha"],
                output["attention"],
                output["slice_evidence"],
                output["insufficiency"],
                output["conflict"],
            ]
        )
    )


# ============================================================
# 6. MAIN ARCHITECTURE TEST
# ============================================================

def main():

    print("\nSTEP 20A: ECD-MIL RESNET-18 ARCHITECTURE")
    print("=" * 76)

    device_info = get_device_information()

    print(f"PyTorch version : {torch.__version__}")
    print(f"Device          : {device_info['device']}")
    print(f"CUDA available  : {device_info['cuda_available']}")
    print(f"GPU             : {device_info['gpu_name']}")
    print(
        f"GPU memory      : "
        f"{device_info['total_gpu_memory_gb']} GB"
    )

    # --------------------------------------------------------
    # Model construction
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("TEST 1: MODEL INITIALIZATION")
    print("=" * 76)

    model = ECDMILResNet18(
        encoder_chunk_size=ENCODER_CHUNK_SIZE
    ).to(DEVICE)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Total parameters     : {parameter_count:,}")
    print(f"Trainable parameters : {trainable_parameters:,}")

    record(
        "model_initialization",
        parameter_count > 0,
    )

    record(
        "single_channel_encoder",
        model.encoder[0].in_channels == 1,
        f"input_channels={model.encoder[0].in_channels}",
    )

    record(
        "resnet18_feature_dimension",
        model.feature_dim == 512,
        f"feature_dimension={model.feature_dim}",
    )

    # --------------------------------------------------------
    # Forward tests
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("TEST 2: SYNTHETIC CT BAG FORWARD PASSES")
    print("=" * 76)

    model.eval()

    inference_results = []

    for n in INFERENCE_BAG_LENGTHS:

        clear_memory()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        ct_bag = torch.rand(
            n,
            INPUT_CHANNELS,
            IMAGE_SIZE,
            IMAGE_SIZE,
            device=DEVICE,
        )

        try:

            with torch.inference_mode():

                output = model(ct_bag)

            valid = output_is_valid(output, n)

            record(
                f"forward_bag_length_{n}",
                valid,
                (
                    f"probability={output['probability'].tolist()}, "
                    f"insufficiency="
                    f"{output['insufficiency'].item():.6f}, "
                    f"conflict={output['conflict'].item():.6f}"
                ),
            )

            memory = get_gpu_memory()

            inference_results.append({
                "bag_length": n,
                "valid": valid,
                "probability": (
                    output["probability"].tolist()
                ),
                "insufficiency": (
                    output["insufficiency"].item()
                ),
                "conflict": (
                    output["conflict"].item()
                ),
                "gpu_memory": memory,
            })

            print(f"GPU memory: {memory}")

        except RuntimeError as error:

            record(
                f"forward_bag_length_{n}",
                False,
                str(error),
            )

            if "out of memory" in str(error).lower():
                clear_memory()

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

        finally:

            del ct_bag

            if "output" in locals():
                del output

            clear_memory()

    # --------------------------------------------------------
    # Training-mode backward test
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("TEST 3: TRAINING-MODE FORWARD AND BACKWARD")
    print("=" * 76)

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    clear_memory()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:

        ct_bag = torch.rand(
            TRAINING_BAG_LENGTH,
            INPUT_CHANNELS,
            IMAGE_SIZE,
            IMAGE_SIZE,
            device=DEVICE,
        )

        # Synthetic positive patient label.
        label = 1

        optimizer.zero_grad(set_to_none=True)

        output = model(ct_bag)

        loss_output = evidential_loss(
            output["alpha"],
            label,
            kl_weight=KL_WEIGHT,
        )

        record(
            "training_forward_valid",
            output_is_valid(
                output,
                TRAINING_BAG_LENGTH,
            ),
        )

        record(
            "evidential_loss_finite",
            finite_tensor(loss_output["total"]),
            (
                f"total_loss="
                f"{loss_output['total'].item():.6f}, "
                f"CE={loss_output['expected_ce'].item():.6f}, "
                f"KL={loss_output['kl'].item():.6f}"
            ),
        )

        before = (
            model.evidence_head[-1].weight
            .detach()
            .clone()
        )

        loss_output["total"].backward()

        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]

        gradients_finite = all(
            finite_tensor(gradient)
            for gradient in gradients
        )

        gradient_norm = sum(
            gradient.norm().item()
            for gradient in gradients
        )

        record(
            "backward_gradients_finite",
            gradients_finite,
        )

        record(
            "backward_gradients_nonzero",
            gradient_norm > 0,
            f"gradient_norm={gradient_norm:.8e}",
        )

        # Clip gradients for numerical safety.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        after = (
            model.evidence_head[-1].weight
            .detach()
        )

        update_norm = torch.norm(
            after - before
        ).item()

        record(
            "optimizer_parameter_update",
            (
                math.isfinite(update_norm)
                and update_norm > 0
            ),
            f"update_norm={update_norm:.8e}",
        )

        training_memory = get_gpu_memory()

        print(f"Training GPU memory: {training_memory}")

        del ct_bag
        del output
        del loss_output

    except RuntimeError as error:

        record(
            "training_forward_backward",
            False,
            str(error),
        )

        if "out of memory" in str(error).lower():
            clear_memory()

    finally:

        optimizer.zero_grad(set_to_none=True)

        model.eval()

        clear_memory()

    # --------------------------------------------------------
    # Checkpoint save
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("TEST 4: INITIAL CHECKPOINT SAVE AND RELOAD")
    print("=" * 76)

    checkpoint_path = (
        OUTPUT_DIR
        / "ecd_mil_resnet18_architecture_initial.pt"
    )

    checkpoint = {
        "step": "20A",
        "architecture": "ECD-MIL-ResNet18",
        "model_state_dict": model.state_dict(),
        "configuration": {
            "input_channels": INPUT_CHANNELS,
            "image_size": IMAGE_SIZE,
            "feature_dim": FEATURE_DIM,
            "attention_dim": ATTENTION_DIM,
            "dropout": DROPOUT,
            "kappa": KAPPA,
            "kl_weight": KL_WEIGHT,
            "encoder_chunk_size": ENCODER_CHUNK_SIZE,
            "weights": None,
            "seed": SEED,
        },
        "parameter_count": parameter_count,
        "device_used": str(DEVICE),
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    record(
        "checkpoint_saved",
        checkpoint_path.exists(),
        str(checkpoint_path),
    )

    try:

        # Load only the model weights for a fresh model.
        reloaded_model = ECDMILResNet18(
            encoder_chunk_size=ENCODER_CHUNK_SIZE
        ).to(DEVICE)

        loaded_checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False,
        )

        reloaded_model.load_state_dict(
            loaded_checkpoint["model_state_dict"]
        )

        reloaded_model.eval()

        # Compare inference outputs.
        test_bag = torch.rand(
            1,
            INPUT_CHANNELS,
            IMAGE_SIZE,
            IMAGE_SIZE,
            device=DEVICE,
        )

        with torch.inference_mode():

            original_output = model(test_bag)

            reloaded_output = reloaded_model(test_bag)

        difference = torch.max(
            torch.abs(
                original_output["probability"]
                - reloaded_output["probability"]
            )
        ).item()

        record(
            "checkpoint_reload_consistency",
            difference < 1e-6,
            f"max_probability_difference={difference:.10f}",
        )

        del reloaded_model
        del test_bag
        del original_output
        del reloaded_output

    except Exception as error:

        record(
            "checkpoint_reload_consistency",
            False,
            str(error),
        )

    finally:

        clear_memory()

    # --------------------------------------------------------
    # Save experiment summary
    # --------------------------------------------------------

    passed = sum(
        item["status"] == "PASS"
        for item in TEST_RESULTS
    )

    failed = len(TEST_RESULTS) - passed

    summary = {
        "step": "20A",
        "architecture": "ECD-MIL-ResNet18",
        "description": (
            "ResNet18 with gated attention, "
            "evidential learning and directional conflict."
        ),
        "synthetic_only": True,
        "dataset_loaded": False,
        "device": device_info,
        "configuration": {
            "input_shape": [
                "N",
                INPUT_CHANNELS,
                IMAGE_SIZE,
                IMAGE_SIZE,
            ],
            "feature_dimension": FEATURE_DIM,
            "attention_dimension": ATTENTION_DIM,
            "dropout": DROPOUT,
            "kappa": KAPPA,
            "kl_weight": KL_WEIGHT,
            "encoder_chunk_size": ENCODER_CHUNK_SIZE,
        },
        "parameter_count": parameter_count,
        "inference_results": inference_results,
        "training_gpu_memory": (
            training_memory
            if "training_memory" in locals()
            else None
        ),
        "tests": TEST_RESULTS,
        "total_checks": len(TEST_RESULTS),
        "passed": passed,
        "failed": failed,
        "status": (
            "ALL_CHECKS_PASSED"
            if failed == 0
            else "CHECKS_FAILED"
        ),
        "checkpoint": str(checkpoint_path),
    }

    summary_path = (
        OUTPUT_DIR
        / "step20a_architecture_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 76)
    print("STEP 20A FINAL SUMMARY")
    print("=" * 76)

    print(f"Total checks : {len(TEST_RESULTS)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")
    print(f"Status       : {summary['status']}")

    print(f"\nCheckpoint:\n{checkpoint_path}")
    print(f"\nSummary:\n{summary_path}")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    if failed == 0:

        print(
            "\nECD-MIL ResNet-18 architecture smoke tests passed."
        )

        print(
            "This is not evidence of training performance "
            "or diagnostic validity."
        )

    else:

        print(
            "\nSome tests failed. Resolve the failures "
            "before proceeding."
        )


if __name__ == "__main__":
    main()
