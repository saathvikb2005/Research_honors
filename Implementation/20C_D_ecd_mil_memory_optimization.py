from pathlib import Path
import json
import gc
import math
import random
import time
import traceback

import numpy as np
import torch
import torch.nn as nn

from torch.utils.checkpoint import checkpoint
from importlib.util import spec_from_file_location, module_from_spec


# ============================================================
# STEP 20C-D
# ECD-MIL MEMORY OPTIMIZATION VALIDATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"

BAG_DIR = (
    ROOT / "results"
    / "model_development"
    / "step06_primary_cohort_v2"
    / "patient_bags"
)

OUTPUT_DIR = (
    ROOT / "results"
    / "model_development"
    / "step20c_d_memory_optimization"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 20261225

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
KL_WEIGHT = 0.1
GRAD_CLIP_NORM = 1.0

ENCODER_CHUNK_SIZE = 1

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Full-bag configurations to compare.
CONFIGURATIONS = [
    {
        "name": "FP32_BASELINE",
        "amp": False,
        "checkpointing": False,
    },
    {
        "name": "FP16_AMP",
        "amp": True,
        "checkpointing": False,
    },
    {
        "name": "FP32_CHECKPOINT",
        "amp": False,
        "checkpointing": True,
    },
    {
        "name": "FP16_AMP_CHECKPOINT",
        "amp": True,
        "checkpointing": True,
    },
]

RESULTS = []


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# ============================================================
# MEMORY UTILITIES
# ============================================================

def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_memory_stats():

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def memory_report():

    if not torch.cuda.is_available():

        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
            "peak_reserved_mb": None,
        }

    return {
        "allocated_mb": round(
            torch.cuda.memory_allocated() / 2**20, 2
        ),
        "reserved_mb": round(
            torch.cuda.memory_reserved() / 2**20, 2
        ),
        "peak_allocated_mb": round(
            torch.cuda.max_memory_allocated() / 2**20, 2
        ),
        "peak_reserved_mb": round(
            torch.cuda.max_memory_reserved() / 2**20, 2
        ),
    }


# ============================================================
# ARCHITECTURE IMPORT
# ============================================================

def load_architecture():

    if not MODEL_SCRIPT.exists():

        raise FileNotFoundError(
            f"Missing architecture script: {MODEL_SCRIPT}"
        )

    spec = spec_from_file_location(
        "step20a_ecd_mil",
        MODEL_SCRIPT,
    )

    module = module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


# ============================================================
# REAL PATIENT BAG
# ============================================================

def find_largest_patient_bag():

    candidates = []

    for path in sorted(BAG_DIR.glob("*_bag.npz")):

        with np.load(path, allow_pickle=False) as data:

            required = {
                "images",
                "label",
                "patient_id",
                "cohort",
            }

            if not required.issubset(data.files):
                continue

            cohort = str(
                np.asarray(data["cohort"]).item()
            )

            label = int(
                np.asarray(data["label"]).item()
            )

            images = data["images"]

            if cohort not in {
                "CPTAC-PDA",
                "TCIA-Pancreas-CT",
            }:
                continue

            if label not in (0, 1):
                continue

            if images.ndim != 4:
                continue

            if tuple(images.shape[1:]) != (
                1, 224, 224
            ):
                continue

            if len(images) == 0:
                continue

            candidates.append({
                "path": path,
                "patient_id": str(
                    np.asarray(data["patient_id"]).item()
                ),
                "cohort": cohort,
                "label": label,
                "length": len(images),
            })

    if not candidates:

        raise RuntimeError(
            "No valid primary-cohort bags found."
        )

    candidates.sort(
        key=lambda x: (
            -x["length"],
            x["patient_id"],
        )
    )

    selected = candidates[0]

    with np.load(
        selected["path"],
        allow_pickle=False,
    ) as data:

        images = np.asarray(
            data["images"],
            dtype=np.float32,
        )

    if not np.isfinite(images).all():

        raise ValueError(
            "Selected patient bag contains non-finite values."
        )

    selected["images"] = images

    return selected


# ============================================================
# ACTIVATION CHECKPOINTING WRAPPER
# ============================================================

class CheckpointedEncoder(nn.Module):

    """
    Wraps the original ResNet encoder.

    During training, checkpointing recomputes encoder
    activations during backward instead of retaining
    all intermediate activations.

    The underlying encoder architecture and parameters
    remain unchanged.
    """

    def __init__(self, original_encoder):

        super().__init__()

        self.original_encoder = original_encoder

    def forward(self, x):

        if self.training and torch.is_grad_enabled():

            return checkpoint(
                self.original_encoder,
                x,
                use_reentrant=False,
            )

        return self.original_encoder(x)


# ============================================================
# GRADIENT VALIDATION
# ============================================================

def check_gradients(model):

    groups = {
        "resnet_encoder": model.encoder,
        "attention": nn.ModuleList([
            model.attention_v,
            model.attention_u,
            model.attention_w,
        ]),
        "evidence_head": model.evidence_head,
    }

    report = {}

    for name, module in groups.items():

        parameters = [
            p for p in module.parameters()
            if p.requires_grad
        ]

        gradients = [
            p.grad for p in parameters
            if p.grad is not None
        ]

        finite = all(
            torch.isfinite(g).all().item()
            for g in gradients
        )

        norm = math.sqrt(
            sum(
                float(
                    torch.sum(
                        g.detach() ** 2
                    ).item()
                )
                for g in gradients
            )
        ) if gradients else 0.0

        report[name] = {
            "parameter_tensors": len(parameters),
            "gradient_tensors": len(gradients),
            "all_gradients_present": (
                len(gradients) == len(parameters)
            ),
            "gradients_finite": finite,
            "gradient_l2_norm": norm,
        }

    return report


# ============================================================
# ONE CONFIGURATION TEST
# ============================================================

def run_configuration(
    architecture,
    patient,
    configuration,
):

    name = configuration["name"]

    amp_enabled = configuration["amp"]

    checkpointing_enabled = (
        configuration["checkpointing"]
    )

    print("\n" + "=" * 78)
    print(f"CONFIGURATION: {name}")
    print("=" * 78)

    clear_memory()

    set_seed()

    reset_memory_stats()

    model = None
    optimizer = None

    result = {
        "configuration": name,
        "amp": amp_enabled,
        "activation_checkpointing": checkpointing_enabled,
        "status": "NOT_RUN",
        "runtime_seconds": None,
        "loss": None,
        "expected_ce": None,
        "kl": None,
        "probability": None,
        "gradient_report": None,
        "optimizer_update": None,
        "memory": None,
        "error": None,
    }

    start = time.perf_counter()

    try:

        # ----------------------------------------------------
        # 1. Fresh model initialization
        # ----------------------------------------------------

        model = architecture.ECDMILResNet18(
            encoder_chunk_size=ENCODER_CHUNK_SIZE
        ).to(DEVICE)

        if checkpointing_enabled:

            original_encoder = model.encoder

            model.encoder = CheckpointedEncoder(
                original_encoder
            )

        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        optimizer.zero_grad(set_to_none=True)

        # ----------------------------------------------------
        # 2. Full patient bag
        # ----------------------------------------------------

        x = torch.from_numpy(
            np.ascontiguousarray(
                patient["images"]
            )
        ).to(DEVICE)

        # ----------------------------------------------------
        # 3. Forward pass
        # ----------------------------------------------------

        if amp_enabled:

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True,
            ):

                output = model(x)

        else:

            output = model(x)

        # ----------------------------------------------------
        # 4. Evidential loss in FP32
        # ----------------------------------------------------

        # Keep Dirichlet special functions and loss calculation
        # in FP32 for numerical stability.
        alpha_fp32 = output["alpha"].float()

        loss_parts = architecture.evidential_loss(
            alpha_fp32,
            patient["label"],
            kl_weight=KL_WEIGHT,
        )

        loss = loss_parts["total"]

        if not torch.isfinite(loss).all().item():

            raise FloatingPointError(
                "Non-finite evidential loss."
            )

        # ----------------------------------------------------
        # 5. Backward
        # ----------------------------------------------------

        loss.backward()

        gradient_report = check_gradients(model)

        all_gradient_tensors = [
            p.grad for p in model.parameters()
            if p.grad is not None
        ]

        gradients_finite = all(
            torch.isfinite(g).all().item()
            for g in all_gradient_tensors
        )

        global_gradient_norm = math.sqrt(
            sum(
                float(
                    torch.sum(
                        g.detach() ** 2
                    ).item()
                )
                for g in all_gradient_tensors
            )
        ) if all_gradient_tensors else 0.0

        if not all_gradient_tensors:

            raise FloatingPointError(
                "No gradients were produced."
            )

        if not gradients_finite:

            raise FloatingPointError(
                "Non-finite gradients detected."
            )

        if global_gradient_norm <= 0:

            raise FloatingPointError(
                "Zero global gradient norm."
            )

        # ----------------------------------------------------
        # 6. Check all three model components
        # ----------------------------------------------------

        for group, details in gradient_report.items():

            if details["gradient_tensors"] == 0:

                raise FloatingPointError(
                    f"No gradients in {group}."
                )

            if not details["gradients_finite"]:

                raise FloatingPointError(
                    f"Non-finite gradients in {group}."
                )

            if details["gradient_l2_norm"] <= 0:

                raise FloatingPointError(
                    f"Zero gradients in {group}."
                )

        # ----------------------------------------------------
        # 7. Optimizer update
        # ----------------------------------------------------

        before = {
            "encoder": next(
                model.encoder.parameters()
            ).detach().clone(),

            "attention": (
                model.attention_v.weight
                .detach().clone()
            ),

            "evidence": (
                model.evidence_head[-1].weight
                .detach().clone()
            ),
        }

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRAD_CLIP_NORM,
        )

        optimizer.step()

        after = {
            "encoder": next(
                model.encoder.parameters()
            ).detach(),

            "attention": (
                model.attention_v.weight.detach()
            ),

            "evidence": (
                model.evidence_head[-1].weight.detach()
            ),
        }

        update_norms = {
            key: float(
                torch.norm(
                    after[key] - before[key]
                ).item()
            )
            for key in before
        }

        for key, value in update_norms.items():

            if not math.isfinite(value) or value <= 0:

                raise RuntimeError(
                    f"Optimizer update failed for {key}."
                )

        # ----------------------------------------------------
        # 8. Memory and output
        # ----------------------------------------------------

        memory = memory_report()

        result.update({

            "status": "PASS",

            "runtime_seconds": round(
                time.perf_counter() - start,
                3,
            ),

            "loss": float(
                loss.detach().float().item()
            ),

            "expected_ce": float(
                loss_parts["expected_ce"]
                .detach().float().item()
            ),

            "kl": float(
                loss_parts["kl"]
                .detach().float().item()
            ),

            "probability": (
                output["probability"]
                .detach()
                .float()
                .cpu()
                .tolist()
            ),

            "global_gradient_norm": (
                global_gradient_norm
            ),

            "gradient_report": gradient_report,

            "optimizer_update": update_norms,

            "memory": memory,
        })

        print("\nRESULT")
        print(f"Loss: {result['loss']:.8f}")
        print(f"Expected CE: {result['expected_ce']:.8f}")
        print(f"KL: {result['kl']:.8f}")

        print(
            f"Global gradient norm: "
            f"{global_gradient_norm:.8e}"
        )

        print("\nGradient report:")

        for key, details in gradient_report.items():

            print(
                f"{key}: "
                f"{details['gradient_tensors']}/"
                f"{details['parameter_tensors']} gradients, "
                f"L2={details['gradient_l2_norm']:.8e}"
            )

        print("\nOptimizer updates:")
        print(update_norms)

        print("\nGPU memory:")
        print(memory)

        print(
            f"\nRuntime: "
            f"{result['runtime_seconds']} seconds"
        )

    except torch.cuda.OutOfMemoryError as error:

        result["status"] = "OOM"
        result["error"] = str(error).splitlines()[0]

        result["runtime_seconds"] = round(
            time.perf_counter() - start,
            3,
        )

        result["memory"] = memory_report()

        print(f"\nCUDA OUT OF MEMORY: {error}")

    except Exception as error:

        result["status"] = "FAIL"
        result["error"] = (
            f"{type(error).__name__}: {error}"
        )

        result["runtime_seconds"] = round(
            time.perf_counter() - start,
            3,
        )

        result["memory"] = memory_report()

        print(f"\nCONFIGURATION FAILED: {error}")
        traceback.print_exc()

    finally:

        if optimizer is not None:

            optimizer.zero_grad(set_to_none=True)

        del optimizer
        del model

        clear_memory()

    print("\nCONFIGURATION STATUS:", result["status"])

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nECD-MIL STEP 20C-D")
    print("MEMORY OPTIMIZATION VALIDATION")
    print("=" * 78)

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():

        properties = torch.cuda.get_device_properties(0)

        print(f"GPU: {properties.name}")

        print(
            f"Dedicated GPU memory: "
            f"{properties.total_memory / 2**30:.2f} GB"
        )

    # --------------------------------------------------------
    # Architecture
    # --------------------------------------------------------

    architecture = load_architecture()

    if not hasattr(
        architecture,
        "ECDMILResNet18",
    ):

        raise RuntimeError(
            "ECDMILResNet18 was not found."
        )

    print("\nArchitecture imported successfully.")

    # --------------------------------------------------------
    # Patient bag
    # --------------------------------------------------------

    patient = find_largest_patient_bag()

    print("\nSTRESS-TEST PATIENT")
    print(f"Patient: {patient['patient_id']}")
    print(f"Cohort: {patient['cohort']}")
    print(f"Label: {patient['label']}")
    print(f"Bag length: {patient['length']}")

    print(f"Bag file: {patient['path']}")

    # --------------------------------------------------------
    # Run configurations
    # --------------------------------------------------------

    for configuration in CONFIGURATIONS:

        result = run_configuration(
            architecture,
            patient,
            configuration,
        )

        RESULTS.append(result)

    # --------------------------------------------------------
    # Comparison table
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("STEP 20C-D COMPARISON")
    print("=" * 100)

    print(
        f"{'Configuration':<26}"
        f"{'Status':<10}"
        f"{'Runtime':<12}"
        f"{'Peak MB':<14}"
        f"{'Reserved MB':<14}"
        f"{'Loss':<14}"
    )

    for result in RESULTS:

        memory = result.get("memory") or {}

        peak = memory.get("peak_allocated_mb")
        reserved = memory.get("peak_reserved_mb")

        print(
            f"{result['configuration']:<26}"
            f"{result['status']:<10}"
            f"{str(result['runtime_seconds']):<12}"
            f"{str(peak):<14}"
            f"{str(reserved):<14}"
            f"{str(result['loss']):<14}"
        )

    # --------------------------------------------------------
    # Recommendation data
    # --------------------------------------------------------

    successful = [
        r for r in RESULTS
        if r["status"] == "PASS"
    ]

    if successful:

        # First prefer successful configurations that use less
        # peak allocated memory; break ties with runtime.
        recommended = min(
            successful,
            key=lambda r: (
                r["memory"]["peak_allocated_mb"],
                r["runtime_seconds"],
            ),
        )

        recommendation = {
            "configuration": recommended["configuration"],
            "peak_allocated_mb": (
                recommended["memory"]["peak_allocated_mb"]
            ),
            "peak_reserved_mb": (
                recommended["memory"]["peak_reserved_mb"]
            ),
            "runtime_seconds": (
                recommended["runtime_seconds"]
            ),
            "loss": recommended["loss"],
        }

    else:

        recommendation = None

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary = {

        "step": "20C-D",

        "purpose": (
            "Compare FP32, FP16 AMP, activation checkpointing "
            "and combined memory optimization."
        ),

        "patient": {
            "patient_id": patient["patient_id"],
            "cohort": patient["cohort"],
            "label": patient["label"],
            "bag_length": patient["length"],
            "bag_path": str(patient["path"]),
        },

        "device": {
            "device": str(DEVICE),
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "pytorch": torch.__version__,
        },

        "configuration": {
            "seed": SEED,
            "encoder_chunk_size": ENCODER_CHUNK_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "kl_weight": KL_WEIGHT,
            "gradient_clip_norm": GRAD_CLIP_NORM,
            "full_patient_bag": True,
        },

        "trials": RESULTS,

        "successful_configurations": [
            r["configuration"]
            for r in successful
        ],

        "recommended_candidate": recommendation,

        "checkpoint_loaded": False,
        "checkpoint_saved": False,
        "folds_modified": False,
        "original_data_modified": False,

        "status": (
            "OPTIMIZATION_CANDIDATES_AVAILABLE"
            if successful
            else "NO_CONFIGURATION_PASSED"
        ),
    }

    summary_path = (
        OUTPUT_DIR
        / "step20c_d_memory_optimization_summary.json"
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

    print("\n" + "=" * 78)
    print("STEP 20C-D FINAL SUMMARY")
    print("=" * 78)

    print(
        f"Successful configurations: "
        f"{len(successful)}/{len(CONFIGURATIONS)}"
    )

    print(
        f"Status: {summary['status']}"
    )

    print(
        f"Summary: {summary_path}"
    )

    print("\nRecommended candidate:")
    print(recommendation)

    print(
        "\nIMPORTANT: This is an optimization validation, "
        "not five-fold training."
    )

    print(
        "The recommended candidate must be reviewed before "
        "being frozen as the training configuration."
    )


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(
            f"\nSTEP 20C-D ERROR: "
            f"{type(error).__name__}: {error}"
        )

        traceback.print_exc()

        raise