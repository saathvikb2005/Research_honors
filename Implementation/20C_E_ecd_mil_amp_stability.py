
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
# STEP 20C-E
# AMP + GRADSCALER + ACTIVATION CHECKPOINTING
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
    / "step20c_e_amp_stability"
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
OPTIMIZER_STEPS = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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
# UTILITIES
# ============================================================

def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_memory():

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


def record(name, passed, detail=""):

    item = {
        "test": name,
        "status": "PASS" if bool(passed) else "FAIL",
        "detail": str(detail),
    }

    RESULTS.append(item)

    print(
        f"{item['status']} | {name}"
        + (f" | {detail}" if detail else "")
    )


def finite_tensor(tensor):

    return bool(
        torch.isfinite(tensor).all().item()
    )


# ============================================================
# ARCHITECTURE IMPORT
# ============================================================

def load_architecture():

    if not MODEL_SCRIPT.exists():

        raise FileNotFoundError(
            f"Missing architecture: {MODEL_SCRIPT}"
        )

    spec = spec_from_file_location(
        "step20a_ecd_mil",
        MODEL_SCRIPT,
    )

    module = module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


# ============================================================
# PATIENT BAG
# ============================================================

def load_largest_patient_bag():

    candidates = []

    for path in sorted(BAG_DIR.glob("*_bag.npz")):

        try:

            with np.load(
                path,
                allow_pickle=False,
            ) as data:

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

        except Exception:
            continue

    if not candidates:

        raise RuntimeError(
            "No valid primary patient bags found."
        )

    candidates.sort(
        key=lambda item: (
            -item["length"],
            item["patient_id"],
        )
    )

    patient = candidates[0]

    with np.load(
        patient["path"],
        allow_pickle=False,
    ) as data:

        images = np.asarray(
            data["images"],
            dtype=np.float32,
        )

    if not np.isfinite(images).all():

        raise ValueError(
            "Patient bag contains non-finite values."
        )

    patient["images"] = images

    return patient


# ============================================================
# ACTIVATION CHECKPOINTING
# ============================================================

class CheckpointedEncoder(nn.Module):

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
# GRADIENT REPORT
# ============================================================

def gradient_report(model):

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
            finite_tensor(g)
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
# MAIN VALIDATION
# ============================================================

def main():

    print("\nECD-MIL STEP 20C-E")
    print("AMP TRAINING STABILITY VALIDATION")
    print("=" * 78)

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {DEVICE}")

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this FP16 AMP test."
        )

    properties = torch.cuda.get_device_properties(0)

    print(f"GPU: {properties.name}")

    print(
        f"Dedicated GPU memory: "
        f"{properties.total_memory / 2**30:.2f} GB"
    )

    # --------------------------------------------------------
    # 1. Load architecture
    # --------------------------------------------------------

    architecture = load_architecture()

    record(
        "architecture_import",
        hasattr(architecture, "ECDMILResNet18")
        and hasattr(architecture, "evidential_loss"),
    )

    # --------------------------------------------------------
    # 2. Load full patient bag
    # --------------------------------------------------------

    patient = load_largest_patient_bag()

    x = torch.from_numpy(
        np.ascontiguousarray(
            patient["images"]
        )
    ).to(DEVICE)

    label = patient["label"]

    print("\nPATIENT")
    print(f"Patient: {patient['patient_id']}")
    print(f"Cohort: {patient['cohort']}")
    print(f"Label: {label}")
    print(f"Full slices: {len(x)}")
    print(f"Input shape: {tuple(x.shape)}")

    record(
        "full_patient_bag_loaded",
        x.ndim == 4
        and tuple(x.shape[1:]) == (1, 224, 224)
        and finite_tensor(x),
        f"slices={len(x)}",
    )

    # --------------------------------------------------------
    # 3. Initialize fresh model
    # --------------------------------------------------------

    clear_memory()
    reset_memory()
    set_seed()

    model = architecture.ECDMILResNet18(
        encoder_chunk_size=ENCODER_CHUNK_SIZE
    ).to(DEVICE)

    original_encoder = model.encoder

    model.encoder = CheckpointedEncoder(
        original_encoder
    )

    model.train()

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    record(
        "model_initialization",
        parameter_count == 11367619,
        f"parameters={parameter_count:,}",
    )

    # --------------------------------------------------------
    # 4. AdamW and GradScaler
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=True
    )

    record(
        "gradscaler_enabled",
        scaler.is_enabled(),
    )

    initial_scale = float(
        scaler.get_scale()
    )

    print(f"\nInitial GradScaler scale: {initial_scale}")

    # --------------------------------------------------------
    # 5. Repeated optimizer steps
    # --------------------------------------------------------

    step_results = []

    initial_parameters = {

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

    all_steps_passed = True

    for step in range(1, OPTIMIZER_STEPS + 1):

        print("\n" + "=" * 78)
        print(f"OPTIMIZER STEP {step}/{OPTIMIZER_STEPS}")
        print("=" * 78)

        optimizer.zero_grad(set_to_none=True)

        if step == 1:
            reset_memory()

        start = time.perf_counter()

        try:

            # ------------------------------------------------
            # Forward with FP16 autocast
            # ------------------------------------------------

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True,
            ):

                output = model(x)

            # ------------------------------------------------
            # Evidential loss in FP32
            # ------------------------------------------------

            alpha_fp32 = output["alpha"].float()

            loss_parts = architecture.evidential_loss(
                alpha_fp32,
                label,
                kl_weight=KL_WEIGHT,
            )

            loss = loss_parts["total"]

            loss_finite = finite_tensor(loss)

            record(
                f"step_{step}_loss_finite",
                loss_finite,
                f"loss={loss.item():.8f}",
            )

            if not loss_finite:

                raise FloatingPointError(
                    "Non-finite loss."
                )

            # ------------------------------------------------
            # Scale and backward
            # ------------------------------------------------

            scaler.scale(loss).backward()

            # Unscale before checking or clipping gradients.
            scaler.unscale_(optimizer)

            gradients = gradient_report(model)

            for name, details in gradients.items():

                record(
                    f"step_{step}_{name}_gradients",
                    details["gradient_tensors"] > 0
                    and details["gradients_finite"]
                    and details["gradient_l2_norm"] > 0,
                    (
                        f"{details['gradient_tensors']}/"
                        f"{details['parameter_tensors']} tensors, "
                        f"L2={details['gradient_l2_norm']:.8e}"
                    ),
                )

            all_grads = [
                p.grad for p in model.parameters()
                if p.grad is not None
            ]

            gradients_finite = (
                bool(all_grads)
                and all(
                    finite_tensor(g)
                    for g in all_grads
                )
            )

            record(
                f"step_{step}_all_gradients_finite",
                gradients_finite,
                f"gradient_tensors={len(all_grads)}",
            )

            if not gradients_finite:

                raise FloatingPointError(
                    "Non-finite unscaled gradients."
                )

            # ------------------------------------------------
            # Gradient clipping
            # ------------------------------------------------

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP_NORM,
            )

            record(
                f"step_{step}_gradient_clip_finite",
                torch.isfinite(grad_norm).item(),
                f"norm={grad_norm.item():.8e}",
            )

            # ------------------------------------------------
            # Optimizer update with scaler
            # ------------------------------------------------

            scale_before = float(
                scaler.get_scale()
            )

            scaler.step(optimizer)
            scaler.update()

            scale_after = float(
                scaler.get_scale()
            )

            # If GradScaler skips an update, the scale decreases.
            update_not_skipped = (
                scale_after >= scale_before
            )

            record(
                f"step_{step}_gradscaler_update",
                update_not_skipped,
                (
                    f"scale_before={scale_before}, "
                    f"scale_after={scale_after}"
                ),
            )

            if not update_not_skipped:

                raise RuntimeError(
                    "GradScaler reduced its scale; "
                    "the optimizer update may have been skipped."
                )

            # ------------------------------------------------
            # Prediction stability
            # ------------------------------------------------

            probabilities = (
                output["probability"]
                .detach()
                .float()
            )

            prediction_valid = (
                finite_tensor(probabilities)
                and abs(
                    probabilities.sum().item() - 1.0
                ) < 1e-5
            )

            record(
                f"step_{step}_prediction_stability",
                prediction_valid,
                f"probability={probabilities.cpu().tolist()}",
            )

            if not prediction_valid:

                raise FloatingPointError(
                    "Invalid prediction probabilities."
                )

            # ------------------------------------------------
            # Memory and step summary
            # ------------------------------------------------

            elapsed = time.perf_counter() - start

            memory = memory_report()

            step_result = {

                "step": step,

                "status": "PASS",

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

                "probability": probabilities.cpu().tolist(),

                "gradient_clip_norm": float(
                    grad_norm.detach().item()
                ),

                "gradient_report": gradients,

                "gradscaler_scale_before": scale_before,

                "gradscaler_scale_after": scale_after,

                "runtime_seconds": round(elapsed, 3),

                "memory": memory,
            }

            step_results.append(step_result)

            print(f"\nLoss: {step_result['loss']:.8f}")
            print(f"GradScaler: {scale_before} -> {scale_after}")
            print(f"Runtime: {elapsed:.3f} seconds")
            print(f"Memory: {memory}")

        except Exception as error:

            all_steps_passed = False

            step_results.append({

                "step": step,

                "status": "FAIL",

                "error": (
                    f"{type(error).__name__}: {error}"
                ),

                "memory": memory_report(),
            })

            print(
                f"\nSTEP {step} FAILED: {error}"
            )

            traceback.print_exc()

            break

        finally:

            optimizer.zero_grad(set_to_none=True)

            if "output" in locals():
                del output

            if "loss_parts" in locals():
                del loss_parts

            if "loss" in locals():
                del loss

            clear_memory()

    # --------------------------------------------------------
    # 6. Confirm parameters changed
    # --------------------------------------------------------

    final_parameters = {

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

        name: float(
            torch.norm(
                final_parameters[name]
                - initial_parameters[name]
            ).item()
        )

        for name in initial_parameters
    }

    for name, value in update_norms.items():

        record(
            f"{name}_updated_across_steps",
            math.isfinite(value) and value > 0,
            f"update_l2={value:.8e}",
        )

    # --------------------------------------------------------
    # 7. Overall summary
    # --------------------------------------------------------

    successful_steps = sum(
        item["status"] == "PASS"
        for item in step_results
    )

    overall_pass = (
        all_steps_passed
        and successful_steps == OPTIMIZER_STEPS
        and len(step_results) == OPTIMIZER_STEPS
        and all(
            item["status"] == "PASS"
            for item in RESULTS
        )
    )

    summary = {

        "step": "20C-E",

        "purpose": (
            "Validate full-bag FP16 AMP training with "
            "GradScaler and activation checkpointing."
        ),

        "patient": {

            "patient_id": patient["patient_id"],

            "cohort": patient["cohort"],

            "label": label,

            "bag_length": len(x),

            "bag_path": str(patient["path"]),
        },

        "configuration": {

            "precision": "FP16 AMP",

            "activation_checkpointing": True,

            "gradscaler": True,

            "encoder_chunk_size": ENCODER_CHUNK_SIZE,

            "optimizer": "AdamW",

            "learning_rate": LEARNING_RATE,

            "weight_decay": WEIGHT_DECAY,

            "kl_weight": KL_WEIGHT,

            "gradient_clip_norm": GRAD_CLIP_NORM,

            "optimizer_steps": OPTIMIZER_STEPS,

            "seed": SEED,
        },

        "initial_gradscaler_scale": initial_scale,

        "final_gradscaler_scale": float(
            scaler.get_scale()
        ),

        "step_results": step_results,

        "parameter_update_norms": update_norms,

        "tests": RESULTS,

        "total_checks": len(RESULTS),

        "passed": sum(
            item["status"] == "PASS"
            for item in RESULTS
        ),

        "failed": sum(
            item["status"] == "FAIL"
            for item in RESULTS
        ),

        "training_run": False,

        "checkpoint_loaded": False,

        "checkpoint_saved": False,

        "data_modified": False,

        "folds_modified": False,

        "status": (
            "AMP_STABILITY_PASSED"
            if overall_pass
            else "REVIEW_REQUIRED"
        ),
    }

    summary_path = (
        OUTPUT_DIR
        / "step20c_e_amp_stability_summary.json"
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

    # --------------------------------------------------------
    # 8. Final output
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("STEP 20C-E FINAL SUMMARY")
    print("=" * 78)

    print(f"Optimizer steps: {successful_steps}/{OPTIMIZER_STEPS}")

    print(f"Total checks: {summary['total_checks']}")

    print(f"Passed: {summary['passed']}")

    print(f"Failed: {summary['failed']}")

    print(f"Status: {summary['status']}")

    print(f"\nSummary: {summary_path}")

    print("\nParameter update norms:")
    print(update_norms)

    print(
        "\nIMPORTANT: This is a three-step stability test, "
        "not five-fold model training."
    )

    optimizer.zero_grad(set_to_none=True)

    del optimizer
    del scaler
    del model
    del x

    clear_memory()


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(
            f"\nSTEP 20C-E ERROR: "
            f"{type(error).__name__}: {error}"
        )

        traceback.print_exc()

        raise
