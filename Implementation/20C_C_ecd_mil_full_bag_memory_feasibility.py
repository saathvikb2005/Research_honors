from pathlib import Path
import json
import math
import random
import gc
import traceback
import time

import numpy as np
import torch
from importlib.util import spec_from_file_location, module_from_spec

ROOT = Path(__file__).resolve().parent
MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"
BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)
OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step20c_c_full_bag_memory_feasibility"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261225
TEST_SIZES = [2, 4, 8, 16, 32]  # Full bag is appended automatically.
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
KL_WEIGHT = 0.1
GRAD_CLIP_NORM = 1.0
ENCODER_CHUNK_SIZE = 1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = []

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def record(name, status, detail=""):
    item = {"test": name, "status": status, "detail": str(detail)}
    RESULTS.append(item)
    print(f"{status} | {name}" + (f" | {detail}" if detail else ""))


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def memory_snapshot():
    if not torch.cuda.is_available():
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
            "peak_reserved_mb": None,
        }
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 2),
    }


def load_architecture():
    if not MODEL_SCRIPT.exists():
        raise FileNotFoundError(f"Missing architecture script: {MODEL_SCRIPT}")
    spec = spec_from_file_location("step20a_ecd_mil", MODEL_SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_largest_primary_bag():
    if not BAG_DIR.exists():
        raise FileNotFoundError(f"Missing patient bag directory: {BAG_DIR}")

    candidates = []
    for path in sorted(BAG_DIR.glob("*_bag.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                required = {"images", "label", "patient_id", "cohort"}
                if not required.issubset(data.files):
                    continue
                cohort = str(np.asarray(data["cohort"]).item())
                label = int(np.asarray(data["label"]).item())
                images = data["images"]
                if cohort not in {"CPTAC-PDA", "TCIA-Pancreas-CT"}:
                    continue
                if label not in (0, 1):
                    continue
                if images.ndim != 4 or tuple(images.shape[1:]) != (1, 224, 224):
                    continue
                if len(images) < 1:
                    continue
                candidates.append({
                    "path": path,
                    "patient_id": str(np.asarray(data["patient_id"]).item()),
                    "cohort": cohort,
                    "label": label,
                    "length": int(len(images)),
                })
        except Exception:
            continue

    if not candidates:
        raise RuntimeError("No valid primary-cohort bags found.")

    # Choose the longest bag to stress-test the architecture.
    candidates.sort(key=lambda x: (-x["length"], x["patient_id"]))
    chosen = candidates[0]

    with np.load(chosen["path"], allow_pickle=False) as data:
        images = np.asarray(data["images"], dtype=np.float32)

    if not np.isfinite(images).all():
        raise ValueError(f"Non-finite values in selected bag: {chosen['path']}")

    chosen["images"] = images
    return chosen


def select_evenly_spaced(images, count):
    n = len(images)
    if count > n:
        raise ValueError(f"Requested {count} slices from a {n}-slice bag.")
    indices = np.unique(np.linspace(0, n - 1, num=count, dtype=int))
    if len(indices) != count:
        # Deterministic fallback if integer rounding creates duplicates.
        indices = np.linspace(0, n - 1, num=count).round().astype(int)
        indices = np.maximum.accumulate(indices)
        if len(np.unique(indices)) != count:
            indices = np.arange(count, dtype=int)
    return images[indices], indices.tolist()


def run_trial(architecture, patient, count):
    clear_memory()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    selected, indices = select_evenly_spaced(patient["images"], count)
    x = torch.from_numpy(np.ascontiguousarray(selected)).to(DEVICE)
    model = None
    optimizer = None
    output = None
    loss_parts = None
    loss = None
    start = time.perf_counter()

    result = {
        "slice_count": count,
        "selected_indices": indices,
        "status": "NOT_RUN",
        "runtime_seconds": None,
        "loss": None,
        "gradient_l2": None,
        "gradient_tensors": None,
        "all_gradients_finite": None,
        "memory": None,
        "error": None,
    }

    try:
        model = architecture.ECDMILResNet18(
            encoder_chunk_size=ENCODER_CHUNK_SIZE
        ).to(DEVICE)
        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )
        optimizer.zero_grad(set_to_none=True)

        output = model(x)
        loss_parts = architecture.evidential_loss(
            output["alpha"],
            patient["label"],
            kl_weight=KL_WEIGHT,
        )
        loss = loss_parts["total"]

        if not torch.isfinite(loss).all().item():
            raise FloatingPointError("Evidential loss is non-finite.")

        loss.backward()

        grads = [
            p.grad for p in model.parameters()
            if p.grad is not None
        ]
        finite_grads = all(torch.isfinite(g).all().item() for g in grads)
        grad_norm = math.sqrt(
            sum(float(torch.sum(g.detach() ** 2).item()) for g in grads)
        ) if grads else 0.0

        if not grads or not finite_grads or grad_norm <= 0:
            raise FloatingPointError(
                f"Invalid gradients: tensors={len(grads)}, "
                f"finite={finite_grads}, norm={grad_norm}"
            )

        # Measure the real training peak through backward. Do not update
        # weights: this is a feasibility audit, not model training.
        result.update({
            "status": "PASS",
            "runtime_seconds": round(time.perf_counter() - start, 3),
            "loss": float(loss.detach().item()),
            "gradient_l2": grad_norm,
            "gradient_tensors": len(grads),
            "all_gradients_finite": finite_grads,
            "memory": memory_snapshot(),
        })

    except torch.cuda.OutOfMemoryError as exc:
        result["status"] = "OOM"
        result["error"] = str(exc).splitlines()[0]
        result["runtime_seconds"] = round(time.perf_counter() - start, 3)
        result["memory"] = memory_snapshot()
        clear_memory()

    except RuntimeError as exc:
        result["status"] = "FAIL"
        result["error"] = str(exc)
        result["runtime_seconds"] = round(time.perf_counter() - start, 3)
        result["memory"] = memory_snapshot()
        clear_memory()

    except Exception as exc:
        result["status"] = "FAIL"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["runtime_seconds"] = round(time.perf_counter() - start, 3)
        result["memory"] = memory_snapshot()

    finally:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        del output, loss_parts, loss, optimizer, model, x
        clear_memory()

    return result


def main():
    print("\nECD-MIL STEP 20C-C")
    print("FULL-BAG MEMORY AND BACKPROPAGATION FEASIBILITY")
    print("=" * 80)
    print(f"PyTorch: {torch.__version__}")
    print(f"Device : {DEVICE}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU    : {props.name}")
        print(f"VRAM   : {props.total_memory / 2**30:.2f} GB")

    architecture = load_architecture()
    record(
        "step20a_import",
        "PASS" if hasattr(architecture, "ECDMILResNet18")
        and hasattr(architecture, "evidential_loss") else "FAIL",
    )

    patient = find_largest_primary_bag()
    full_length = patient["length"]

    print("\nSELECTED STRESS-TEST PATIENT")
    print(f"Patient       : {patient['patient_id']}")
    print(f"Cohort        : {patient['cohort']}")
    print(f"Label         : {patient['label']}")
    print(f"Bag file      : {patient['path']}")
    print(f"Full bag size : {full_length} slices")

    sizes = sorted(set(
        [n for n in TEST_SIZES if n <= full_length] + [full_length]
    ))
    print(f"\nTest sizes: {sizes}")
    print("Each trial uses a fresh randomly initialized model.")
    print("Each trial runs forward + actual evidential loss + backward.")
    print("No optimizer step, checkpoint save, or data modification occurs.")

    trial_results = []
    for count in sizes:
        print("\n" + "-" * 80)
        print(f"TESTING {count} / {full_length} SLICES")
        print("-" * 80)

        result = run_trial(architecture, patient, count)
        trial_results.append(result)

        if result["status"] == "PASS":
            mem = result["memory"] or {}
            print(
                f"PASS | slices={count} | runtime={result['runtime_seconds']} s "
                f"| loss={result['loss']:.6f} "
                f"| peak_allocated={mem.get('peak_allocated_mb')} MB "
                f"| peak_reserved={mem.get('peak_reserved_mb')} MB"
            )
        else:
            print(
                f"{result['status']} | slices={count} "
                f"| error={result['error']}"
            )

        record(
            f"forward_backward_{count}_slices",
            result["status"],
            f"runtime={result['runtime_seconds']}s, "
            f"memory={result['memory']}",
        )

        # Stop after an OOM. Further larger trials are unlikely to be useful
        # on the same GPU and could destabilize the session.
        if result["status"] == "OOM":
            print("\nStopping larger tests after CUDA OOM.")
            break

    successful = [
        r["slice_count"] for r in trial_results if r["status"] == "PASS"
    ]
    largest_pass = max(successful) if successful else 0
    full_bag_passed = any(
        r["slice_count"] == full_length and r["status"] == "PASS"
        for r in trial_results
    )

    if full_bag_passed:
        recommendation = (
            "Full-bag FP32 forward/backward passed for this patient. "
            "This is a feasibility result for one bag, not a guarantee for "
            "all patients or five-fold training."
        )
    elif largest_pass > 0:
        recommendation = (
            f"Full-bag FP32 did not pass. Largest tested successful bag was "
            f"{largest_pass} slices. Do not truncate bags silently. "
            "Next evaluate activation checkpointing and/or AMP, then "
            "retest full-bag forward/backward."
        )
    else:
        recommendation = (
            "No tested size completed forward/backward. Inspect errors and "
            "GPU state before considering training."
        )

    summary = {
        "step": "20C-C",
        "purpose": "FP32 full-bag forward/backward memory feasibility",
        "patient": {
            "patient_id": patient["patient_id"],
            "cohort": patient["cohort"],
            "label": patient["label"],
            "bag_path": str(patient["path"]),
            "full_bag_length": full_length,
        },
        "configuration": {
            "test_sizes": sizes,
            "encoder_chunk_size": ENCODER_CHUNK_SIZE,
            "dtype": "float32",
            "learning_rate_reference_only": LEARNING_RATE,
            "weight_decay_reference_only": WEIGHT_DECAY,
            "kl_weight": KL_WEIGHT,
            "optimizer_step_performed": False,
            "checkpoint_loaded": False,
            "checkpoint_saved": False,
            "data_modified": False,
            "folds_modified": False,
        },
        "trials": trial_results,
        "successful_slice_counts": successful,
        "largest_successful_slice_count": largest_pass,
        "full_bag_forward_backward_passed": full_bag_passed,
        "recommendation": recommendation,
        "tests": RESULTS,
        "total_checks": len(RESULTS),
        "passed": sum(r["status"] == "PASS" for r in RESULTS),
        "failed_or_oom": sum(r["status"] != "PASS" for r in RESULTS),
    }
    summary["status"] = (
        "FULL_BAG_FP32_PASSED" if full_bag_passed
        else "MEMORY_STRATEGY_REQUIRED" if largest_pass > 0
        else "REVIEW_REQUIRED"
    )

    summary_path = OUTPUT_DIR / "step20c_c_memory_feasibility_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 80)
    print("STEP 20C-C FINAL SUMMARY")
    print("=" * 80)
    print(f"Full bag length                 : {full_length}")
    print(f"Largest successful slice count : {largest_pass}")
    print(f"Full-bag forward/backward       : {'PASS' if full_bag_passed else 'NOT PASSED'}")
    print(f"Status                          : {summary['status']}")
    print(f"Summary                         : {summary_path}")
    print("\n" + recommendation)
    print("\nThis is a memory feasibility audit, not model training or performance evaluation.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSTEP 20C-C ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
