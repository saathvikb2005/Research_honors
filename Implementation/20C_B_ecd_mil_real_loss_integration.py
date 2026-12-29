from pathlib import Path
import json, math, random, gc, traceback
import numpy as np
import torch
import torch.nn as nn
from importlib.util import spec_from_file_location, module_from_spec

ROOT = Path(__file__).resolve().parent
MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"
BAG_DIR = ROOT / "results" / "model_development" / "step06_primary_cohort_v2" / "patient_bags"
OUTPUT_DIR = ROOT / "results" / "model_development" / "step20c_b_real_loss_integration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261225
MAX_SLICES = 2  # Small real-bag subset for the 2 GB GPU.
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
KL_WEIGHT = 0.1
GRAD_CLIP_NORM = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TESTS = []

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def record(name, passed, detail=""):
    item = {"test": name, "status": "PASS" if bool(passed) else "FAIL", "detail": str(detail)}
    TESTS.append(item)
    print(f"{item['status']} | {name}" + (f" | {detail}" if detail else ""))


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_memory():
    if not torch.cuda.is_available():
        return {"allocated_mb": None, "reserved_mb": None, "peak_allocated_mb": None}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 2),
    }


def finite(t):
    return bool(torch.isfinite(t).all().item())


def load_architecture():
    if not MODEL_SCRIPT.exists():
        raise FileNotFoundError(f"Missing Step 20A script: {MODEL_SCRIPT}")
    spec = spec_from_file_location("step20a_ecd_mil", MODEL_SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def choose_real_bag():
    if not BAG_DIR.exists():
        raise FileNotFoundError(f"Missing bag directory: {BAG_DIR}")
    for path in sorted(BAG_DIR.glob("*_bag.npz")):
        with np.load(path, allow_pickle=False) as data:
            if not {"images", "label", "patient_id", "cohort"}.issubset(data.files):
                continue
            cohort = str(np.asarray(data["cohort"]).item())
            label = int(np.asarray(data["label"]).item())
            images = np.asarray(data["images"])
            if cohort not in {"CPTAC-PDA", "TCIA-Pancreas-CT"} or label not in (0, 1):
                continue
            if images.ndim != 4 or tuple(images.shape[1:]) != (1, 224, 224):
                continue
            if images.shape[0] == 0 or not np.isfinite(images).all():
                continue
            ids = np.unique(np.linspace(0, len(images)-1, min(MAX_SLICES, len(images)), dtype=int))
            return {
                "path": path,
                "images": np.asarray(images[ids], dtype=np.float32),
                "label": label,
                "patient_id": str(np.asarray(data["patient_id"]).item()),
                "cohort": cohort,
                "original_bag_length": int(len(images)),
                "selected_indices": ids.tolist(),
            }
    raise RuntimeError("No valid primary-cohort patient bag found.")


def gradient_report(model):
    groups = {
        "resnet_encoder": model.encoder,
        "gated_attention": nn.ModuleList([model.attention_v, model.attention_u, model.attention_w]),
        "slice_evidence_head": model.evidence_head,
    }
    result = {}
    for name, module in groups.items():
        params = [p for p in module.parameters() if p.requires_grad]
        grads = [p.grad for p in params if p.grad is not None]
        norm = math.sqrt(sum(float(torch.sum(g.detach()**2).item()) for g in grads)) if grads else 0.0
        result[name] = {
            "parameter_tensors": len(params),
            "gradient_tensors": len(grads),
            "all_parameters_have_gradients": len(grads) == len(params),
            "gradients_finite": all(finite(g) for g in grads),
            "gradient_l2_norm": norm,
        }
    return result


def main():
    print("\nECD-MIL STEP 20C-B: REAL BAG + REAL MODEL-TO-LOSS INTEGRATION")
    print("=" * 78)
    print(f"PyTorch: {torch.__version__} | Device: {DEVICE}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} | VRAM: {p.total_memory / 2**30:.2f} GB")

    arch = load_architecture()
    record("step20a_import", hasattr(arch, "ECDMILResNet18") and hasattr(arch, "evidential_loss"))

    patient = choose_real_bag()
    x = torch.from_numpy(patient["images"]).to(DEVICE)
    label = patient["label"]
    print("\nREAL PATIENT BAG")
    print(f"File: {patient['path']}")
    print(f"Patient: {patient['patient_id']} | Cohort: {patient['cohort']} | Label: {label}")
    print(f"Original slices: {patient['original_bag_length']}")
    print(f"Selected indices: {patient['selected_indices']} | Input: {tuple(x.shape)}")
    record("real_patient_bag_loaded", x.ndim == 4 and tuple(x.shape[1:]) == (1, 224, 224) and finite(x),
           f"patient={patient['patient_id']}, shape={tuple(x.shape)}")
    record("real_patient_label_valid", label in (0, 1), f"label={label}")

    clear_memory()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Fresh random initialization; deliberately do not load the Step 20A
    # post-smoke-test checkpoint. No checkpoint is saved or overwritten.
    model = arch.ECDMILResNet18(encoder_chunk_size=1).to(DEVICE)
    model.train()
    parameter_count = sum(p.numel() for p in model.parameters())
    record("fresh_model_initialized", parameter_count == 11367619, f"parameters={parameter_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    optimizer.zero_grad(set_to_none=True)

    output = model(x)
    required = {"probability", "alpha", "alpha_sum", "positive_evidence", "negative_evidence",
                "total_evidence", "insufficiency", "attention", "slice_evidence", "features", "conflict"}
    missing = sorted(required - set(output))
    tensor_outputs = [v for v in output.values() if torch.is_tensor(v)]
    record("real_ct_forward_pass", not missing and all(finite(v) for v in tensor_outputs),
           f"missing={missing}, slices={x.shape[0]}")
    att_sum = float(output["attention"].sum().detach().item())
    prob_sum = float(output["probability"].sum().detach().item())
    record("attention_probability_normalized", abs(att_sum-1) < 1e-5 and abs(prob_sum-1) < 1e-5,
           f"attention_sum={att_sum:.8f}, probability_sum={prob_sum:.8f}")
    record("dirichlet_parameters_valid", bool(torch.all(output["alpha"] >= 1).item()) and finite(output["alpha"]),
           f"alpha={output['alpha'].detach().cpu().tolist()}")

    loss_parts = arch.evidential_loss(output["alpha"], label, kl_weight=KL_WEIGHT)
    loss = loss_parts["total"]
    record("real_evidential_loss_finite",
           finite(loss) and finite(loss_parts["expected_ce"]) and finite(loss_parts["kl"]),
           f"total={loss.item():.8f}, CE={loss_parts['expected_ce'].item():.8f}, "
           f"KL={loss_parts['kl'].item():.8f}, label={label}")

    loss.backward()
    grad_report = gradient_report(model)
    for name, info in grad_report.items():
        record(f"{name}_gradient_flow",
               info["gradient_tensors"] > 0 and info["gradients_finite"] and info["gradient_l2_norm"] > 0,
               f"gradient_tensors={info['gradient_tensors']}/{info['parameter_tensors']}, "
               f"l2={info['gradient_l2_norm']:.8e}")

    all_grads = [p.grad for p in model.parameters() if p.grad is not None]
    global_norm = math.sqrt(sum(float(torch.sum(g.detach()**2).item()) for g in all_grads)) if all_grads else 0.0
    record("complete_model_gradients_finite_nonzero",
           bool(all_grads) and all(finite(g) for g in all_grads) and global_norm > 0,
           f"gradient_tensors={len(all_grads)}, global_l2={global_norm:.8e}")

    before = {
        "encoder": next(model.encoder.parameters()).detach().clone(),
        "attention": model.attention_v.weight.detach().clone(),
        "evidence": model.evidence_head[-1].weight.detach().clone(),
    }
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
    optimizer.step()
    after = {
        "encoder": next(model.encoder.parameters()).detach(),
        "attention": model.attention_v.weight.detach(),
        "evidence": model.evidence_head[-1].weight.detach(),
    }
    updates = {k: float(torch.norm(after[k]-before[k]).item()) for k in before}
    for name, value in updates.items():
        record(f"{name}_optimizer_update", math.isfinite(value) and value > 0, f"update_l2={value:.8e}")

    memory = gpu_memory()
    print(f"\nGPU memory: {memory}")

    summary = {
        "step": "20C-B",
        "purpose": "Real patient bag and model-to-evidential-loss integration validation",
        "dataset_used": True,
        "training_run": False,
        "checkpoint_loaded": False,
        "checkpoint_saved": False,
        "original_data_modified": False,
        "folds_modified": False,
        "patient": {
            "bag_path": str(patient["path"]), "patient_id": patient["patient_id"],
            "cohort": patient["cohort"], "label": label,
            "original_bag_length": patient["original_bag_length"],
            "selected_slice_indices": patient["selected_indices"],
            "input_shape": list(x.shape),
        },
        "configuration": {
            "max_slices": MAX_SLICES, "encoder_chunk_size": 1,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "kl_weight": KL_WEIGHT, "gradient_clip_norm": GRAD_CLIP_NORM, "seed": SEED,
        },
        "model_outputs": {
            "probability": output["probability"].detach().cpu().tolist(),
            "alpha": output["alpha"].detach().cpu().tolist(),
            "positive_evidence": float(output["positive_evidence"].detach().item()),
            "negative_evidence": float(output["negative_evidence"].detach().item()),
            "total_evidence": float(output["total_evidence"].detach().item()),
            "insufficiency": float(output["insufficiency"].detach().item()),
            "conflict": float(output["conflict"].detach().item()),
            "attention": output["attention"].detach().cpu().tolist(),
        },
        "loss": {
            "total": float(loss.detach().item()),
            "expected_ce": float(loss_parts["expected_ce"].detach().item()),
            "kl": float(loss_parts["kl"].detach().item()),
        },
        "gradient_report": grad_report,
        "global_gradient_l2": global_norm,
        "optimizer_update_l2": updates,
        "gpu_memory": memory,
        "tests": TESTS,
        "total_checks": len(TESTS),
        "passed": sum(t["status"] == "PASS" for t in TESTS),
        "failed": sum(t["status"] == "FAIL" for t in TESTS),
    }
    summary["status"] = "REAL_LOSS_INTEGRATION_PASSED" if summary["failed"] == 0 else "REVIEW_REQUIRED"
    summary_path = OUTPUT_DIR / "step20c_b_real_loss_integration_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 78)
    print("STEP 20C-B FINAL SUMMARY")
    print("=" * 78)
    print(f"Total checks: {summary['total_checks']} | Passed: {summary['passed']} | Failed: {summary['failed']}")
    print(f"Status: {summary['status']}")
    print(f"Summary: {summary_path}")
    print("One real patient bag and one in-memory optimizer update only.")
    print("This does not establish full-bag memory feasibility or model performance.")

    optimizer.zero_grad(set_to_none=True)
    del optimizer, model, output, loss_parts, loss, x
    clear_memory()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSTEP 20C-B ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
