
from pathlib import Path
import importlib.util
import json
import gc

import numpy as np
import pandas as pd
import torch


# ============================================================
# STEP 20G-D
# COMPONENT AND EVIDENCE DIRECTION ANALYSIS
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MODEL_FILE = ROOT / "20A_ecd_mil_resnet18.py"

BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

TRAIN_DIR = (
    ROOT / "results" / "model_development"
    / "step20d_ecd_mil_training"
)

FOLD_FILE = (
    ROOT / "results" / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step20g_d_component_evidence_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

AMP_ENABLED = DEVICE.type == "cuda"


# ============================================================
# 1. ENVIRONMENT
# ============================================================

print("\n" + "=" * 75)
print("STEP 20G-D | ENVIRONMENT")
print("=" * 75)

print("Device:", DEVICE)
print("AMP:", AMP_ENABLED)

for path in [MODEL_FILE, BAG_DIR, TRAIN_DIR, FOLD_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)


# ============================================================
# 2. IMPORT MODEL
# ============================================================

spec = importlib.util.spec_from_file_location(
    "ecd_mil_model",
    MODEL_FILE
)

if spec is None or spec.loader is None:
    raise RuntimeError("Could not load model module.")

model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_module)

if not hasattr(model_module, "ECDMILResNet18"):
    raise AttributeError(
        "ECDMILResNet18 not found in model module."
    )

print("Model architecture imported.")


# ============================================================
# 3. LOAD PRESERVED FOLDS
# ============================================================

fold_df = pd.read_csv(FOLD_FILE)

test_df = fold_df[
    fold_df["role"].astype(str).str.lower() == "test"
].copy()

if test_df["patient_id"].nunique() != 122:
    raise ValueError("Expected 122 unique held-out patients.")

print("Held-out patients:", len(test_df))


# ============================================================
# 4. MODEL AND CHECKPOINT UTILITIES
# ============================================================

def create_model():
    model = model_module.ECDMILResNet18(
        encoder_chunk_size=1
    )
    return model.to(DEVICE)


def load_model(fold, checkpoint_type):

    fold_dir = TRAIN_DIR / f"fold_{fold}"

    filename = (
        "best_model.pt"
        if checkpoint_type == "best"
        else "last_training_state.pt"
    )

    path = fold_dir / filename

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    return model, checkpoint


def load_bag(patient_id):

    path = BAG_DIR / f"{patient_id}_bag.npz"

    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        images = np.asarray(
            data["images"],
            dtype=np.float32
        )

    if images.ndim != 4:
        raise ValueError(
            f"Unexpected bag dimensions: {patient_id}, {images.shape}"
        )

    if images.shape[1:] != (1, 224, 224):
        raise ValueError(
            f"Unexpected bag shape: {patient_id}, {images.shape}"
        )

    if not np.isfinite(images).all():
        raise ValueError(
            f"Non-finite input: {patient_id}"
        )

    return torch.from_numpy(images).to(DEVICE)


# ============================================================
# 5. DISCOVER MODEL COMPONENTS
# ============================================================

print("\n" + "=" * 75)
print("MODEL COMPONENT DISCOVERY")
print("=" * 75)

reference_model = create_model()

module_rows = []

for name, module in reference_model.named_modules():

    if name == "":
        continue

    module_rows.append({
        "module_name": name,
        "module_type": type(module).__name__,
        "parameter_count": sum(
            p.numel() for p in module.parameters(recurse=False)
        ),
        "direct_trainable_parameters": sum(
            p.numel()
            for p in module.parameters(recurse=False)
            if p.requires_grad
        ),
    })

module_df = pd.DataFrame(module_rows)

module_df.to_csv(
    OUTPUT_DIR / "model_module_inventory.csv",
    index=False
)

print(module_df.to_string(index=False))

print("\nState dictionary key prefixes:")

state_keys = list(reference_model.state_dict().keys())

prefix_counts = {}

for key in state_keys:

    prefix = key.split(".")[0]

    prefix_counts[prefix] = (
        prefix_counts.get(prefix, 0) + 1
    )

for prefix, count in sorted(prefix_counts.items()):
    print(f"{prefix}: {count} state tensors")

del reference_model
gc.collect()


# ============================================================
# 6. CHECKPOINT PARAMETER DIFFERENCES BY COMPONENT
# ============================================================

print("\n" + "=" * 75)
print("PARAMETER CHANGE BY COMPONENT")
print("=" * 75)

parameter_rows = []

for fold in range(1, 6):

    fold_dir = TRAIN_DIR / f"fold_{fold}"

    best = torch.load(
        fold_dir / "best_model.pt",
        map_location="cpu",
        weights_only=True
    )["model_state_dict"]

    last = torch.load(
        fold_dir / "last_training_state.pt",
        map_location="cpu",
        weights_only=True
    )["model_state_dict"]

    component_stats = {}

    for key in sorted(set(best) & set(last)):

        a = best[key]
        b = last[key]

        if not torch.is_tensor(a) or not torch.is_tensor(b):
            continue

        if a.shape != b.shape:
            continue

        if not (a.is_floating_point() or a.is_complex()):
            continue

        component = key.split(".")[0]

        a = a.detach().float()
        b = b.detach().float()

        delta = torch.linalg.vector_norm(a - b).item()
        best_norm = torch.linalg.vector_norm(a).item()
        last_norm = torch.linalg.vector_norm(b).item()

        if component not in component_stats:
            component_stats[component] = {
                "delta_sq": 0.0,
                "best_sq": 0.0,
                "last_sq": 0.0,
                "tensor_count": 0,
                "changed_tensors": 0,
            }

        stats = component_stats[component]

        stats["delta_sq"] += delta ** 2
        stats["best_sq"] += best_norm ** 2
        stats["last_sq"] += last_norm ** 2
        stats["tensor_count"] += 1

        if delta > 0:
            stats["changed_tensors"] += 1

    for component, stats in component_stats.items():

        parameter_rows.append({
            "fold": fold,
            "component": component,
            "tensor_count": stats["tensor_count"],
            "changed_tensors": stats["changed_tensors"],
            "best_parameter_norm": np.sqrt(stats["best_sq"]),
            "last_parameter_norm": np.sqrt(stats["last_sq"]),
            "parameter_delta_norm": np.sqrt(stats["delta_sq"]),
            "relative_parameter_change": (
                np.sqrt(stats["delta_sq"])
                / max(np.sqrt(stats["best_sq"]), 1e-12)
            ),
        })

    del best, last


parameter_df = pd.DataFrame(parameter_rows)

parameter_df.to_csv(
    OUTPUT_DIR / "component_parameter_changes.csv",
    index=False
)

print(parameter_df.to_string(index=False))


# ============================================================
# 7. RECURSIVE OUTPUT INSPECTION
# ============================================================

def describe_output(value, prefix="output"):

    records = []

    if torch.is_tensor(value):

        tensor = value.detach().float()

        records.append({
            "name": prefix,
            "type": "tensor",
            "shape": str(tuple(value.shape)),
            "mean": float(tensor.mean().cpu()),
            "std": float(tensor.std().cpu()),
            "minimum": float(tensor.min().cpu()),
            "maximum": float(tensor.max().cpu()),
            "finite": bool(torch.isfinite(tensor).all().item()),
        })

    elif isinstance(value, dict):

        for key, item in value.items():

            records.extend(
                describe_output(
                    item,
                    f"{prefix}.{key}"
                )
            )

    elif isinstance(value, (list, tuple)):

        for index, item in enumerate(value):

            records.extend(
                describe_output(
                    item,
                    f"{prefix}[{index}]"
                )
            )

    else:

        records.append({
            "name": prefix,
            "type": type(value).__name__,
            "shape": None,
            "mean": None,
            "std": None,
            "minimum": None,
            "maximum": None,
            "finite": None,
        })

    return records


# ============================================================
# 8. CAPTURE INTERMEDIATE MODULE OUTPUTS
# ============================================================

def capture_module_outputs(model, bag):

    captured = {}
    handles = []

    def make_hook(name):

        def hook(module, inputs, output):

            if torch.is_tensor(output):

                tensor = output.detach().float()

                captured[name] = {
                    "shape": str(tuple(tensor.shape)),
                    "mean": float(tensor.mean().cpu()),
                    "std": float(tensor.std().cpu()),
                    "minimum": float(tensor.min().cpu()),
                    "maximum": float(tensor.max().cpu()),
                    "finite": bool(
                        torch.isfinite(tensor).all().item()
                    ),
                }

            elif isinstance(output, (tuple, list)):

                for index, item in enumerate(output):

                    if torch.is_tensor(item):

                        tensor = item.detach().float()

                        captured[
                            f"{name}[{index}]"
                        ] = {
                            "shape": str(tuple(tensor.shape)),
                            "mean": float(tensor.mean().cpu()),
                            "std": float(tensor.std().cpu()),
                            "minimum": float(tensor.min().cpu()),
                            "maximum": float(tensor.max().cpu()),
                            "finite": bool(
                                torch.isfinite(tensor).all().item()
                            ),
                        }

        return hook

    for name, module in model.named_modules():

        if name == "":
            continue

        if len(list(module.children())) == 0:

            handles.append(
                module.register_forward_hook(
                    make_hook(name)
                )
            )

    try:

        with torch.inference_mode():

            if AMP_ENABLED:

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):
                    output = model(bag)

            else:
                output = model(bag)

    finally:

        for handle in handles:
            handle.remove()

    return output, captured


# ============================================================
# 9. SELECT DIAGNOSTIC PATIENTS
# ============================================================

print("\n" + "=" * 75)
print("SELECTING DIAGNOSTIC PATIENTS")
print("=" * 75)

# One positive and one negative held-out patient per fold.
# This provides a compact paired component comparison.

diagnostic_rows = []

for fold in range(1, 6):

    fold_test = test_df[
        test_df["fold"] == fold
    ]

    for label in [1, 0]:

        candidates = fold_test[
            fold_test["label"] == label
        ].sort_values("patient_id")

        if len(candidates) == 0:
            raise ValueError(
                f"No label {label} patient in Fold {fold}"
            )

        selected = candidates.iloc[0]

        diagnostic_rows.append({
            "fold": fold,
            "patient_id": str(selected["patient_id"]),
            "label": int(selected["label"]),
            "cohort": selected["cohort"],
        })

diagnostic_df = pd.DataFrame(diagnostic_rows)

diagnostic_df.to_csv(
    OUTPUT_DIR / "selected_diagnostic_patients.csv",
    index=False
)

print(diagnostic_df.to_string(index=False))


# ============================================================
# 10. RUN PAIRED INTERMEDIATE OUTPUT ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("CAPTURING COMPONENT OUTPUTS")
print("=" * 75)

intermediate_rows = []
model_output_rows = []

for _, patient in diagnostic_df.iterrows():

    fold = int(patient["fold"])
    patient_id = str(patient["patient_id"])

    print(
        f"\nFold {fold} | {patient_id} | "
        f"label={patient['label']}"
    )

    bag = load_bag(patient_id)

    for checkpoint_type in ["best", "last"]:

        model, checkpoint = load_model(
            fold,
            checkpoint_type
        )

        output, captured = capture_module_outputs(
            model,
            bag
        )

        print(
            f"  {checkpoint_type.upper()}: "
            f"{len(captured)} leaf module outputs captured"
        )

        # Save model's named forward outputs.
        output_records = describe_output(output)

        for record in output_records:

            model_output_rows.append({
                "fold": fold,
                "patient_id": patient_id,
                "label": int(patient["label"]),
                "checkpoint_type": checkpoint_type,
                **record,
            })

        # Save intermediate module summaries.
        for module_name, stats in captured.items():

            intermediate_rows.append({
                "fold": fold,
                "patient_id": patient_id,
                "label": int(patient["label"]),
                "checkpoint_type": checkpoint_type,
                "module_name": module_name,
                **stats,
            })

        del model, output, captured, checkpoint

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    del bag
    gc.collect()


# ============================================================
# 11. SAVE INTERMEDIATE OUTPUTS
# ============================================================

intermediate_df = pd.DataFrame(intermediate_rows)

model_outputs_df = pd.DataFrame(model_output_rows)

intermediate_df.to_csv(
    OUTPUT_DIR / "intermediate_module_output_statistics.csv",
    index=False
)

model_outputs_df.to_csv(
    OUTPUT_DIR / "model_forward_output_inventory.csv",
    index=False
)


# ============================================================
# 12. PAIRED MODULE OUTPUT COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("PAIRED MODULE OUTPUT COMPARISON")
print("=" * 75)

if len(intermediate_df) > 0:

    paired_modules = intermediate_df.pivot_table(
        index=[
            "fold",
            "patient_id",
            "label",
            "module_name",
        ],
        columns="checkpoint_type",
        values=[
            "mean",
            "std",
            "minimum",
            "maximum",
        ],
        aggfunc="first"
    )

    paired_modules.columns = [
        f"{metric}_{checkpoint}"
        for metric, checkpoint in paired_modules.columns
    ]

    paired_modules = paired_modules.reset_index()

    if (
        "mean_best" in paired_modules.columns
        and "mean_last" in paired_modules.columns
    ):

        paired_modules["mean_change_last_minus_best"] = (
            paired_modules["mean_last"]
            - paired_modules["mean_best"]
        )

    paired_modules.to_csv(
        OUTPUT_DIR / "paired_module_output_changes.csv",
        index=False
    )

    print(
        paired_modules.head(50).to_string(index=False)
    )


# ============================================================
# 13. PATIENT-LEVEL EVIDENCE COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("PATIENT-LEVEL EVIDENCE COMPARISON")
print("=" * 75)

evidence_rows = []

for _, row in model_outputs_df.iterrows():

    name = str(row["name"])

    if name == "output":
        continue

# Extract named fields from the original forward output
# inventory, including nested fields if present.

for fold in range(1, 6):

    for label in [0, 1]:

        subset = diagnostic_df[
            (diagnostic_df["fold"] == fold)
            & (diagnostic_df["label"] == label)
        ]

        if len(subset) != 1:
            continue

        patient_id = str(
            subset.iloc[0]["patient_id"]
        )

        for checkpoint_type in ["best", "last"]:

            match = model_outputs_df[
                (model_outputs_df["fold"] == fold)
                & (model_outputs_df["patient_id"] == patient_id)
                & (
                    model_outputs_df["checkpoint_type"]
                    == checkpoint_type
                )
            ]

            for _, output_row in match.iterrows():

                evidence_rows.append({
                    "fold": fold,
                    "patient_id": patient_id,
                    "label": label,
                    "checkpoint_type": checkpoint_type,
                    "output_name": output_row["name"],
                    "shape": output_row["shape"],
                    "mean": output_row["mean"],
                    "std": output_row["std"],
                    "minimum": output_row["minimum"],
                    "maximum": output_row["maximum"],
                })

evidence_df = pd.DataFrame(evidence_rows)

evidence_df.to_csv(
    OUTPUT_DIR / "diagnostic_forward_outputs.csv",
    index=False
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

summary = {
    "step": "20G-D",
    "description": (
        "ECD-MIL component parameter and intermediate output analysis"
    ),
    "device": str(DEVICE),
    "amp_enabled": bool(AMP_ENABLED),
    "diagnostic_patients": diagnostic_rows,
    "module_count": int(len(module_df)),
    "parameter_comparison_rows": int(len(parameter_df)),
    "intermediate_output_rows": int(len(intermediate_df)),
    "model_forward_output_rows": int(len(model_outputs_df)),
    "important_note": (
        "Intermediate output statistics are diagnostic summaries. "
        "They do not establish causal responsibility for model errors."
    ),
}

with open(
    OUTPUT_DIR / "step20gd_final_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, default=str)


# ============================================================
# 15. COMPLETION
# ============================================================

print("\n" + "=" * 75)
print("STEP 20G-D COMPLETED")
print("=" * 75)

print("Output directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    if path.is_file():
        print(" -", path.name)

print("\nNo training, threshold tuning, or checkpoint modification.")
print("Only diagnostic patients were used for intermediate captures.")
