# 21C_aam_mil_configuration.py

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

BAG_DIR = (
    ROOT / "results" / "model_development" /
    "step06_primary_cohort_v2" / "patient_bags"
)

OUT_DIR = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21c_configuration"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = OUT_DIR / "step21c_aam_mil_config.json"
REPORT_PATH = OUT_DIR / "step21c_compatibility_report.json"

# Model configuration
CONFIG = {
    "model_name": "AAM-MIL",
    "version": "1.0",
    "input": {
        "channels": 1,
        "height": 224,
        "width": 224,
        "variable_bag_length": True,
        "slice_position_encoding": True
    },
    "encoder": {
        "type": "lightweight_2d_cnn",
        "feature_dim": 128,
        "slice_chunk_size": 4
    },
    "spatial_attention": {
        "enabled": True,
        "type": "learned_feature_map_attention"
    },
    "mil": {
        "type": "gated_attention",
        "hidden_dim": 64
    },
    "classifier": {
        "num_classes": 2,
        "dropout": 0.25
    },
    "training": {
        "batch_size": 1,
        "cross_validation_folds": 5,
        "patient_level_splitting": True,
        "mixed_precision": False,
        "seed": 42
    },
    "interpretation": {
        "anatomical_masks_available": False,
        "supervised_segmentation": False,
        "spatial_attention_claim": (
            "Image-derived learned spatial attention; "
            "not segmentation or verified anatomical localization."
        )
    }
}

print("=" * 68)
print("STEP 21C - AAM-MIL CONFIGURATION AND INPUT COMPATIBILITY")
print("=" * 68)

files = sorted(BAG_DIR.glob("*.npz"))

if len(files) != 122:
    raise RuntimeError(
        f"Expected 122 patient bags, discovered {len(files)}."
    )

patients = []
errors = []
cohort_counts = {}
label_counts = {}
slice_counts = []

for i, path in enumerate(files, 1):
    try:
        with np.load(path, allow_pickle=False) as data:
            images = data["images"]
            patient_id = str(data["patient_id"].item())
            cohort = str(data["cohort"].item())
            label = int(data["label"].item())
            indices = data["slice_indices"]

        if images.ndim != 4:
            raise ValueError(f"Expected 4D images, got {images.shape}")

        if images.shape[1:] != (1, 224, 224):
            raise ValueError(f"Unexpected image shape: {images.shape}")

        if images.shape[0] < 1:
            raise ValueError("Empty patient bag")

        if not np.isfinite(images).all():
            raise ValueError("Non-finite image values")

        if label not in (0, 1):
            raise ValueError(f"Invalid binary label: {label}")

        if len(indices) != images.shape[0]:
            raise ValueError("Slice index count does not match image count")

        patients.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "label": label,
            "slices": int(images.shape[0])
        })

        cohort_counts[cohort] = cohort_counts.get(cohort, 0) + 1
        label_counts[str(label)] = label_counts.get(str(label), 0) + 1
        slice_counts.append(int(images.shape[0]))

        print(
            f"[{i}/{len(files)}] {patient_id}: "
            f"{images.shape[0]} slices | {cohort} | label={label}"
        )

    except Exception as exc:
        errors.append({
            "file": path.name,
            "error": str(exc)
        })
        print(f"[ERROR] {path.name}: {exc}")

patient_ids = [p["patient_id"] for p in patients]
duplicate_patient_ids = (
    len(patient_ids) - len(set(patient_ids))
)

report = {
    "step": "21C",
    "status": "COMPLETED" if not errors else "FAILED",
    "model": CONFIG["model_name"],
    "patients_checked": len(patients),
    "errors": errors,
    "duplicate_patient_ids": duplicate_patient_ids,
    "cohort_counts": cohort_counts,
    "label_counts": label_counts,
    "slice_count": {
        "minimum": min(slice_counts) if slice_counts else None,
        "maximum": max(slice_counts) if slice_counts else None,
        "mean": (
            float(np.mean(slice_counts))
            if slice_counts else None
        )
    },
    "input_compatibility": {
        "expected_shape_after_batch": "[N, 1, 224, 224]",
        "variable_bag_length_supported": True,
        "all_inputs_valid": len(errors) == 0,
        "all_patient_ids_unique": duplicate_patient_ids == 0
    },
    "source_label_confounding": (
        "Cohort and label are perfectly confounded in this dataset. "
        "All CPTAC-PDA patients are positive and all "
        "TCIA-Pancreas-CT patients are negative."
    )
}

with open(CONFIG_PATH, "w", encoding="utf-8") as f:
    json.dump(CONFIG, f, indent=4)

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 68)
print("STEP 21C SUMMARY")
print("=" * 68)
print(json.dumps(report, indent=4))
print("\nCONFIG:", CONFIG_PATH)
print("REPORT:", REPORT_PATH)

if errors or duplicate_patient_ids:
    raise RuntimeError(
        "Step 21C compatibility checks failed. Review the report."
    )

print("\nSTEP 21C COMPLETED SUCCESSFULLY")