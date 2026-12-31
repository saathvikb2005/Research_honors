
from pathlib import Path
import importlib.util
import json
import gc
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split


# ============================================================
# STEP 21K — VALIDATION-ONLY INFERENCE
# No training. No checkpoint modification.
# ============================================================

ROOT = Path(__file__).resolve().parent

BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

FOLD_FILE = (
    ROOT / "results" / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

AAM_MANIFEST = (
    ROOT / "results" / "model_development"
    / "step21_aam_mil" / "step21f_training_preflight"
    / "step21f_training_manifest.csv"
)

ECD_SCRIPT = ROOT / "20K_R_train_ecd_mil_v2_corrected.py"

ECD_CHECKPOINT_DIR = (
    ROOT / "results" / "model_development"
    / "step20k_r_corrected_ecd_mil_v2_retraining"
)

AAM_CHECKPOINT_DIR = (
    ROOT / "results" / "model_development"
    / "step21_aam_mil" / "step21g_training"
    / "checkpoints"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step21_aam_mil"
    / "step21k_validation_inference"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
FOLDS = [1, 2, 3, 4, 5]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if DEVICE.type != "cuda":
    raise RuntimeError("CUDA is required for this inference run.")

torch.set_num_threads(2)


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 2. LOAD ORIGINAL ECD TRAINING MODULE
# Reuses its exact architecture and inference functions.
# ============================================================

def load_ecd_module():

    if not ECD_SCRIPT.exists():
        raise FileNotFoundError(ECD_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "ecd_original_training_module",
        ECD_SCRIPT
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# ============================================================
# 3. AAM-MIL ARCHITECTURE
# Exact architecture from the original 21G script.
# ============================================================

FEATURE_DIM = 128
MIL_HIDDEN = 64
DROPOUT = 0.25
NUM_CLASSES = 2
CHUNK_SIZE = 4


class AAMMIL(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Conv2d(
                1, 16, kernel_size=3,
                stride=2, padding=1
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                16, 32, kernel_size=3,
                stride=2, padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                32, 64, kernel_size=3,
                stride=2, padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                64, FEATURE_DIM, kernel_size=3,
                stride=2, padding=1
            ),
            nn.BatchNorm2d(FEATURE_DIM),
            nn.ReLU(inplace=True)
        )

        self.spatial_attention = nn.Conv2d(
            FEATURE_DIM, 1, kernel_size=1
        )

        self.position_encoder = nn.Sequential(
            nn.Linear(1, FEATURE_DIM // 2),
            nn.ReLU(inplace=True),
            nn.Linear(FEATURE_DIM // 2, FEATURE_DIM)
        )

        self.feature_norm = nn.LayerNorm(FEATURE_DIM)

        self.attention_tanh = nn.Linear(
            FEATURE_DIM, MIL_HIDDEN
        )

        self.attention_sigmoid = nn.Linear(
            FEATURE_DIM, MIL_HIDDEN
        )

        self.attention_score = nn.Linear(
            MIL_HIDDEN, 1
        )

        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(FEATURE_DIM, NUM_CLASSES)
        )

    def _encode_chunk(self, images):

        feature_map = self.encoder(images)

        batch, channels, height, width = feature_map.shape

        spatial_logits = self.spatial_attention(
            feature_map
        ).reshape(batch, -1)

        spatial_weights = torch.softmax(
            spatial_logits, dim=1
        )

        flattened = feature_map.reshape(
            batch, channels, -1
        )

        pooled = torch.sum(
            flattened * spatial_weights.unsqueeze(1),
            dim=2
        )

        return pooled, spatial_weights

    def forward(self, images, positions):

        feature_chunks = []

        for start in range(0, images.shape[0], CHUNK_SIZE):

            end = min(start + CHUNK_SIZE, images.shape[0])

            pooled, _ = self._encode_chunk(
                images[start:end]
            )

            feature_chunks.append(pooled)

        slice_features = torch.cat(
            feature_chunks, dim=0
        )

        position_features = self.position_encoder(
            positions.reshape(-1, 1)
        )

        slice_features = self.feature_norm(
            slice_features + position_features
        )

        gated = (
            torch.tanh(self.attention_tanh(slice_features))
            *
            torch.sigmoid(self.attention_sigmoid(slice_features))
        )

        attention_logits = self.attention_score(
            gated
        ).squeeze(-1)

        slice_attention = torch.softmax(
            attention_logits, dim=0
        )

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
            "slice_attention": slice_attention
        }


# ============================================================
# 4. LOAD AND VERIFY AAM PATIENT BAGS
# ============================================================

def load_aam_bag_paths():

    bag_paths = {}

    for path in sorted(BAG_DIR.glob("*_bag.npz")):

        with np.load(path, allow_pickle=False) as data:
            patient_id = str(data["patient_id"].item())

        if patient_id in bag_paths:
            raise RuntimeError(
                f"Duplicate bag: {patient_id}"
            )

        bag_paths[patient_id] = path

    if len(bag_paths) != 122:
        raise RuntimeError(
            f"Expected 122 bags; found {len(bag_paths)}"
        )

    return bag_paths


def load_aam_patient(patient_id, bag_paths):

    with np.load(
        bag_paths[patient_id],
        allow_pickle=False
    ) as data:

        images = np.asarray(
            data["images"], dtype=np.float32
        )

        indices = np.asarray(
            data["slice_indices"], dtype=np.float32
        )

        label = int(data["label"].item())

    if not np.isfinite(images).all():
        raise ValueError(
            f"Non-finite images: {patient_id}"
        )

    if len(images) != len(indices) or len(images) == 0:
        raise ValueError(
            f"Invalid bag: {patient_id}"
        )

    minimum = float(indices.min())
    maximum = float(indices.max())

    if maximum > minimum:
        positions = (
            (indices - minimum) /
            (maximum - minimum)
        )
    else:
        positions = np.linspace(
            0.0, 1.0, len(indices),
            dtype=np.float32
        )

    images = torch.from_numpy(
        np.ascontiguousarray(images)
    ).to(DEVICE)

    positions = torch.from_numpy(
        np.ascontiguousarray(
            positions.astype(np.float32)
        )
    ).to(DEVICE)

    return images, positions, label


# ============================================================
# 5. AAM VALIDATION INFERENCE
# ============================================================

@torch.inference_mode()
def predict_aam_validation(
    model,
    patient_ids,
    labels,
    bag_paths,
    fold
):

    model.eval()
    records = []

    for index, patient_id in enumerate(patient_ids, 1):

        images, positions, label = load_aam_patient(
            patient_id, bag_paths
        )

        if label != int(labels[patient_id]):
            raise RuntimeError(
                f"AAM label mismatch: {patient_id}"
            )

        output = model(images, positions)

        probabilities = (
            output["probabilities"][0]
            .detach().cpu().numpy()
        )

        attention = (
            output["slice_attention"]
            .detach().cpu().numpy()
        )

        entropy = float(
            -np.sum(
                probabilities *
                np.log(np.clip(probabilities, 1e-12, 1.0))
            )
        )

        records.append({

            "fold": fold,
            "patient_id": patient_id,
            "label": label,

            "prediction": int(np.argmax(probabilities)),

            "probability_negative": float(probabilities[0]),
            "probability_positive": float(probabilities[1]),

            "entropy": entropy,

            "max_slice_attention": float(attention.max()),

            "num_slices_evaluated": int(len(images))
        })

        del images, positions, output

        if index % 5 == 0 or index == len(patient_ids):
            print(
                f"AAM fold {fold}: "
                f"{index}/{len(patient_ids)} validation patients"
            )

    return records


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("STEP 21K — VALIDATION-ONLY INFERENCE")
    print("=" * 75)

    print("Device:", DEVICE)
    print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # Load ECD original training module
    # --------------------------------------------------------

    ecd = load_ecd_module()

    architecture = ecd.load_architecture()

    bag_index = ecd.load_bag_index()

    preserved_folds = ecd.load_preserved_folds(
        bag_index
    )

    # --------------------------------------------------------
    # Load AAM manifest
    # --------------------------------------------------------

    if not AAM_MANIFEST.exists():
        raise FileNotFoundError(AAM_MANIFEST)

    aam_manifest = pd.read_csv(AAM_MANIFEST)

    aam_manifest["patient_id"] = (
        aam_manifest["patient_id"].astype(str)
    )

    aam_manifest["fold"] = (
        aam_manifest["fold"].astype(int)
    )

    aam_manifest["label"] = (
        aam_manifest["label"].astype(int)
    )

    aam_manifest["role"] = (
        aam_manifest["role"].astype(str)
        .str.strip().str.lower()
    )

    required_roles = {"train", "validation", "test"}

    if not required_roles.issubset(
        set(aam_manifest["role"].unique())
    ):
        raise RuntimeError(
            "AAM manifest does not contain train, validation and test roles."
        )

    bag_paths = load_aam_bag_paths()

    if set(aam_manifest["patient_id"]) != set(bag_paths):
        raise RuntimeError(
            "AAM manifest and patient bags do not match."
        )

    all_ecd_records = []
    all_aam_records = []
    fold_audit = []

    # --------------------------------------------------------
    # Process each fold
    # --------------------------------------------------------

    for fold in FOLDS:

        print("\n" + "=" * 75)
        print(f"VALIDATION INFERENCE — FOLD {fold}")
        print("=" * 75)

        # ====================================================
        # ECD: RECONSTRUCT EXACT ORIGINAL VALIDATION SPLIT
        # ====================================================

        fold_df = preserved_folds[
            preserved_folds["fold"] == fold
        ].copy()

        train_ids = fold_df.loc[
            fold_df["role"] == "train",
            "patient_id"
        ].tolist()

        test_ids = fold_df.loc[
            fold_df["role"] == "test",
            "patient_id"
        ].tolist()

        train_patients = [
            bag_index[x] for x in train_ids
        ]

        train_labels = [
            p["label"] for p in train_patients
        ]

        training_seed = SEED + fold

        _, ecd_validation = train_test_split(
            train_patients,
            test_size=0.15,
            random_state=training_seed,
            stratify=train_labels
        )

        ecd_validation_ids = {
            p["patient_id"] for p in ecd_validation
        }

        if ecd_validation_ids & set(test_ids):
            raise RuntimeError(
                f"ECD validation/test overlap in fold {fold}"
            )

        # Load existing ECD best checkpoint.
        ecd_checkpoint_path = (
            ECD_CHECKPOINT_DIR
            / f"fold_{fold}"
            / "best_model.pt"
        )

        if not ecd_checkpoint_path.exists():
            raise FileNotFoundError(
                ecd_checkpoint_path
            )

        ecd_model = ecd.create_model(architecture)

        ecd_checkpoint = torch.load(
            ecd_checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        ecd_model.load_state_dict(
            ecd_checkpoint["model_state_dict"],
            strict=True
        )

        ecd_model.eval()

        ecd_records = ecd.predict_patients(
            ecd_model,
            ecd_validation,
            fold
        )

        all_ecd_records.extend(ecd_records)

        ecd_validation_path = (
            OUTPUT_DIR /
            f"ecd_fold_{fold}_validation_predictions.csv"
        )

        pd.DataFrame(ecd_records).to_csv(
            ecd_validation_path,
            index=False
        )

        del ecd_model, ecd_checkpoint
        clear_memory()

        # ====================================================
        # AAM: USE ORIGINAL EXPLICIT VALIDATION MANIFEST
        # ====================================================

        aam_fold = aam_manifest[
            aam_manifest["fold"] == fold
        ].copy()

        aam_train_ids = set(
            aam_fold.loc[
                aam_fold["role"] == "train",
                "patient_id"
            ]
        )

        aam_validation_ids = aam_fold.loc[
            aam_fold["role"] == "validation",
            "patient_id"
        ].tolist()

        aam_test_ids = set(
            aam_fold.loc[
                aam_fold["role"] == "test",
                "patient_id"
            ]
        )

        if (
            aam_train_ids & set(aam_validation_ids)
            or aam_train_ids & aam_test_ids
            or set(aam_validation_ids) & aam_test_ids
        ):
            raise RuntimeError(
                f"AAM partition overlap in fold {fold}"
            )

        aam_labels = dict(
            zip(
                aam_fold["patient_id"],
                aam_fold["label"]
            )
        )

        # Load existing AAM best checkpoint.
        aam_checkpoint_path = (
            AAM_CHECKPOINT_DIR
            / f"aam_mil_fold_{fold}_best.pt"
        )

        if not aam_checkpoint_path.exists():
            raise FileNotFoundError(
                aam_checkpoint_path
            )

        aam_model = AAMMIL().to(DEVICE)

        aam_checkpoint = torch.load(
            aam_checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

        aam_model.load_state_dict(
            aam_checkpoint["model_state_dict"],
            strict=True
        )

        aam_model.eval()

        aam_records = predict_aam_validation(
            aam_model,
            aam_validation_ids,
            aam_labels,
            bag_paths,
            fold
        )

        all_aam_records.extend(aam_records)

        aam_validation_path = (
            OUTPUT_DIR /
            f"aam_fold_{fold}_validation_predictions.csv"
        )

        pd.DataFrame(aam_records).to_csv(
            aam_validation_path,
            index=False
        )

        del aam_model, aam_checkpoint
        clear_memory()

        # ====================================================
        # FOLD AUDIT
        # ====================================================

        ecd_set = set(ecd_validation_ids)
        aam_set = set(aam_validation_ids)

        fold_audit.append({

            "fold": fold,

            "ecd_validation_count": len(ecd_set),
            "aam_validation_count": len(aam_set),

            "ecd_validation_positive": sum(
                bag_index[x]["label"] == 1
                for x in ecd_set
            ),

            "ecd_validation_negative": sum(
                bag_index[x]["label"] == 0
                for x in ecd_set
            ),

            "aam_validation_positive": sum(
                aam_labels[x] == 1
                for x in aam_set
            ),

            "aam_validation_negative": sum(
                aam_labels[x] == 0
                for x in aam_set
            ),

            "identical_validation_patients": (
                ecd_set == aam_set
            ),

            "common_validation_patients": len(
                ecd_set & aam_set
            ),

            "ecd_outer_test_count": len(test_ids),
            "aam_outer_test_count": len(aam_test_ids),

            "ecd_validation_test_overlap": len(
                ecd_set & set(test_ids)
            ),

            "aam_validation_test_overlap": len(
                aam_set & aam_test_ids
            )
        })

        print("\nFold audit:")
        print(json.dumps(fold_audit[-1], indent=4))

    # ========================================================
    # FINAL VALIDATION OUTPUTS
    # ========================================================

    ecd_df = pd.DataFrame(all_ecd_records)
    aam_df = pd.DataFrame(all_aam_records)

    ecd_df.to_csv(
        OUTPUT_DIR / "ecd_all_folds_validation_predictions.csv",
        index=False
    )

    aam_df.to_csv(
        OUTPUT_DIR / "aam_all_folds_validation_predictions.csv",
        index=False
    )

    audit_df = pd.DataFrame(fold_audit)

    audit_df.to_csv(
        OUTPUT_DIR / "step21k_fold_validation_audit.csv",
        index=False
    )

    # ========================================================
    # CORRECTED INTEGRITY CHECKS
    # ========================================================

    # A patient may legitimately appear in validation in more
    # than one outer fold. Check uniqueness using both columns.

    if ecd_df.duplicated(
        subset=["fold", "patient_id"]
    ).any():
        raise RuntimeError(
            "Duplicate ECD validation prediction within the same fold."
        )

    if aam_df.duplicated(
        subset=["fold", "patient_id"]
    ).any():
        raise RuntimeError(
            "Duplicate AAM validation prediction within the same fold."
        )

    # Match only the same patient in the same fold.
    # Matching on patient_id alone would create cross-fold matches.

    common = ecd_df.merge(
        aam_df,
        on=["fold", "patient_id"],
        suffixes=("_ecd", "_aam"),
        validate="one_to_one"
    )

    if not (
        common["label_ecd"] == common["label_aam"]
    ).all():
        raise RuntimeError(
            "Label mismatch between model validation predictions."
        )

    print("\nValidation integrity checks:")
    print(f"ECD validation records: {len(ecd_df)}")
    print(f"AAM validation records: {len(aam_df)}")
    print(f"Common fold-patient records: {len(common)}")
    print("No duplicate patient-fold records: PASS")
    print("Common-patient label agreement: PASS")

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    summary = {

        "step": "21K",
        "purpose": "Validation-only inference using existing checkpoints",

        "training_performed": False,
        "checkpoints_modified": False,
        "outer_test_predictions_modified": False,

        "ecd_validation_predictions": len(ecd_df),
        "aam_validation_predictions": len(aam_df),

        "common_validation_patients": len(common),

        "fold_audit": fold_audit,

        "output_directory": str(OUTPUT_DIR),

        "status": "COMPLETED"
    }

    with open(
        OUTPUT_DIR / "step21k_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    print("\n" + "=" * 75)
    print("STEP 21K COMPLETED")
    print("=" * 75)

    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
