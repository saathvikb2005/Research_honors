
# ============================================================
# STEP 21V - CLASS-BALANCED AAM-MIL TRAINING
#
# New experimental variant.
# Original STEP 21G files are never overwritten.
#
# Patient-level class-balanced sampling:
#   - Every negative training patient sampled once per epoch.
#   - Positive patients sampled with replacement to match
#     the number of negative patients.
#   - Ordinary cross-entropy loss (no class weights).
#
# Validation and outer testing:
#   - Original patient partitions preserved.
#   - All available slices used.
# ============================================================

from pathlib import Path
import json
import random
import gc
import time
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.checkpoint import checkpoint


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

BAG_DIR = (
    ROOT / "results" / "model_development" /
    "step06_primary_cohort_v2" / "patient_bags"
)

MANIFEST_PATH = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21f_training_preflight" /
    "step21f_training_manifest.csv"
)

OUT_DIR = (
    ROOT / "results" / "model_development" /
    "step21_aam_mil" / "step21v_class_balanced_training"
)

CHECKPOINT_DIR = OUT_DIR / "checkpoints"
LOG_DIR = OUT_DIR / "logs"
PREDICTION_DIR = OUT_DIR / "predictions"

for directory in (
    OUT_DIR, CHECKPOINT_DIR, LOG_DIR, PREDICTION_DIR
):
    directory.mkdir(parents=True, exist_ok=True)


SEED = 42

MAX_EPOCHS = 20
PATIENCE = 5

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4

MAX_TRAIN_SLICES = 32
CHUNK_SIZE = 4

FEATURE_DIM = 128
MIL_HIDDEN = 64
DROPOUT = 0.25
NUM_CLASSES = 2

GRADIENT_CLIP = 1.0

EXPECTED_PATIENTS = 122
EXPECTED_FOLDS = 5


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)

torch.set_num_threads(2)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. MODEL - SAME ARCHITECTURE AS STEP 21G
# ============================================================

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

        batch, channels, height, width = (
            feature_map.shape
        )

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

        return pooled

    def forward(self, images, positions):

        if images.ndim != 4:
            raise ValueError("Invalid image dimensions.")

        if images.shape[1:] != (1, 224, 224):
            raise ValueError("Invalid image shape.")

        if positions.shape[0] != images.shape[0]:
            raise ValueError("Position count mismatch.")

        feature_chunks = []

        for start in range(
            0, images.shape[0], CHUNK_SIZE
        ):

            end = min(
                start + CHUNK_SIZE,
                images.shape[0]
            )

            image_chunk = images[start:end]

            if self.training and torch.is_grad_enabled():

                pooled = checkpoint(
                    self._encode_chunk,
                    image_chunk,
                    use_reentrant=False
                )

            else:

                pooled = self._encode_chunk(
                    image_chunk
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
            torch.tanh(
                self.attention_tanh(slice_features)
            )
            *
            torch.sigmoid(
                self.attention_sigmoid(slice_features)
            )
        )

        attention_logits = self.attention_score(
            gated
        ).squeeze(-1)

        slice_attention = torch.softmax(
            attention_logits, dim=0
        )

        patient_features = torch.sum(
            slice_features *
            slice_attention.unsqueeze(1),
            dim=0
        )

        logits = self.classifier(
            patient_features.unsqueeze(0)
        )

        probabilities = torch.softmax(
            logits, dim=1
        )

        return {
            "logits": logits,
            "probabilities": probabilities,
            "slice_attention": slice_attention
        }


# ============================================================
# 4. LOAD AND VERIFY MANIFEST
# ============================================================

print("=" * 75)
print("STEP 21V - CLASS-BALANCED AAM-MIL TRAINING")
print("=" * 75)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(MANIFEST_PATH)

manifest = pd.read_csv(MANIFEST_PATH)

required_columns = {
    "patient_id", "cohort", "label", "fold", "role"
}

if not required_columns.issubset(manifest.columns):
    raise ValueError("Manifest columns are invalid.")

manifest["patient_id"] = (
    manifest["patient_id"].astype(str)
)

manifest["cohort"] = (
    manifest["cohort"].astype(str)
)

manifest["label"] = manifest["label"].astype(int)
manifest["fold"] = manifest["fold"].astype(int)
manifest["role"] = manifest["role"].astype(str)

if manifest["patient_id"].nunique() != 122:
    raise ValueError("Manifest must contain 122 patients.")

if set(manifest["role"].unique()) != {
    "train", "validation", "test"
}:
    raise ValueError("Unexpected manifest roles.")


# ------------------------------------------------------------
# Verify original fold assignments are intact
# ------------------------------------------------------------

for fold in range(1, 6):

    fold_df = manifest[manifest["fold"] == fold]

    if fold_df["patient_id"].nunique() != 122:
        raise ValueError(
            f"Fold {fold}: expected 122 patients."
        )

    for role in ["train", "validation", "test"]:

        subset = fold_df[fold_df["role"] == role]

        if subset["patient_id"].duplicated().any():
            raise ValueError(
                f"Duplicate patient in fold {fold}, {role}."
            )

    train_ids = set(
        fold_df.loc[
            fold_df["role"] == "train", "patient_id"
        ]
    )

    val_ids = set(
        fold_df.loc[
            fold_df["role"] == "validation", "patient_id"
        ]
    )

    test_ids = set(
        fold_df.loc[
            fold_df["role"] == "test", "patient_id"
        ]
    )

    if (
        train_ids & val_ids
        or train_ids & test_ids
        or val_ids & test_ids
    ):
        raise ValueError(
            f"Patient leakage in fold {fold}."
        )


# ============================================================
# 5. VERIFY AND INDEX PATIENT BAGS
# ============================================================

bag_paths = {}

for path in sorted(BAG_DIR.glob("*_bag.npz")):

    with np.load(path, allow_pickle=False) as data:

        patient_id = str(data["patient_id"].item())

    if patient_id in bag_paths:
        raise ValueError(
            f"Duplicate bag: {patient_id}"
        )

    bag_paths[patient_id] = path

if len(bag_paths) != EXPECTED_PATIENTS:
    raise ValueError(
        f"Expected 122 bags, found {len(bag_paths)}"
    )

if set(bag_paths) != set(manifest["patient_id"]):
    raise ValueError(
        "Bag IDs do not match manifest IDs."
    )

print("Verified patient bags:", len(bag_paths))


# ============================================================
# 6. PATIENT LOADER
# ============================================================

def load_patient(patient_id):

    path = bag_paths[patient_id]

    with np.load(path, allow_pickle=False) as data:

        images = np.asarray(
            data["images"],
            dtype=np.float32
        )

        indices = np.asarray(
            data["slice_indices"],
            dtype=np.float32
        )

        label = int(data["label"].item())

    if not np.isfinite(images).all():
        raise ValueError(
            f"Non-finite images: {patient_id}"
        )

    if len(indices) != len(images):
        raise ValueError(
            f"Slice index mismatch: {patient_id}"
        )

    if len(images) == 0:
        raise ValueError(
            f"Empty bag: {patient_id}"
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
            0.0,
            1.0,
            len(indices),
            dtype=np.float32
        )

    return (
        images,
        positions.astype(np.float32),
        label
    )


def prepare_patient(
    patient_id,
    training=False,
    rng=None
):

    images, positions, label = load_patient(
        patient_id
    )

    if training and len(images) > MAX_TRAIN_SLICES:

        selected = rng.choice(
            len(images),
            size=MAX_TRAIN_SLICES,
            replace=False
        )

        selected = np.sort(selected)

        images = images[selected]
        positions = positions[selected]

    image_tensor = torch.from_numpy(
        np.ascontiguousarray(images)
    ).to(DEVICE)

    position_tensor = torch.from_numpy(
        np.ascontiguousarray(positions)
    ).to(DEVICE)

    target = torch.tensor(
        [label],
        dtype=torch.long,
        device=DEVICE
    )

    return image_tensor, position_tensor, target


# ============================================================
# 7. PATIENT-LEVEL CLASS-BALANCED SAMPLER
# ============================================================

def create_balanced_epoch_ids(
    train_df,
    rng
):

    negative_ids = train_df.loc[
        train_df["label"] == 0,
        "patient_id"
    ].tolist()

    positive_ids = train_df.loc[
        train_df["label"] == 1,
        "patient_id"
    ].tolist()

    if not negative_ids or not positive_ids:
        raise ValueError(
            "Both classes must be present."
        )

    # Match positive exposure to negative patient count.
    # Positive sampling is with replacement.
    sampled_positive = rng.choice(
        positive_ids,
        size=len(negative_ids),
        replace=True
    ).tolist()

    sampled_negative = list(negative_ids)

    epoch_ids = (
        sampled_negative + sampled_positive
    )

    rng.shuffle(epoch_ids)

    return (
        epoch_ids,
        len(sampled_negative),
        len(sampled_positive)
    )


# ============================================================
# 8. VALIDATION / TEST INFERENCE
# ============================================================

def evaluate(
    model,
    patient_ids,
    patient_labels
):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    losses = []
    records = []

    with torch.no_grad():

        for patient_id in patient_ids:

            images, positions, target = prepare_patient(
                patient_id,
                training=False
            )

            output = model(images, positions)

            loss = criterion(
                output["logits"],
                target
            )

            probabilities = (
                output["probabilities"][0]
                .detach().cpu().numpy()
            )

            attention = (
                output["slice_attention"]
                .detach().cpu().numpy()
            )

            prediction = int(
                np.argmax(probabilities)
            )

            p_positive = float(probabilities[1])

            entropy = float(
                -np.sum(
                    probabilities *
                    np.log(
                        np.clip(
                            probabilities,
                            1e-12,
                            1.0
                        )
                    )
                )
            )

            records.append({
                "patient_id": patient_id,
                "label": int(patient_labels[patient_id]),
                "prediction": prediction,
                "probability_negative": float(probabilities[0]),
                "probability_positive": p_positive,
                "entropy": entropy,
                "max_slice_attention": float(attention.max()),
                "num_slices_evaluated": int(len(images))
            })

            losses.append(float(loss.item()))

            del images, positions, target, output, loss

    mean_loss = float(np.mean(losses))

    accuracy = float(
        np.mean([
            row["prediction"] == row["label"]
            for row in records
        ])
    )

    return mean_loss, accuracy, records


# ============================================================
# 9. TRAIN ONE FOLD
# ============================================================

def train_fold(fold):

    print("\n" + "=" * 75)
    print(f"STARTING FOLD {fold}/5")
    print("=" * 75)

    fold_df = manifest[
        manifest["fold"] == fold
    ].copy()

    train_df = fold_df[
        fold_df["role"] == "train"
    ].copy()

    validation_df = fold_df[
        fold_df["role"] == "validation"
    ].copy()

    test_df = fold_df[
        fold_df["role"] == "test"
    ].copy()

    train_ids = train_df["patient_id"].tolist()

    validation_ids = (
        validation_df["patient_id"].tolist()
    )

    test_ids = test_df["patient_id"].tolist()

    patient_labels = dict(
        zip(
            fold_df["patient_id"],
            fold_df["label"]
        )
    )

    negative_ids = train_df.loc[
        train_df["label"] == 0,
        "patient_id"
    ].tolist()

    positive_ids = train_df.loc[
        train_df["label"] == 1,
        "patient_id"
    ].tolist()

    print("Original training patients:", len(train_ids))
    print("Negative patients:", len(negative_ids))
    print("Positive patients:", len(positive_ids))
    print(
        "Balanced patients per epoch:",
        len(negative_ids) * 2
    )

    # Independent reproducible seed for this fold.
    set_seed(SEED + fold)

    rng = np.random.default_rng(
        SEED + fold
    )

    model = AAMMIL().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # IMPORTANT:
    # No class weights. Patient sampling is balanced.
    criterion = nn.CrossEntropyLoss()

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    best_state = None
    history = []

    start_time = time.time()

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        epoch_start = time.time()

        model.train()

        epoch_ids, sampled_negative, sampled_positive = (
            create_balanced_epoch_ids(
                train_df,
                rng
            )
        )

        if sampled_negative != sampled_positive:
            raise RuntimeError(
                "Class-balanced sampler failed."
            )

        train_losses = []

        for step, patient_id in enumerate(
            epoch_ids,
            1
        ):

            images, positions, target = prepare_patient(
                patient_id,
                training=True,
                rng=rng
            )

            optimizer.zero_grad(set_to_none=True)

            output = model(
                images,
                positions
            )

            loss = criterion(
                output["logits"],
                target
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss in fold {fold}, "
                    f"epoch {epoch}, patient {patient_id}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRADIENT_CLIP
            )

            optimizer.step()

            train_losses.append(
                float(loss.item())
            )

            del images, positions, target, output, loss

        train_loss = float(
            np.mean(train_losses)
        )

        # Full-bag validation. No resampling.
        val_loss, val_accuracy, _ = evaluate(
            model,
            validation_ids,
            patient_labels
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.time() - epoch_start

        improved = (
            val_loss < best_validation_loss - 1e-6
        )

        if improved:

            best_validation_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

            checkpoint_path = (
                CHECKPOINT_DIR /
                f"aam_mil_balanced_fold_{fold}_best.pt"
            )

            torch.save(
                {
                    "model_state_dict": best_state,
                    "fold": fold,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_validation_loss,
                    "seed": SEED + fold,
                    "model_name": "AAM-MIL-Class-Balanced",
                    "sampling_method": (
                        "Equal positive and negative patient "
                        "sampling with positive replacement."
                    ),
                    "loss": "Unweighted CrossEntropyLoss"
                },
                checkpoint_path
            )

        else:

            epochs_without_improvement += 1

        history.append({

            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "learning_rate": current_lr,
            "epoch_seconds": epoch_time,
            "sampled_negative_patients": sampled_negative,
            "sampled_positive_patients": sampled_positive,
            "total_patient_updates": len(epoch_ids),
            "improved": improved
        })

        print(
            f"Fold {fold} | "
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_loss:.5f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {epoch_time:.1f}s | "
            f"Best: {best_epoch}"
        )

        pd.DataFrame(history).to_csv(
            LOG_DIR /
            f"aam_mil_balanced_fold_{fold}_history.csv",
            index=False
        )

        if epochs_without_improvement >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}; "
                f"best epoch was {best_epoch}."
            )

            break

    if best_state is None:
        raise RuntimeError(
            f"No checkpoint generated for fold {fold}."
        )

    model.load_state_dict(best_state)

    # --------------------------------------------------------
    # Outer test evaluation exactly once
    # --------------------------------------------------------

    test_loss, test_accuracy, test_records = evaluate(
        model,
        test_ids,
        patient_labels
    )

    for record in test_records:
        record["fold"] = fold

    test_df_output = pd.DataFrame(test_records)

    test_path = (
        PREDICTION_DIR /
        f"aam_mil_balanced_fold_{fold}_test_predictions.csv"
    )

    test_df_output.to_csv(
        test_path,
        index=False
    )

    elapsed = time.time() - start_time

    fold_summary = {

        "fold": fold,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "test_patients": len(test_records),
        "training_seconds": elapsed,
        "original_negative_patients": len(negative_ids),
        "original_positive_patients": len(positive_ids),
        "sampled_negative_per_epoch": len(negative_ids),
        "sampled_positive_per_epoch": len(negative_ids),
        "loss_function": "Unweighted CrossEntropyLoss",
        "checkpoint": str(
            CHECKPOINT_DIR /
            f"aam_mil_balanced_fold_{fold}_best.pt"
        ),
        "test_predictions": str(test_path)
    }

    with open(
        LOG_DIR /
        f"aam_mil_balanced_fold_{fold}_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            fold_summary,
            f,
            indent=4
        )

    print("\nFOLD", fold, "COMPLETED")
    print(json.dumps(fold_summary, indent=4))

    del model, optimizer, scheduler, best_state

    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return test_records, fold_summary


# ============================================================
# 10. RUN FIVE FOLDS
# ============================================================

all_oof_records = []
all_fold_summaries = []

overall_start = time.time()

for fold in range(1, EXPECTED_FOLDS + 1):

    records, summary = train_fold(fold)

    all_oof_records.extend(records)
    all_fold_summaries.append(summary)

    pd.DataFrame(all_oof_records).to_csv(
        PREDICTION_DIR /
        "aam_mil_balanced_oof_progress.csv",
        index=False
    )

    pd.DataFrame(all_fold_summaries).to_csv(
        LOG_DIR /
        "aam_mil_balanced_fold_summaries_progress.csv",
        index=False
    )


# ============================================================
# 11. FINAL OOF INTEGRITY CHECK
# ============================================================

oof_df = pd.DataFrame(all_oof_records)

if len(oof_df) != EXPECTED_PATIENTS:
    raise RuntimeError(
        f"Expected 122 OOF predictions, got {len(oof_df)}"
    )

if oof_df["patient_id"].nunique() != EXPECTED_PATIENTS:
    raise RuntimeError(
        "Duplicate or missing OOF patients."
    )

if oof_df["patient_id"].duplicated().any():
    raise RuntimeError(
        "Each patient must have exactly one OOF prediction."
    )

if not np.isfinite(
    oof_df["probability_positive"]
).all():
    raise RuntimeError(
        "Non-finite OOF probabilities."
    )

if not oof_df["probability_positive"].between(
    0, 1
).all():
    raise RuntimeError(
        "OOF probabilities outside [0,1]."
    )

expected_test_folds = (
    manifest[manifest["role"] == "test"]
    [["patient_id", "fold"]]
    .sort_values("patient_id")
    .reset_index(drop=True)
)

actual_test_folds = (
    oof_df[["patient_id", "fold"]]
    .sort_values("patient_id")
    .reset_index(drop=True)
)

if not expected_test_folds.equals(actual_test_folds):
    raise RuntimeError(
        "OOF assignments differ from preserved manifest."
    )

FINAL_OOF_PATH = (
    PREDICTION_DIR /
    "aam_mil_balanced_final_oof_predictions.csv"
)

oof_df.to_csv(
    FINAL_OOF_PATH,
    index=False
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

overall_elapsed = time.time() - overall_start

final_report = {

    "step": "21V",
    "model": "AAM-MIL Class-Balanced",
    "status": "COMPLETED",

    "device": str(DEVICE),

    "gpu": (
        torch.cuda.get_device_name(0)
        if DEVICE.type == "cuda"
        else None
    ),

    "patients": EXPECTED_PATIENTS,
    "folds_completed": EXPECTED_FOLDS,

    "maximum_epochs": MAX_EPOCHS,
    "early_stopping_patience": PATIENCE,

    "maximum_training_slices_per_patient": MAX_TRAIN_SLICES,

    "sampling": (
        "Equal positive and negative patient exposure "
        "per training epoch. Positive patients sampled "
        "with replacement."
    ),

    "loss": "Unweighted CrossEntropyLoss",

    "evaluation": (
        "All available slices used for validation and "
        "outer testing. Original folds preserved."
    ),

    "oof_patients": int(
        oof_df["patient_id"].nunique()
    ),

    "oof_duplicate_count": int(
        oof_df["patient_id"].duplicated().sum()
    ),

    "fold_summaries": all_fold_summaries,

    "total_training_seconds": overall_elapsed,

    "final_oof_predictions": str(FINAL_OOF_PATH),

    "source_label_warning": (
        "All positive patients belong to CPTAC-PDA and all "
        "negative patients belong to TCIA-Pancreas-CT. "
        "Results cannot establish source-independent "
        "cancer discrimination."
    )
}

REPORT_PATH = (
    OUT_DIR / "step21v_training_final_report.json"
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        final_report,
        f,
        indent=4
    )

print("\n" + "=" * 75)
print("STEP 21V FINAL SUMMARY")
print("=" * 75)

print(json.dumps(final_report, indent=4))

print("\nFINAL OOF:", FINAL_OOF_PATH)
print("FINAL REPORT:", REPORT_PATH)

print("\nSTEP 21V COMPLETED SUCCESSFULLY")
