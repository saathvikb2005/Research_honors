
from pathlib import Path
import importlib.util
import json
import random
import gc
import time
import traceback
import math
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    log_loss,
)


# ============================================================
# STEP 20K-R
# ECD-MIL V2 OPTIMIZED FIVE-FOLD RETRAINING
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"

BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

FOLD_FILE = (
    ROOT / "results" / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step20k_r_corrected_ecd_mil_v2_retraining"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. FROZEN EXPERIMENT CONFIGURATION
# ============================================================

SEED = 42

FOLDS = [1, 2, 3, 4, 5]

MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 7
MIN_DELTA = 1e-5

VALIDATION_FRACTION = 0.15

INITIAL_LEARNING_RATE = 3e-5
MIN_LEARNING_RATE = 3e-6
WEIGHT_DECAY = 1e-4

LR_FACTOR = 0.5
LR_PATIENCE = 2
LR_THRESHOLD = 1e-5

GRAD_CLIP_NORM = 1.0

ENCODER_CHUNK_SIZE = 1

KL_WEIGHT_FINAL = 0.1

KL_SCHEDULE = [
    0.00,
    0.01,
    0.05,
    0.10,
    0.10,
]

AMP_ENABLED = True
ACTIVATION_CHECKPOINTING = True

EXPECTED_PATIENTS = 122
EXPECTED_FOLD_ROWS = 610

COHORTS = {
    "CPTAC-PDA",
    "TCIA-Pancreas-CT",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if DEVICE.type != "cuda":
    raise RuntimeError(
        "CUDA is required for this experiment."
    )


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibility takes priority over maximum speed.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_fold(fold):

    seed = SEED + fold

    set_seed(seed)

    return seed


# ============================================================
# 3. MEMORY AND NUMERICAL UTILITIES
# ============================================================

def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def finite_tensor(tensor):

    return bool(
        torch.isfinite(tensor).all().item()
    )


def scalar(tensor):

    return float(
        tensor.detach().float().item()
    )


def gpu_memory():

    if not torch.cuda.is_available():
        return {}

    return {
        "allocated_mb": round(
            torch.cuda.memory_allocated() / 2**20,
            2,
        ),
        "reserved_mb": round(
            torch.cuda.memory_reserved() / 2**20,
            2,
        ),
        "peak_allocated_mb": round(
            torch.cuda.max_memory_allocated() / 2**20,
            2,
        ),
    }


# ============================================================
# 4. LOAD ORIGINAL ARCHITECTURE
# ============================================================

def load_architecture():

    if not MODEL_SCRIPT.exists():
        raise FileNotFoundError(MODEL_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "ecd_mil_v2_architecture",
        MODEL_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load architecture script."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required = [
        "ECDMILResNet18",
        "evidential_loss",
    ]

    for name in required:

        if not hasattr(module, name):
            raise AttributeError(
                f"Architecture missing: {name}"
            )

    return module


# ============================================================
# 5. DATASET INDEX
# ============================================================

def load_bag_index():

    if not BAG_DIR.exists():
        raise FileNotFoundError(BAG_DIR)

    bag_index = {}

    for path in sorted(
        BAG_DIR.glob("*_bag.npz")
    ):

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

                patient_id = str(
                    np.asarray(
                        data["patient_id"]
                    ).item()
                )

                cohort = str(
                    np.asarray(
                        data["cohort"]
                    ).item()
                )

                label = int(
                    np.asarray(
                        data["label"]
                    ).item()
                )

                images = data["images"]

                if cohort not in COHORTS:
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

                if patient_id in bag_index:
                    raise RuntimeError(
                        f"Duplicate patient bag: {patient_id}"
                    )

                bag_index[patient_id] = {
                    "patient_id": patient_id,
                    "cohort": cohort,
                    "label": label,
                    "path": path,
                    "slices": int(len(images)),
                }

        except RuntimeError:
            raise

        except Exception as error:

            print(
                f"WARNING: Skipping {path.name}: {error}"
            )

    if len(bag_index) != EXPECTED_PATIENTS:

        raise RuntimeError(
            f"Expected {EXPECTED_PATIENTS} bags; "
            f"found {len(bag_index)}."
        )

    return bag_index


def load_patient_bag(patient):

    with np.load(
        patient["path"],
        allow_pickle=False,
    ) as data:

        images = np.asarray(
            data["images"],
            dtype=np.float32,
        )

    if images.ndim != 4:
        raise ValueError(
            f"Invalid bag dimensions: {patient['patient_id']}"
        )

    if tuple(images.shape[1:]) != (
        1, 224, 224
    ):
        raise ValueError(
            f"Invalid bag shape: {patient['patient_id']}"
        )

    if not np.isfinite(images).all():
        raise ValueError(
            f"Non-finite CT input: {patient['patient_id']}"
        )

    if len(images) != patient["slices"]:
        raise ValueError(
            f"Bag length changed: {patient['patient_id']}"
        )

    return torch.from_numpy(
        np.ascontiguousarray(images)
    ).to(DEVICE)


# ============================================================
# 6. VALIDATE PRESERVED FOLDS
# ============================================================

def load_preserved_folds(bag_index):

    folds_df = pd.read_csv(FOLD_FILE)

    required = {
        "patient_id",
        "cohort",
        "label",
        "fold",
        "role",
    }

    missing = required - set(folds_df.columns)

    if missing:
        raise ValueError(
            f"Missing fold columns: {sorted(missing)}"
        )

    folds_df["patient_id"] = (
        folds_df["patient_id"].astype(str)
    )

    folds_df["cohort"] = (
        folds_df["cohort"].astype(str)
    )

    folds_df["label"] = pd.to_numeric(
        folds_df["label"],
        errors="raise",
    ).astype(int)

    folds_df["fold"] = pd.to_numeric(
        folds_df["fold"],
        errors="raise",
    ).astype(int)

    folds_df["role"] = (
        folds_df["role"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    folds_df = folds_df[
        folds_df["cohort"].isin(COHORTS)
    ].copy()

    if len(folds_df) != EXPECTED_FOLD_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_FOLD_ROWS} fold rows; "
            f"found {len(folds_df)}."
        )

    if folds_df["patient_id"].nunique() != EXPECTED_PATIENTS:
        raise RuntimeError(
            "Expected 122 unique patients."
        )

    if set(folds_df["fold"].unique()) != set(FOLDS):
        raise RuntimeError(
            "Preserved fold numbers do not match."
        )

    if set(folds_df["role"].unique()) != {
        "train", "test"
    }:
        raise RuntimeError(
            "Unexpected fold roles."
        )

    for patient_id, group in folds_df.groupby(
        "patient_id"
    ):

        if len(group) != 5:
            raise RuntimeError(
                f"Invalid assignment count: {patient_id}"
            )

        if int(
            (group["role"] == "test").sum()
        ) != 1:
            raise RuntimeError(
                f"Invalid test assignment: {patient_id}"
            )

        if int(
            (group["role"] == "train").sum()
        ) != 4:
            raise RuntimeError(
                f"Invalid train assignment: {patient_id}"
            )

    missing_bags = (
        set(folds_df["patient_id"])
        - set(bag_index)
    )

    extra_bags = (
        set(bag_index)
        - set(folds_df["patient_id"])
    )

    if missing_bags or extra_bags:
        raise RuntimeError(
            "Fold/bag mismatch. "
            f"Missing={sorted(missing_bags)}, "
            f"extra={sorted(extra_bags)}"
        )

    for row in folds_df.itertuples():

        patient = bag_index[row.patient_id]

        if patient["label"] != int(row.label):
            raise RuntimeError(
                f"Label mismatch: {row.patient_id}"
            )

        if patient["cohort"] != row.cohort:
            raise RuntimeError(
                f"Cohort mismatch: {row.patient_id}"
            )

    return folds_df


# ============================================================
# 7. ACTIVATION CHECKPOINTING
# ============================================================

def enable_activation_checkpointing(model):

    if not ACTIVATION_CHECKPOINTING:
        return

    encoder = model.encoder
    original_forward = encoder.forward

    def checkpointed_forward(x):

        if model.training and torch.is_grad_enabled():

            return checkpoint(
                original_forward,
                x,
                use_reentrant=False,
            )

        return original_forward(x)

    # Preserve model module names and state_dict structure.
    encoder.forward = checkpointed_forward


# ============================================================
# 8. MODEL INITIALIZATION
# ============================================================

def create_model(architecture):

    model = architecture.ECDMILResNet18(
        encoder_chunk_size=ENCODER_CHUNK_SIZE
    ).to(DEVICE)

    enable_activation_checkpointing(model)

    return model


# ============================================================
# 9. STABLE MIXED-PRECISION FORWARD
# ============================================================

def forward_stable(model, ct_bag):

    """
    FP16:
        ResNet18 encoder

    FP32:
        Gated attention
        Evidence head
        Evidence aggregation
        Dirichlet calculations
        Directional conflict
    """

    if AMP_ENABLED:

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=True,
        ):

            features = model.encode_slices(
                ct_bag
            )

    else:

        features = model.encode_slices(
            ct_bag
        )

    features = features.float()

    attention = model.calculate_attention(
        features
    )

    evidence = F.softplus(
        model.evidence_head(features)
    )

    evidence_positive = evidence[:, 0]
    evidence_negative = evidence[:, 1]

    patient_positive = torch.sum(
        attention * evidence_positive
    )

    patient_negative = torch.sum(
        attention * evidence_negative
    )

    total_evidence = (
        patient_positive + patient_negative
    )

    alpha = torch.stack([
        1.0 + patient_negative,
        1.0 + patient_positive,
    ])

    alpha_sum = alpha.sum()

    probability = alpha / alpha_sum

    insufficiency = (
        2.0 / (2.0 + total_evidence)
    )

    conflict_results = (
        model.calculate_directional_conflict(
            attention,
            evidence_positive,
            evidence_negative,
        )
    )

    output = {
        "features": features,
        "attention": attention,
        "slice_evidence": evidence,
        "positive_evidence": patient_positive,
        "negative_evidence": patient_negative,
        "total_evidence": total_evidence,
        "alpha": alpha,
        "alpha_sum": alpha_sum,
        "probability": probability,
        "insufficiency": insufficiency,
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

    for key, value in output.items():

        if torch.is_tensor(value):

            if not finite_tensor(value):
                raise FloatingPointError(
                    f"Non-finite forward output: {key}"
                )

    return output


# ============================================================
# 10. EVIDENTIAL LOSS
# ============================================================

def compute_loss(
    architecture,
    output,
    label,
    kl_weight,
):

    alpha = output["alpha"].float()

    loss_parts = architecture.evidential_loss(
        alpha,
        int(label),
        kl_weight=kl_weight,
    )

    loss = loss_parts["total"].float()

    if not finite_tensor(loss):
        raise FloatingPointError(
            "Non-finite evidential loss."
        )

    return loss, loss_parts


def get_kl_weight(epoch):

    if epoch <= len(KL_SCHEDULE):
        return KL_SCHEDULE[epoch - 1]

    return KL_WEIGHT_FINAL


# ============================================================
# 11. TRAINING ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    architecture,
    optimizer,
    scaler,
    patients,
    epoch,
    fold,
):

    model.train()

    rng = random.Random(
        SEED + fold * 1000 + epoch
    )

    shuffled = list(patients)
    rng.shuffle(shuffled)

    kl_weight = get_kl_weight(epoch)

    losses = []
    ce_values = []
    kl_values = []

    skipped_updates = 0
    successful_updates = 0

    start = time.perf_counter()

    for index, patient in enumerate(
        shuffled,
        start=1,
    ):

        optimizer.zero_grad(set_to_none=True)

        x = load_patient_bag(patient)

        try:

            output = forward_stable(
                model,
                x,
            )

            loss, loss_parts = compute_loss(
                architecture,
                output,
                patient["label"],
                kl_weight,
            )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            gradients = [
                p.grad
                for p in model.parameters()
                if p.grad is not None
            ]

            if not gradients:
                raise RuntimeError(
                    "No gradients generated."
                )

            gradients_finite = all(
                finite_tensor(g)
                for g in gradients
            )

            if not gradients_finite:

                skipped_updates += 1

                scaler.update()

                optimizer.zero_grad(
                    set_to_none=True
                )

                print(
                    "WARNING: Non-finite gradients; "
                    f"skipping {patient['patient_id']}"
                )

                del x, output, loss, loss_parts

                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP_NORM,
                error_if_nonfinite=True,
            )

            if not finite_tensor(grad_norm):
                raise FloatingPointError(
                    "Non-finite gradient norm."
                )

            scale_before = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            scale_after = scaler.get_scale()

            # A reduced scaler indicates a skipped optimizer step.
            if scale_after < scale_before:

                skipped_updates += 1

            else:

                successful_updates += 1

                losses.append(scalar(loss))

                ce_values.append(
                    scalar(loss_parts["expected_ce"])
                )

                kl_values.append(
                    scalar(loss_parts["kl"])
                )

            if (
                index % 20 == 0
                or index == len(shuffled)
            ):

                print(
                    f"Fold {fold} | Epoch {epoch:02d} | "
                    f"{index}/{len(shuffled)} | "
                    f"Loss={scalar(loss):.5f} | "
                    f"LR={optimizer.param_groups[0]['lr']:.2e}"
                )

            del x, output, loss, loss_parts

        except Exception:

            optimizer.zero_grad(set_to_none=True)

            if "x" in locals():
                del x

            raise

    elapsed = time.perf_counter() - start

    if successful_updates == 0:
        raise RuntimeError(
            f"Fold {fold} epoch {epoch}: "
            "no successful optimizer updates."
        )

    return {
        "epoch": epoch,
        "kl_weight": kl_weight,
        "train_loss": float(np.mean(losses)),
        "train_expected_ce": float(np.mean(ce_values)),
        "train_kl": float(np.mean(kl_values)),
        "successful_updates": successful_updates,
        "skipped_updates": skipped_updates,
        "runtime_seconds": round(elapsed, 3),
        "learning_rate": optimizer.param_groups[0]["lr"],
    }


# ============================================================
# 12. VALIDATION
# ============================================================

@torch.inference_mode()
def evaluate_validation(
    model,
    architecture,
    patients,
):

    model.eval()

    losses = []
    probabilities = []
    labels = []

    for patient in patients:

        x = load_patient_bag(patient)

        output = forward_stable(
            model,
            x,
        )

        loss, _ = compute_loss(
            architecture,
            output,
            patient["label"],
            KL_WEIGHT_FINAL,
        )

        p = output["probability"].float()

        losses.append(scalar(loss))

        probabilities.append(
            float(p[1].item())
        )

        labels.append(
            int(patient["label"])
        )

        del x, output, loss

    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)

    predictions = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "sensitivity": float(
            recall_score(
                y, predictions,
                zero_division=0,
            )
        ),
        "specificity": float(
            tn / (tn + fp)
            if (tn + fp) else 0.0
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ) if len(np.unique(y)) == 2 else None,
        "probabilities": probabilities,
        "labels": labels,
    }


# ============================================================
# 13. HELD-OUT PREDICTION
# ============================================================

@torch.inference_mode()
def predict_patients(
    model,
    patients,
    fold,
):

    model.eval()

    predictions = []

    for patient in patients:

        x = load_patient_bag(patient)

        output = forward_stable(
            model,
            x,
        )

        probability = output["probability"].float()
        alpha = output["alpha"].float()

        attention = output["attention"].float()

        attention_entropy = -torch.sum(
            attention
            * torch.log(
                attention.clamp_min(1e-12)
            )
        )

        predictions.append({

            "fold": fold,

            "patient_id": patient["patient_id"],

            "cohort": patient["cohort"],

            "label": patient["label"],

            "predicted_label": int(
                probability[1].item() >= 0.5
            ),

            "probability_negative": float(
                probability[0].item()
            ),

            "probability_positive": float(
                probability[1].item()
            ),

            "alpha_negative": float(
                alpha[0].item()
            ),

            "alpha_positive": float(
                alpha[1].item()
            ),

            "positive_evidence": scalar(
                output["positive_evidence"]
            ),

            "negative_evidence": scalar(
                output["negative_evidence"]
            ),

            "total_evidence": scalar(
                output["total_evidence"]
            ),

            "insufficiency": scalar(
                output["insufficiency"]
            ),

            "conflict": scalar(
                output["conflict"]
            ),

            "raw_jsd": scalar(
                output["raw_jsd"]
            ),

            "conflict_gate": scalar(
                output["conflict_gate"]
            ),

            "attention_entropy": scalar(
                attention_entropy
            ),

            "slice_count": patient["slices"],

        })

        del x, output

    return predictions


# ============================================================
# 14. METRICS
# ============================================================

def calculate_metrics(predictions):

    y = np.asarray(
        [p["label"] for p in predictions],
        dtype=int,
    )

    p = np.asarray(
        [p["probability_positive"] for p in predictions],
        dtype=float,
    )

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {

        "patients": len(y),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "accuracy": float(
            accuracy_score(y, pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),

        "precision": float(
            precision_score(
                y, pred,
                zero_division=0,
            )
        ),

        "sensitivity": float(
            recall_score(
                y, pred,
                zero_division=0,
            )
        ),

        "specificity": float(
            tn / (tn + fp)
            if (tn + fp) else 0.0
        ),

        "f1": float(
            f1_score(
                y, pred,
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(y, p)
        ),

        "brier_score": float(
            np.mean((p - y) ** 2)
        ),

        "log_loss": float(
            log_loss(
                y,
                np.column_stack([1.0 - p, p]),
                labels=[0, 1],
            )
        ),
    }


# ============================================================
# 15. CHECKPOINTS
# ============================================================

def save_best_checkpoint(
    model,
    fold,
    epoch,
    validation_loss,
    training_seed,
    optimizer,
    scheduler,
    scaler,
):

    fold_dir = OUTPUT_DIR / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    path = fold_dir / "best_model.pt"

    torch.save({

        "step": "20H",
        "model": "ECD-MIL-v2",

        "fold": fold,

        "best_epoch": epoch,

        "validation_loss": validation_loss,

        "model_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "training_seed": training_seed,

        "configuration": {
            "learning_rate": INITIAL_LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": (
                EARLY_STOPPING_PATIENCE
            ),
            "kl_schedule": KL_SCHEDULE,
            "kl_weight_final": KL_WEIGHT_FINAL,
            "gradient_clip_norm": GRAD_CLIP_NORM,
            "amp": AMP_ENABLED,
            "activation_checkpointing": (
                ACTIVATION_CHECKPOINTING
            ),
            "fp32_evidence_and_loss": True,
        },

    }, path)

    return path


# ============================================================
# 16. TRAIN ONE FOLD
# ============================================================

def train_fold(
    fold,
    folds_df,
    bag_index,
    architecture,
):

    print("\n" + "=" * 85)
    print(f"STARTING ECD-MIL V2 | FOLD {fold}")
    print("=" * 85)

    training_seed = seed_fold(fold)

    fold_df = folds_df[
        folds_df["fold"] == fold
    ].copy()

    train_ids = fold_df.loc[
        fold_df["role"] == "train",
        "patient_id",
    ].tolist()

    test_ids = fold_df.loc[
        fold_df["role"] == "test",
        "patient_id",
    ].tolist()

    if set(train_ids) & set(test_ids):
        raise RuntimeError(
            f"Train/test overlap in Fold {fold}"
        )

    train_patients = [
        bag_index[x] for x in train_ids
    ]

    test_patients = [
        bag_index[x] for x in test_ids
    ]

    train_labels = [
        p["label"] for p in train_patients
    ]

    test_labels = [
        p["label"] for p in test_patients
    ]

    if len(set(train_labels)) != 2:
        raise RuntimeError(
            f"Fold {fold}: training set lacks both classes."
        )

    if len(set(test_labels)) != 2:
        raise RuntimeError(
            f"Fold {fold}: test set lacks both classes."
        )

    inner_train, validation = train_test_split(
        train_patients,
        test_size=VALIDATION_FRACTION,
        random_state=training_seed,
        stratify=train_labels,
    )

    if (
        {p["patient_id"] for p in inner_train}
        & {p["patient_id"] for p in validation}
    ):
        raise RuntimeError(
            "Inner training/validation overlap."
        )

    if (
        {p["patient_id"] for p in validation}
        & set(test_ids)
    ):
        raise RuntimeError(
            "Validation/test overlap."
        )

    print(
        f"Training patients: {len(inner_train)}"
    )

    print(
        f"Validation patients: {len(validation)}"
    )

    print(
        f"Held-out patients: {len(test_patients)}"
    )

    print(
        "Training labels:",
        {
            0: sum(p["label"] == 0 for p in inner_train),
            1: sum(p["label"] == 1 for p in inner_train),
        },
    )

    print(
        "Validation labels:",
        {
            0: sum(p["label"] == 0 for p in validation),
            1: sum(p["label"] == 1 for p in validation),
        },
    )

    # Fresh initialization.
    model = create_model(architecture)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=INITIAL_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
        threshold=LR_THRESHOLD,
        min_lr=MIN_LEARNING_RATE,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=AMP_ENABLED,
    )

    fold_dir = OUTPUT_DIR / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    history = []

    best_validation_loss = float("inf")
    best_epoch = None
    best_checkpoint = None

    epochs_without_improvement = 0

    total_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        print("\n" + "-" * 75)
        print(
            f"FOLD {fold} | EPOCH {epoch}/{MAX_EPOCHS}"
        )
        print("-" * 75)

        train_result = train_one_epoch(
            model=model,
            architecture=architecture,
            optimizer=optimizer,
            scaler=scaler,
            patients=inner_train,
            epoch=epoch,
            fold=fold,
        )

        validation_result = evaluate_validation(
            model,
            architecture,
            validation,
        )

        validation_loss = validation_result["loss"]

        old_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(validation_loss)

        new_lr = optimizer.param_groups[0]["lr"]

        if new_lr < old_lr:
            print(
                f"Learning rate reduced: "
                f"{old_lr:.2e} -> {new_lr:.2e}"
            )

        improved = (
            validation_loss
            < best_validation_loss - MIN_DELTA
        )

        record = {
            **train_result,

            "fold": fold,

            "validation_loss": validation_loss,

            "validation_accuracy": (
                validation_result["accuracy"]
            ),

            "validation_sensitivity": (
                validation_result["sensitivity"]
            ),

            "validation_specificity": (
                validation_result["specificity"]
            ),

            "validation_auc": (
                validation_result["roc_auc"]
            ),

            "learning_rate_after_scheduler": new_lr,

            "gradscaler_scale": float(
                scaler.get_scale()
            ),

            "best_so_far": bool(improved),
        }

        history.append(record)

        print(
            f"\nTrain loss: {train_result['train_loss']:.6f}"
        )

        print(
            f"Validation loss: {validation_loss:.6f}"
        )

        print(
            f"Validation AUC: "
            f"{validation_result['roc_auc']}"
        )

        print(
            f"Validation sensitivity: "
            f"{validation_result['sensitivity']:.4f}"
        )

        print(
            f"Current learning rate: {new_lr:.2e}"
        )

        if improved:

            best_validation_loss = validation_loss
            best_epoch = epoch

            epochs_without_improvement = 0

            best_checkpoint = save_best_checkpoint(
                model,
                fold,
                epoch,
                validation_loss,
                training_seed,
                optimizer,
                scheduler,
                scaler,
            )

            print(
                f"BEST CHECKPOINT: {best_checkpoint}"
            )

        else:

            epochs_without_improvement += 1

            print(
                "No improvement: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        # Save history after every epoch.
        pd.DataFrame(history).to_csv(
            fold_dir / "training_history.csv",
            index=False,
        )

        # Save last state for recovery and diagnostics.
        torch.save({

            "fold": fold,

            "epoch": epoch,

            "model_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            },

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "scaler_state_dict": scaler.state_dict(),

            "history": history,

            "best_validation_loss": best_validation_loss,

            "best_epoch": best_epoch,

            "epochs_without_improvement": (
                epochs_without_improvement
            ),

        }, fold_dir / "last_training_state.pt")

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                f"EARLY STOPPING at epoch {epoch}"
            )

            break

    if best_checkpoint is None:
        raise RuntimeError(
            f"Fold {fold}: no best checkpoint produced."
        )

    # --------------------------------------------------------
    # Held-out evaluation using best validation checkpoint
    # --------------------------------------------------------

    checkpoint_data = torch.load(
        best_checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint_data["model_state_dict"],
        strict=True,
    )

    model.eval()

    test_predictions = predict_patients(
        model,
        test_patients,
        fold,
    )

    test_metrics = calculate_metrics(
        test_predictions
    )

    pd.DataFrame(test_predictions).to_csv(
        fold_dir / "heldout_test_predictions.csv",
        index=False,
    )

    runtime = time.perf_counter() - total_start

    fold_summary = {

        "step": "20H",

        "fold": fold,

        "training_patients": len(inner_train),

        "validation_patients": len(validation),

        "heldout_patients": len(test_patients),

        "best_epoch": best_epoch,

        "best_validation_loss": best_validation_loss,

        "epochs_completed": len(history),

        "skipped_updates": int(
            sum(
                x["skipped_updates"]
                for x in history
            )
        ),

        "successful_updates": int(
            sum(
                x["successful_updates"]
                for x in history
            )
        ),

        "final_learning_rate": float(
            optimizer.param_groups[0]["lr"]
        ),

        "best_checkpoint": str(best_checkpoint),

        "test_metrics": test_metrics,

        "runtime_seconds": round(runtime, 3),

        "status": "COMPLETED",

    }

    with (
        fold_dir / "fold_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            fold_summary,
            file,
            indent=4,
        )

    print("\nFOLD TEST METRICS")

    print(
        json.dumps(
            test_metrics,
            indent=4,
        )
    )

    print(
        f"\nFold {fold} runtime: "
        f"{runtime / 60:.2f} minutes"
    )

    del (
        model,
        optimizer,
        scheduler,
        scaler,
        checkpoint_data,
    )

    clear_memory()

    return fold_summary, test_predictions


# ============================================================
# 17. MAIN EXPERIMENT
# ============================================================

def main():

    experiment_start = time.perf_counter()

    print("\n" + "=" * 85)
    print("STEP 20K-R | CORRECTED ECD-MIL V2 RETRAINING")
    print("=" * 85)

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())
    print("Device:", DEVICE)

    gpu = torch.cuda.get_device_properties(0)

    print("GPU:", gpu.name)

    print(
        "GPU memory:",
        round(gpu.total_memory / 2**30, 2),
        "GB",
    )

    print("\nConfiguration:")

    print(
        json.dumps(
            {
                "learning_rate": INITIAL_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "max_epochs": MAX_EPOCHS,
                "patience": EARLY_STOPPING_PATIENCE,
                "KL_schedule": KL_SCHEDULE,
                "AMP": AMP_ENABLED,
                "activation_checkpointing": (
                    ACTIVATION_CHECKPOINTING
                ),
                "FP32_evidential_head": True,
                "adaptive_learning_rate": True,
            },
            indent=4,
        )
    )

    # Architecture.
    architecture = load_architecture()

    print("\nOriginal ECD-MIL architecture loaded.")

    # Data.
    bag_index = load_bag_index()

    print(
        f"\nPatient bags loaded: {len(bag_index)}"
    )

    cohort_counts = {}

    for patient in bag_index.values():

        cohort_counts[patient["cohort"]] = (
            cohort_counts.get(patient["cohort"], 0) + 1
        )

    label_counts = {
        0: sum(
            p["label"] == 0
            for p in bag_index.values()
        ),
        1: sum(
            p["label"] == 1
            for p in bag_index.values()
        ),
    }

    print("Cohort counts:", cohort_counts)
    print("Label counts:", label_counts)

    # Preserved folds.
    folds_df = load_preserved_folds(
        bag_index
    )

    print("\nPreserved folds validated.")

    folds_df.to_csv(
        OUTPUT_DIR / "input_fold_assignments_audit_copy.csv",
        index=False,
    )

    all_predictions = []
    fold_summaries = []

    # Sequential fold training.
    for fold in FOLDS:

        summary, predictions = train_fold(
            fold,
            folds_df,
            bag_index,
            architecture,
        )

        fold_summaries.append(summary)

        all_predictions.extend(predictions)

        # Incremental progress.
        pd.DataFrame(all_predictions).to_csv(
            OUTPUT_DIR / "completed_fold_predictions.csv",
            index=False,
        )

        with (
            OUTPUT_DIR / "completed_fold_summaries.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                fold_summaries,
                file,
                indent=4,
            )

    # ========================================================
    # 18. OOF INTEGRITY
    # ========================================================

    oof_df = pd.DataFrame(all_predictions)

    if len(oof_df) != EXPECTED_PATIENTS:
        raise RuntimeError(
            f"Expected {EXPECTED_PATIENTS} OOF predictions; "
            f"found {len(oof_df)}."
        )

    if oof_df["patient_id"].nunique() != EXPECTED_PATIENTS:
        raise RuntimeError(
            "Duplicate or missing OOF patient predictions."
        )

    if oof_df["patient_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate OOF patient prediction detected."
        )

    if not np.isfinite(
        oof_df["probability_positive"].to_numpy()
    ).all():
        raise RuntimeError(
            "Non-finite OOF probabilities."
        )

    if not np.allclose(
        oof_df["probability_negative"]
        + oof_df["probability_positive"],
        1.0,
        atol=1e-5,
    ):
        raise RuntimeError(
            "OOF probabilities do not sum to one."
        )

    oof_df.to_csv(
        OUTPUT_DIR / "ecd_mil_v2_oof_predictions.csv",
        index=False,
    )

    # ========================================================
    # 19. POOLED METRICS
    # ========================================================

    pooled_metrics = calculate_metrics(
        all_predictions
    )

    fold_metric_rows = []

    for summary in fold_summaries:

        row = {
            "fold": summary["fold"],
            "best_epoch": summary["best_epoch"],
            "best_validation_loss": (
                summary["best_validation_loss"]
            ),
            "epochs_completed": (
                summary["epochs_completed"]
            ),
            "skipped_updates": (
                summary["skipped_updates"]
            ),
            "final_learning_rate": (
                summary["final_learning_rate"]
            ),
        }

        row.update(summary["test_metrics"])

        fold_metric_rows.append(row)

    pd.DataFrame(fold_metric_rows).to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    runtime = time.perf_counter() - experiment_start

    # ========================================================
    # 20. FINAL REPORT
    # ========================================================

    final_summary = {

        "step": "20H",

        "model": (
            "ECD-MIL v2 - Evidence-Conflict "
            "Decomposition Multiple Instance Learning"
        ),

        "architecture": str(MODEL_SCRIPT),

        "primary_patient_count": len(bag_index),

        "cohort_counts": cohort_counts,

        "label_counts": label_counts,

        "preserved_fold_file": str(FOLD_FILE),

        "fold_summaries": fold_summaries,

        "pooled_oof_metrics": pooled_metrics,

        "training_configuration": {

            "optimizer": "AdamW",

            "initial_learning_rate": (
                INITIAL_LEARNING_RATE
            ),

            "minimum_learning_rate": MIN_LEARNING_RATE,

            "scheduler": "ReduceLROnPlateau",

            "scheduler_factor": LR_FACTOR,

            "scheduler_patience": LR_PATIENCE,

            "weight_decay": WEIGHT_DECAY,

            "max_epochs": MAX_EPOCHS,

            "early_stopping_patience": (
                EARLY_STOPPING_PATIENCE
            ),

            "validation_fraction": VALIDATION_FRACTION,

            "gradient_clip_norm": GRAD_CLIP_NORM,

            "kl_schedule": KL_SCHEDULE,

            "kl_weight_final": KL_WEIGHT_FINAL,

            "amp": AMP_ENABLED,

            "gradscaler": AMP_ENABLED,

            "activation_checkpointing": (
                ACTIVATION_CHECKPOINTING
            ),

            "fp32_attention_evidence_and_loss": True,

            "encoder_chunk_size": ENCODER_CHUNK_SIZE,

            "seed": SEED,

        },

        "oof_prediction_count": len(oof_df),

        "independent_external_validation": False,

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "runtime_seconds": round(runtime, 3),

        "runtime_hours": round(runtime / 3600, 3),

        "status": "COMPLETED",

    }

    with (
        OUTPUT_DIR / "step20k_r_final_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 85)
    print("STEP 20K-R COMPLETED")
    print("=" * 85)

    print("\nPOOLED OOF METRICS")

    print(
        json.dumps(
            pooled_metrics,
            indent=4,
        )
    )

    print(
        f"\nTotal runtime: {runtime / 3600:.2f} hours"
    )

    print(
        "\nOutput directory:",
        OUTPUT_DIR,
    )

    print(
        "\nIMPORTANT: Internal patient-level cross-validation "
        "only. Complete source-label confounding remains."
    )


# ============================================================
# 21. EXECUTION
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nSTEP 20K-R FAILED")

        print(
            f"{type(error).__name__}: {error}"
        )

        traceback.print_exc()

        raise

