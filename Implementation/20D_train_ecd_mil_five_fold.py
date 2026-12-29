
from pathlib import Path
import json
import gc
import math
import random
import time
import traceback

import numpy as np
import pandas as pd
import torch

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
)

from importlib.util import spec_from_file_location, module_from_spec


# ============================================================
# STEP 20D - FIVE-FOLD ECD-MIL TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"

BAG_DIR = (
    ROOT / "results"
    / "model_development"
    / "step06_primary_cohort_v2"
    / "patient_bags"
)

FOLD_FILE = (
    ROOT / "results"
    / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

OUTPUT_DIR = (
    ROOT / "results"
    / "model_development"
    / "step20d_ecd_mil_training"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COHORTS = {
    "CPTAC-PDA",
    "TCIA-Pancreas-CT",
}

# ============================================================
# FROZEN TRAINING CONFIGURATION
# ============================================================

SEED = 42

FOLDS = [1, 2, 3, 4, 5]

MAX_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5

VALIDATION_FRACTION = 0.15

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

GRAD_CLIP_NORM = 1.0

ENCODER_CHUNK_SIZE = 1

KL_WEIGHT_FINAL = 0.1

# First five epochs: gradual KL annealing.
KL_SCHEDULE = [
    0.00,
    0.01,
    0.05,
    0.10,
    0.10,
]

AMP_ENABLED = True
ACTIVATION_CHECKPOINTING = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker_for_fold(fold):

    seed = SEED + fold

    set_seed(seed)

    return seed


# ============================================================
# UTILITIES
# ============================================================

def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def finite_tensor(tensor):

    return bool(
        torch.isfinite(tensor).all().item()
    )


def safe_float(value):

    if torch.is_tensor(value):
        return float(value.detach().float().item())

    return float(value)


def load_architecture():

    if not MODEL_SCRIPT.exists():
        raise FileNotFoundError(MODEL_SCRIPT)

    spec = spec_from_file_location(
        "ecd_mil_architecture",
        MODEL_SCRIPT,
    )

    module = module_from_spec(spec)

    spec.loader.exec_module(module)

    if not hasattr(module, "ECDMILResNet18"):
        raise AttributeError(
            "ECDMILResNet18 class not found."
        )

    if not hasattr(module, "evidential_loss"):
        raise AttributeError(
            "evidential_loss function not found."
        )

    return module


# ============================================================
# DATASET INDEX
# ============================================================

def load_bag_index():

    if not BAG_DIR.exists():
        raise FileNotFoundError(BAG_DIR)

    bag_index = {}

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
                        f"Duplicate bag for {patient_id}"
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

    if not np.isfinite(images).all():
        raise ValueError(
            f"Non-finite CT values: {patient['patient_id']}"
        )

    if len(images) != patient["slices"]:
        raise ValueError(
            f"Bag length changed: {patient['patient_id']}"
        )

    return torch.from_numpy(
        np.ascontiguousarray(images)
    )


# ============================================================
# PRESERVED FOLD ASSIGNMENTS
# ============================================================

def load_preserved_folds(bag_index):

    if not FOLD_FILE.exists():
        raise FileNotFoundError(FOLD_FILE)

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

    folds_df["label"] = (
        pd.to_numeric(
            folds_df["label"],
            errors="raise",
        ).astype(int)
    )

    folds_df["fold"] = (
        pd.to_numeric(
            folds_df["fold"],
            errors="raise",
        ).astype(int)
    )

    folds_df["role"] = (
        folds_df["role"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    folds_df = folds_df[
        folds_df["cohort"].isin(COHORTS)
    ].copy()

    if set(folds_df["role"].unique()) != {
        "train",
        "test",
    }:

        raise ValueError(
            "Expected fold roles 'train' and 'test'. "
            f"Found: {sorted(folds_df['role'].unique())}"
        )

    if set(folds_df["fold"].unique()) != set(FOLDS):

        raise ValueError(
            "Expected preserved folds 1 through 5."
        )

    if folds_df["patient_id"].nunique() != 122:

        raise ValueError(
            "Expected 122 primary patients in preserved folds."
        )

    if len(folds_df) != 610:

        raise ValueError(
            f"Expected 610 fold rows, found {len(folds_df)}"
        )

    # Every patient must have one test assignment
    # and four training assignments.
    for patient_id, group in folds_df.groupby(
        "patient_id"
    ):

        if len(group) != 5:
            raise ValueError(
                f"Unexpected assignment count: {patient_id}"
            )

        if int(
            (group["role"] == "test").sum()
        ) != 1:

            raise ValueError(
                f"Invalid test assignment: {patient_id}"
            )

        if int(
            (group["role"] == "train").sum()
        ) != 4:

            raise ValueError(
                f"Invalid training assignments: {patient_id}"
            )

    missing_bags = sorted(
        set(folds_df["patient_id"])
        - set(bag_index)
    )

    extra_bags = sorted(
        set(bag_index)
        - set(folds_df["patient_id"])
    )

    if missing_bags or extra_bags:

        raise ValueError(
            "Bag/fold alignment failure. "
            f"Missing bags={missing_bags[:10]}, "
            f"extra bags={extra_bags[:10]}"
        )

    for row in folds_df.itertuples():

        patient = bag_index[row.patient_id]

        if patient["label"] != int(row.label):

            raise ValueError(
                f"Label mismatch for {row.patient_id}"
            )

        if patient["cohort"] != row.cohort:

            raise ValueError(
                f"Cohort mismatch for {row.patient_id}"
            )

    return folds_df


# ============================================================
# ACTIVATION CHECKPOINTING
# ============================================================

def enable_activation_checkpointing(model):

    if not ACTIVATION_CHECKPOINTING:
        return

    # Preserve the original encoder module and state_dict names.
    # Only its forward execution is wrapped.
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

    encoder.forward = checkpointed_forward


# ============================================================
# MODEL AND LOSS
# ============================================================

def create_model(architecture):

    model = architecture.ECDMILResNet18(
        encoder_chunk_size=ENCODER_CHUNK_SIZE
    ).to(DEVICE)

    enable_activation_checkpointing(model)

    return model


def get_training_kl_weight(epoch):

    if epoch <= len(KL_SCHEDULE):
        return KL_SCHEDULE[epoch - 1]

    return KL_WEIGHT_FINAL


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

    loss = loss_parts["total"]

    if not finite_tensor(loss):
        raise FloatingPointError(
            "Non-finite evidential loss."
        )

    return loss, loss_parts


# ============================================================
# TRAINING ONE EPOCH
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

    kl_weight = get_training_kl_weight(epoch)

    losses = []
    expected_ce_values = []
    kl_values = []

    skipped_updates = 0

    start = time.perf_counter()

    for index, patient in enumerate(shuffled, start=1):

        optimizer.zero_grad(set_to_none=True)

        x = load_patient_bag(patient).to(DEVICE)

        label = patient["label"]

        try:

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=AMP_ENABLED,
            ):

                output = model(x)

            loss, loss_parts = compute_loss(
                architecture,
                output,
                label,
                kl_weight,
            )

            if AMP_ENABLED:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

            else:
                loss.backward()

            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]

            if not gradients:
                raise RuntimeError(
                    "No gradients generated."
                )

            gradients_finite = all(
                finite_tensor(gradient)
                for gradient in gradients
            )

            if not gradients_finite:

                skipped_updates += 1

                if AMP_ENABLED:
                    scaler.update()

                optimizer.zero_grad(set_to_none=True)

                print(
                    f"WARNING: Non-finite gradients; "
                    f"skipping {patient['patient_id']}"
                )

                del x, output, loss, loss_parts

                continue

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP_NORM,
            )

            if AMP_ENABLED:

                scale_before = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                scale_after = scaler.get_scale()

                if scale_after < scale_before:
                    skipped_updates += 1

            else:
                optimizer.step()

            losses.append(
                safe_float(loss)
            )

            expected_ce_values.append(
                safe_float(
                    loss_parts["expected_ce"]
                )
            )

            kl_values.append(
                safe_float(
                    loss_parts["kl"]
                )
            )

            if index % 20 == 0 or index == len(shuffled):

                print(
                    f"  Fold {fold} | Epoch {epoch:02d} | "
                    f"Patient {index}/{len(shuffled)} | "
                    f"Loss {safe_float(loss):.5f} | "
                    f"KL weight {kl_weight:.3f}"
                )

            del x, output, loss, loss_parts

        except Exception:

            optimizer.zero_grad(set_to_none=True)

            if "x" in locals():
                del x

            raise

    elapsed = time.perf_counter() - start

    if not losses:

        raise RuntimeError(
            "No successful optimizer updates in this epoch."
        )

    return {

        "epoch": epoch,

        "kl_weight": kl_weight,

        "train_loss": float(np.mean(losses)),

        "train_expected_ce": float(
            np.mean(expected_ce_values)
        ),

        "train_kl": float(
            np.mean(kl_values)
        ),

        "successful_updates": len(losses),

        "skipped_updates": skipped_updates,

        "runtime_seconds": round(elapsed, 3),
    }


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def evaluate_loss(
    model,
    architecture,
    patients,
):

    model.eval()

    losses = []
    probabilities = []
    labels = []

    for patient in patients:

        x = load_patient_bag(patient).to(DEVICE)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=AMP_ENABLED,
        ):

            output = model(x)

        loss, _ = compute_loss(
            architecture,
            output,
            patient["label"],
            KL_WEIGHT_FINAL,
        )

        probability = (
            output["probability"]
            .detach()
            .float()
            .reshape(-1)
        )

        if probability.numel() != 2:
            raise ValueError(
                "Expected two-class patient probability."
            )

        if not finite_tensor(probability):
            raise FloatingPointError(
                "Non-finite validation prediction."
            )

        if abs(
            probability.sum().item() - 1.0
        ) > 1e-4:

            raise FloatingPointError(
                "Validation probabilities do not sum to one."
            )

        losses.append(safe_float(loss))

        probabilities.append(
            float(probability[1].item())
        )

        labels.append(
            patient["label"]
        )

        del x, output, loss

    return {

        "loss": float(np.mean(losses)),

        "probabilities": probabilities,

        "labels": labels,
    }


# ============================================================
# HELD-OUT FOLD PREDICTION
# ============================================================

@torch.no_grad()
def predict_patients(
    model,
    patients,
    fold,
):

    model.eval()

    predictions = []

    for patient in patients:

        x = load_patient_bag(patient).to(DEVICE)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=AMP_ENABLED,
        ):

            output = model(x)

        probability = (
            output["probability"]
            .detach()
            .float()
            .reshape(-1)
        )

        alpha = (
            output["alpha"]
            .detach()
            .float()
            .reshape(-1)
        )

        if probability.numel() != 2:
            raise ValueError(
                "Invalid prediction probability shape."
            )

        if alpha.numel() != 2:
            raise ValueError(
                "Invalid Dirichlet alpha shape."
            )

        if not finite_tensor(probability):
            raise FloatingPointError(
                "Non-finite test probability."
            )

        def extract_scalar(key):

            value = output[key].detach().float()

            return float(
                value.mean().item()
            )

        attention = (
            output["attention"]
            .detach()
            .float()
            .reshape(-1)
        )

        attention = attention.clamp_min(1e-12)

        attention_entropy = float(
            -torch.sum(
                attention * torch.log(attention)
            ).item()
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

            "total_evidence": extract_scalar(
                "total_evidence"
            ),

            "insufficiency": extract_scalar(
                "insufficiency"
            ),

            "conflict": extract_scalar(
                "conflict"
            ),

            "raw_jsd": extract_scalar(
                "raw_jsd"
            ),

            "attention_entropy": attention_entropy,

            "slice_count": patient["slices"],
        })

        del x, output

    return predictions


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(predictions):

    y_true = np.asarray(
        [p["label"] for p in predictions],
        dtype=int,
    )

    y_prob = np.asarray(
        [p["probability_positive"] for p in predictions],
        dtype=float,
    )

    y_pred = (
        y_prob >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else None
    )

    auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) == 2
        else None
    )

    return {

        "patients": len(y_true),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "sensitivity": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "specificity": (
            float(specificity)
            if specificity is not None
            else None
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "roc_auc": auc,

        "brier_score": float(
            np.mean(
                (y_prob - y_true) ** 2
            )
        ),
    }


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_best_checkpoint(
    model,
    fold,
    epoch,
    validation_loss,
    training_seed,
):

    fold_dir = (
        OUTPUT_DIR
        / f"fold_{fold}"
    )

    fold_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        fold_dir
        / "best_model.pt"
    )

    torch.save({

        "step": "20D",

        "fold": fold,

        "best_epoch": epoch,

        "validation_loss": validation_loss,

        "model_state_dict": model.state_dict(),

        "model_parameters": sum(
            p.numel()
            for p in model.parameters()
        ),

        "training_seed": training_seed,

        "configuration": {

            "max_epochs": MAX_EPOCHS,

            "early_stopping_patience": (
                EARLY_STOPPING_PATIENCE
            ),

            "learning_rate": LEARNING_RATE,

            "weight_decay": WEIGHT_DECAY,

            "gradient_clip_norm": GRAD_CLIP_NORM,

            "kl_schedule": KL_SCHEDULE,

            "final_kl_weight": KL_WEIGHT_FINAL,

            "amp": AMP_ENABLED,

            "activation_checkpointing": (
                ACTIVATION_CHECKPOINTING
            ),

            "encoder_chunk_size": (
                ENCODER_CHUNK_SIZE
            ),
        },

    }, path)

    return path


# ============================================================
# TRAIN ONE FOLD
# ============================================================

def train_fold(
    fold,
    folds_df,
    bag_index,
    architecture,
):

    print("\n" + "=" * 88)
    print(f"STARTING ECD-MIL FOLD {fold}")
    print("=" * 88)

    training_seed = seed_worker_for_fold(fold)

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
            f"Train/test leakage in fold {fold}"
        )

    train_patients = [
        bag_index[patient_id]
        for patient_id in train_ids
    ]

    test_patients = [
        bag_index[patient_id]
        for patient_id in test_ids
    ]

    train_labels = [
        patient["label"]
        for patient in train_patients
    ]

    test_labels = [
        patient["label"]
        for patient in test_patients
    ]

    if len(set(train_labels)) != 2:

        raise RuntimeError(
            f"Fold {fold} training data lacks both classes."
        )

    if len(set(test_labels)) != 2:

        raise RuntimeError(
            f"Fold {fold} test data lacks both classes."
        )

    # Internal validation split from fold training patients only.
    inner_train, validation = train_test_split(
        train_patients,
        test_size=VALIDATION_FRACTION,
        random_state=training_seed,
        stratify=train_labels,
    )

    if set(
        p["patient_id"] for p in inner_train
    ) & set(
        p["patient_id"] for p in validation
    ):

        raise RuntimeError(
            "Internal training/validation leakage."
        )

    if set(
        p["patient_id"] for p in validation
    ) & set(test_ids):

        raise RuntimeError(
            "Validation/test leakage."
        )

    print(
        f"Fold {fold}: train={len(inner_train)}, "
        f"validation={len(validation)}, "
        f"test={len(test_patients)}"
    )

    print(
        "Training class counts:",
        {
            0: sum(
                p["label"] == 0
                for p in inner_train
            ),
            1: sum(
                p["label"] == 1
                for p in inner_train
            ),
        },
    )

    print(
        "Validation class counts:",
        {
            0: sum(
                p["label"] == 0
                for p in validation
            ),
            1: sum(
                p["label"] == 1
                for p in validation
            ),
        },
    )

    # Fresh random initialization for every fold.
    model = create_model(architecture)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=AMP_ENABLED,
    )

    fold_dir = OUTPUT_DIR / f"fold_{fold}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history = []

    best_validation_loss = float("inf")
    best_epoch = None
    best_checkpoint = None

    epochs_without_improvement = 0

    fold_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        print("\n" + "-" * 78)
        print(
            f"FOLD {fold} | EPOCH {epoch}/{MAX_EPOCHS}"
        )
        print("-" * 78)

        train_result = train_one_epoch(
            model=model,
            architecture=architecture,
            optimizer=optimizer,
            scaler=scaler,
            patients=inner_train,
            epoch=epoch,
            fold=fold,
        )

        validation_result = evaluate_loss(
            model,
            architecture,
            validation,
        )

        validation_loss = (
            validation_result["loss"]
        )

        improved = (
            validation_loss
            < best_validation_loss - 1e-7
        )

        epoch_record = {

            **train_result,

            "fold": fold,

            "validation_loss": validation_loss,

            "validation_patients": len(validation),

            "best_so_far": improved,

            "gradscaler_scale": float(
                scaler.get_scale()
            ),
        }

        history.append(epoch_record)

        print(
            f"\nFold {fold} Epoch {epoch}: "
            f"train_loss={train_result['train_loss']:.6f}, "
            f"val_loss={validation_loss:.6f}, "
            f"KL={train_result['kl_weight']:.3f}"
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
            )

            print(
                f"BEST CHECKPOINT SAVED: {best_checkpoint}"
            )

        else:

            epochs_without_improvement += 1

            print(
                "No validation improvement: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        pd.DataFrame(history).to_csv(
            fold_dir / "training_history.csv",
            index=False,
        )

        # Preserve an epoch-level training state for recovery.
        torch.save({

            "fold": fold,

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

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
                f"EARLY STOPPING at epoch {epoch}."
            )

            break

    if best_checkpoint is None:

        raise RuntimeError(
            f"No best checkpoint produced for fold {fold}"
        )

    # --------------------------------------------------------
    # Load the best validation checkpoint.
    # Evaluate the held-out fold exactly once.
    # --------------------------------------------------------

    checkpoint_data = torch.load(
        best_checkpoint,
        map_location=DEVICE,
        weights_only=False,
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

    pd.DataFrame(
        test_predictions
    ).to_csv(
        fold_dir / "heldout_test_predictions.csv",
        index=False,
    )

    fold_runtime = (
        time.perf_counter() - fold_start
    )

    fold_summary = {

        "fold": fold,

        "training_patients": len(inner_train),

        "validation_patients": len(validation),

        "heldout_test_patients": len(test_patients),

        "best_epoch": best_epoch,

        "best_validation_loss": best_validation_loss,

        "epochs_completed": len(history),

        "training_runtime_seconds": round(
            fold_runtime,
            3,
        ),

        "best_checkpoint": str(best_checkpoint),

        "test_metrics": test_metrics,

        "training_skipped_updates": sum(
            item["skipped_updates"]
            for item in history
        ),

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
        f"\nFold {fold} completed in "
        f"{fold_runtime / 60:.2f} minutes."
    )

    del model, optimizer, scaler, checkpoint_data

    clear_memory()

    return fold_summary, test_predictions


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nECD-MIL STEP 20D")
    print("FIVE-FOLD PATIENT-LEVEL TRAINING")
    print("=" * 88)

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {DEVICE}")

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this training configuration."
        )

    gpu = torch.cuda.get_device_properties(0)

    print(f"GPU: {gpu.name}")

    print(
        f"Dedicated memory: "
        f"{gpu.total_memory / 2**30:.2f} GB"
    )

    # --------------------------------------------------------
    # Load architecture
    # --------------------------------------------------------

    architecture = load_architecture()

    print("\nArchitecture imported successfully.")

    # --------------------------------------------------------
    # Load primary cohort bags
    # --------------------------------------------------------

    bag_index = load_bag_index()

    print(
        f"\nPrimary cohort bags found: {len(bag_index)}"
    )

    cohort_counts = {}

    for patient in bag_index.values():

        cohort_counts[patient["cohort"]] = (
            cohort_counts.get(
                patient["cohort"],
                0,
            ) + 1
        )

    print("Cohort counts:", cohort_counts)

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

    print("Label counts:", label_counts)

    if len(bag_index) != 122:

        raise RuntimeError(
            f"Expected 122 primary bags, found {len(bag_index)}"
        )

    # --------------------------------------------------------
    # Load and validate preserved folds
    # --------------------------------------------------------

    folds_df = load_preserved_folds(
        bag_index
    )

    print(
        "\nPreserved fold assignments verified."
    )

    print(
        folds_df.groupby(
            ["fold", "role"]
        ).size().to_string()
    )

    # Save an audit copy of the input metadata only.
    # Original assignments are never modified.
    folds_df.to_csv(
        OUTPUT_DIR
        / "input_fold_assignments_audit_copy.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Train folds sequentially
    # --------------------------------------------------------

    fold_summaries = []
    all_predictions = []

    overall_start = time.perf_counter()

    for fold in FOLDS:

        summary, predictions = train_fold(
            fold=fold,
            folds_df=folds_df,
            bag_index=bag_index,
            architecture=architecture,
        )

        fold_summaries.append(summary)

        all_predictions.extend(
            predictions
        )

        # Save progress after each completed fold.
        pd.DataFrame(
            all_predictions
        ).to_csv(
            OUTPUT_DIR
            / "completed_fold_predictions.csv",
            index=False,
        )

        with (
            OUTPUT_DIR
            / "completed_fold_summaries.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                fold_summaries,
                file,
                indent=4,
            )

    # --------------------------------------------------------
    # Pooled OOF metrics
    # --------------------------------------------------------

    all_predictions_df = pd.DataFrame(
        all_predictions
    )

    all_predictions_df.to_csv(
        OUTPUT_DIR
        / "ecd_mil_oof_predictions.csv",
        index=False,
    )

    if len(all_predictions_df) != 122:

        raise RuntimeError(
            "Expected exactly 122 held-out predictions."
        )

    if all_predictions_df["patient_id"].nunique() != 122:

        raise RuntimeError(
            "Duplicate or missing OOF patient predictions."
        )

    pooled_metrics = calculate_metrics(
        all_predictions
    )

    # --------------------------------------------------------
    # Per-fold summary table
    # --------------------------------------------------------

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
        }

        row.update(
            summary["test_metrics"]
        )

        fold_metric_rows.append(row)

    pd.DataFrame(
        fold_metric_rows
    ).to_csv(
        OUTPUT_DIR
        / "fold_metrics.csv",
        index=False,
    )

    overall_runtime = (
        time.perf_counter() - overall_start
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    final_summary = {

        "step": "20D",

        "model": (
            "ECD-MIL - Evidence-Conflict "
            "Decomposition Multiple Instance Learning"
        ),

        "architecture_script": str(MODEL_SCRIPT),

        "primary_patient_count": len(bag_index),

        "cohort_counts": cohort_counts,

        "label_counts": label_counts,

        "preserved_fold_file": str(FOLD_FILE),

        "folds": fold_summaries,

        "pooled_oof_metrics": pooled_metrics,

        "training_configuration": {

            "max_epochs": MAX_EPOCHS,

            "early_stopping_patience": (
                EARLY_STOPPING_PATIENCE
            ),

            "validation_fraction": VALIDATION_FRACTION,

            "optimizer": "AdamW",

            "learning_rate": LEARNING_RATE,

            "weight_decay": WEIGHT_DECAY,

            "gradient_clip_norm": GRAD_CLIP_NORM,

            "amp": AMP_ENABLED,

            "gradscaler": AMP_ENABLED,

            "activation_checkpointing": (
                ACTIVATION_CHECKPOINTING
            ),

            "encoder_chunk_size": (
                ENCODER_CHUNK_SIZE
            ),

            "kl_schedule": KL_SCHEDULE,

            "final_kl_weight": KL_WEIGHT_FINAL,

            "seed": SEED,
        },

        "runtime_seconds": round(
            overall_runtime,
            3,
        ),

        "oof_prediction_count": len(
            all_predictions_df
        ),

        "independent_external_validation": False,

        "source_label_confounding": True,

        "clinical_performance_claim": False,

        "status": "COMPLETED",
    }

    with (
        OUTPUT_DIR
        / "step20d_final_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 88)
    print("STEP 20D COMPLETED")
    print("=" * 88)

    print("\nPOOLED OOF METRICS")

    print(
        json.dumps(
            pooled_metrics,
            indent=4,
        )
    )

    print(
        f"\nTotal runtime: "
        f"{overall_runtime / 3600:.2f} hours"
    )

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    print(
        "\nIMPORTANT: These are internal patient-level "
        "cross-validation results. The primary cohort "
        "has complete source-label confounding."
    )


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(
            "\nSTEP 20D FAILED:"
            f"\n{type(error).__name__}: {error}"
        )

        traceback.print_exc()

        raise
