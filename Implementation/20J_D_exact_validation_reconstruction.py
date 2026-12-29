
from pathlib import Path
import json
import gc
import hashlib
import importlib.util

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)

from torch.utils.checkpoint import checkpoint


# ============================================================
# STEP 20J-D
# EXACT INTERNAL VALIDATION RECONSTRUCTION
# Reproduces Step20H validation objective and forward procedure
# ============================================================

ROOT = Path(__file__).resolve().parent

STEP20H = (
    ROOT / "results" / "model_development"
    / "step20h_ecd_mil_v2_retraining"
)

MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"

BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

FOLD_FILE = (
    STEP20H / "input_fold_assignments_audit_copy.csv"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step20j_d_exact_validation_reconstruction"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]

SEED = 42
VALIDATION_FRACTION = 0.15

AMP_ENABLED = True
ENCODER_CHUNK_SIZE = 1

KL_WEIGHT_FINAL = 0.1

EXPECTED_PATIENTS = 122
EXPECTED_FOLD_ROWS = 610

COHORTS = {
    "CPTAC-PDA",
    "TCIA-Pancreas-CT",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 1. UTILITIES
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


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


def load_architecture():

    if not MODEL_SCRIPT.exists():
        raise FileNotFoundError(MODEL_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "ecd_mil_step20jd",
        MODEL_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load ECD-MIL architecture."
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
# 2. PATIENT BAG LOADING
# ============================================================

def load_patient_index():

    if not BAG_DIR.exists():
        raise FileNotFoundError(BAG_DIR)

    index = {}

    for path in sorted(
        BAG_DIR.glob("*_bag.npz")
    ):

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
                np.asarray(data["patient_id"]).item()
            )

            label = int(
                np.asarray(data["label"]).item()
            )

            cohort = str(
                np.asarray(data["cohort"]).item()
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

            if patient_id in index:
                raise RuntimeError(
                    f"Duplicate patient bag: {patient_id}"
                )

            index[patient_id] = {
                "patient_id": patient_id,
                "label": label,
                "cohort": cohort,
                "path": path,
                "slices": int(len(images)),
            }

    if len(index) != EXPECTED_PATIENTS:
        raise RuntimeError(
            f"Expected {EXPECTED_PATIENTS} bags; "
            f"found {len(index)}."
        )

    return index


def load_bag(patient):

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
        raise FloatingPointError(
            f"Non-finite bag: {patient['patient_id']}"
        )

    if len(images) != patient["slices"]:
        raise RuntimeError(
            f"Bag length mismatch: {patient['patient_id']}"
        )

    return torch.from_numpy(
        np.ascontiguousarray(images)
    ).to(DEVICE)


# ============================================================
# 3. EXACT STEP20H FORWARD PROCEDURE
# ============================================================

def forward_stable(model, ct_bag):

    # FP16 encoder only.
    if AMP_ENABLED:

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=DEVICE.type == "cuda",
        ):

            features = model.encode_slices(
                ct_bag
            )

    else:

        features = model.encode_slices(
            ct_bag
        )

    # FP32 remainder, exactly as Step20H.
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
        1.0 + patient_positive,
        1.0 + patient_negative,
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
# 4. EXACT STEP20H EVIDENTIAL LOSS
# ============================================================

def compute_exact_evidential_loss(
    architecture,
    output,
    label,
):

    alpha = output["alpha"].float()

    loss_parts = architecture.evidential_loss(
        alpha,
        int(label),
        kl_weight=KL_WEIGHT_FINAL,
    )

    total = loss_parts["total"].float()

    expected_ce = loss_parts["expected_ce"].float()

    kl = loss_parts["kl"].float()

    if not finite_tensor(total):
        raise FloatingPointError(
            "Non-finite evidential loss."
        )

    return {
        "total": scalar(total),
        "expected_ce": scalar(expected_ce),
        "kl": scalar(kl),
    }


# ============================================================
# 5. EXACT PATIENT INFERENCE
# ============================================================

@torch.inference_mode()
def infer_patient(
    model,
    architecture,
    patient,
):

    x = load_bag(patient)

    output = forward_stable(
        model,
        x,
    )

    loss_parts = compute_exact_evidential_loss(
        architecture,
        output,
        patient["label"],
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

    result = {

        "patient_id": patient["patient_id"],

        "cohort": patient["cohort"],

        "label": int(patient["label"]),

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

        "negative_class_evidence": float(
            alpha[0].item() - 1.0
        ),

        "positive_class_evidence": float(
            alpha[1].item() - 1.0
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

        "attention_entropy": scalar(
            attention_entropy
        ),

        "evidential_total_loss": (
            loss_parts["total"]
        ),

        "expected_ce": (
            loss_parts["expected_ce"]
        ),

        "kl": (
            loss_parts["kl"]
        ),

        "slice_count": int(len(x)),
    }

    del x, output

    return result


# ============================================================
# 6. METRICS
# ============================================================

def calculate_metrics(df):

    y = df["label"].to_numpy(dtype=int)

    p = df["probability_positive"].to_numpy(
        dtype=float
    )

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {

        "patients": int(len(df)),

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

        "sensitivity": float(
            tp / (tp + fn)
        ) if tp + fn else None,

        "specificity": float(
            tn / (tn + fp)
        ) if tn + fp else None,

        "roc_auc": float(
            roc_auc_score(y, p)
        ),

        "brier_score": float(
            brier_score_loss(y, p)
        ),

        "log_loss": float(
            log_loss(
                y,
                np.clip(p, 1e-7, 1 - 1e-7),
                labels=[0, 1],
            )
        ),
    }


# ============================================================
# 7. MAIN RECONSTRUCTION
# ============================================================

def main():

    print("=" * 88)
    print("STEP 20J-D — EXACT VALIDATION RECONSTRUCTION")
    print("=" * 88)

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Step20H:", STEP20H)
    print("Output:", OUTPUT)

    for path in [
        STEP20H,
        MODEL_SCRIPT,
        BAG_DIR,
        FOLD_FILE,
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    architecture = load_architecture()

    if not hasattr(
        architecture,
        "evidential_loss",
    ):
        raise RuntimeError(
            "Architecture does not expose evidential_loss."
        )

    patient_index = load_patient_index()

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

    print("\nPatient bags:", len(patient_index))
    print("Fold assignment rows:", len(folds_df))

    # Preserve a record of original input hashes.
    input_hashes = {
        "fold_assignments": sha256(FOLD_FILE),
        "architecture": sha256(MODEL_SCRIPT),
    }

    all_validation = []
    all_test_rechecks = []
    fold_reports = []

    # --------------------------------------------------------
    # FOLD LOOP
    # --------------------------------------------------------

    for fold in FOLDS:

        print("\n" + "=" * 88)
        print(f"FOLD {fold}")
        print("=" * 88)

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
                f"Fold {fold}: train/test overlap."
            )

        train_patients = [
            patient_index[x] for x in train_ids
        ]

        test_patients = [
            patient_index[x] for x in test_ids
        ]

        train_labels = [
            p["label"] for p in train_patients
        ]

        training_seed = SEED + fold

        inner_train, validation = train_test_split(
            train_patients,
            test_size=VALIDATION_FRACTION,
            random_state=training_seed,
            stratify=train_labels,
        )

        if len(validation) != 15:
            raise RuntimeError(
                f"Fold {fold}: expected 15 validation patients; "
                f"found {len(validation)}."
            )

        validation_ids = {
            p["patient_id"] for p in validation
        }

        if validation_ids & set(test_ids):
            raise RuntimeError(
                f"Fold {fold}: validation/test overlap."
            )

        print(
            f"Inner train={len(inner_train)} | "
            f"Validation={len(validation)} | "
            f"Held-out={len(test_patients)}"
        )

        checkpoint_path = (
            STEP20H / f"fold_{fold}" / "best_model.pt"
        )

        history_path = (
            STEP20H / f"fold_{fold}" / "training_history.csv"
        )

        saved_test_path = (
            STEP20H / f"fold_{fold}"
            / "heldout_test_predictions.csv"
        )

        for path in [
            checkpoint_path,
            history_path,
            saved_test_path,
        ]:

            if not path.exists():
                raise FileNotFoundError(path)

        input_hashes[f"fold_{fold}_checkpoint"] = (
            sha256(checkpoint_path)
        )

        checkpoint_data = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False,
        )

        model = architecture.ECDMILResNet18(
            encoder_chunk_size=ENCODER_CHUNK_SIZE
        ).to(DEVICE)

        model.load_state_dict(
            checkpoint_data["model_state_dict"],
            strict=True,
        )

        model.eval()

        best_epoch = int(
            checkpoint_data["best_epoch"]
        )

        # ----------------------------------------------------
        # INTERNAL VALIDATION
        # ----------------------------------------------------

        validation_rows = []

        for index, patient in enumerate(
            validation,
            start=1,
        ):

            result = infer_patient(
                model,
                architecture,
                patient,
            )

            result["fold"] = fold
            result["split"] = "internal_validation"

            validation_rows.append(result)

            if index % 5 == 0 or index == len(validation):

                print(
                    f"Validation inference: "
                    f"{index}/{len(validation)}"
                )

        validation_df = pd.DataFrame(
            validation_rows
        )

        # EXACT Step20H objective:
        # Mean of per-patient evidential total losses.
        reconstructed_evidential_loss = float(
            validation_df[
                "evidential_total_loss"
            ].mean()
        )

        reconstructed_expected_ce = float(
            validation_df["expected_ce"].mean()
        )

        reconstructed_kl = float(
            validation_df["kl"].mean()
        )

        history = pd.read_csv(history_path)

        best_history_rows = history[
            history["epoch"] == best_epoch
        ]

        if best_history_rows.empty:
            raise RuntimeError(
                f"Fold {fold}: best epoch missing from history."
            )

        history_row = best_history_rows.iloc[0]

        recorded_evidential_loss = float(
            history_row["validation_loss"]
        )

        loss_difference = abs(
            reconstructed_evidential_loss
            - recorded_evidential_loss
        )

        validation_metrics = calculate_metrics(
            validation_df
        )

        # ----------------------------------------------------
        # HELD-OUT PREDICTION RECHECK
        # ----------------------------------------------------

        test_rows = []

        for index, patient in enumerate(
            test_patients,
            start=1,
        ):

            result = infer_patient(
                model,
                architecture,
                patient,
            )

            result["fold"] = fold
            result["split"] = "heldout"

            test_rows.append(result)

            if index % 10 == 0 or index == len(test_patients):

                print(
                    f"Held-out recheck: "
                    f"{index}/{len(test_patients)}"
                )

        test_df = pd.DataFrame(test_rows)

        saved_test = pd.read_csv(
            saved_test_path
        )

        merged = test_df.merge(
            saved_test,
            on=["fold", "patient_id"],
            suffixes=("_new", "_saved"),
            validate="one_to_one",
        )

        probability_difference = np.abs(
            merged["probability_positive_new"].to_numpy()
            - merged["probability_positive_saved"].to_numpy()
        )

        max_probability_difference = float(
            probability_difference.max()
        )

        fold_report = {

            "fold": fold,

            "training_seed": training_seed,

            "inner_training_patients": len(inner_train),

            "validation_patients": len(validation),

            "heldout_patients": len(test_patients),

            "best_epoch": best_epoch,

            "kl_weight": KL_WEIGHT_FINAL,

            "recorded_validation_loss": (
                recorded_evidential_loss
            ),

            "reconstructed_evidential_loss": (
                reconstructed_evidential_loss
            ),

            "reconstructed_expected_ce": (
                reconstructed_expected_ce
            ),

            "reconstructed_kl": (
                reconstructed_kl
            ),

            "validation_loss_absolute_difference": (
                loss_difference
            ),

            "validation_metrics": validation_metrics,

            "max_heldout_probability_difference": (
                max_probability_difference
            ),

            "validation_loss_match": (
                loss_difference < 1e-4
            ),

            "heldout_prediction_match": (
                max_probability_difference < 1e-4
            ),

            "validation_split_patient_ids": (
                sorted(validation_ids)
            ),
        }

        fold_reports.append(fold_report)

        all_validation.extend(validation_rows)
        all_test_rechecks.extend(test_rows)

        print("\nExact validation objective comparison:")

        print(
            "Recorded evidential loss:",
            recorded_evidential_loss,
        )

        print(
            "Reconstructed evidential loss:",
            reconstructed_evidential_loss,
        )

        print(
            "Reconstructed expected CE:",
            reconstructed_expected_ce,
        )

        print(
            "Reconstructed KL:",
            reconstructed_kl,
        )

        print(
            "Absolute difference:",
            loss_difference,
        )

        print(
            "\nMaximum held-out probability difference:",
            max_probability_difference,
        )

        print(
            "Validation loss match:",
            fold_report["validation_loss_match"],
        )

        print(
            "Held-out prediction match:",
            fold_report["heldout_prediction_match"],
        )

        del model, checkpoint_data

        clear_memory()

    # ========================================================
    # 8. SAVE NEW AUDIT OUTPUTS
    # ========================================================

    validation_df = pd.DataFrame(
        all_validation
    )

    heldout_df = pd.DataFrame(
        all_test_rechecks
    )

    validation_df.to_csv(
        OUTPUT
        / "step20j_d_internal_validation_predictions.csv",
        index=False,
    )

    heldout_df.to_csv(
        OUTPUT
        / "step20j_d_heldout_reconstruction.csv",
        index=False,
    )

    pd.DataFrame(fold_reports).to_csv(
        OUTPUT
        / "step20j_d_fold_reconstruction_checks.csv",
        index=False,
    )

    global_validation_metrics = calculate_metrics(
        validation_df
    )

    all_loss_checks = all(
        x["validation_loss_match"]
        for x in fold_reports
    )

    all_prediction_checks = all(
        x["heldout_prediction_match"]
        for x in fold_reports
    )

    final_hashes = {
        "fold_assignments": sha256(FOLD_FILE),
        "architecture": sha256(MODEL_SCRIPT),
    }

    for fold in FOLDS:

        checkpoint_path = (
            STEP20H / f"fold_{fold}" / "best_model.pt"
        )

        final_hashes[f"fold_{fold}_checkpoint"] = (
            sha256(checkpoint_path)
        )

    hashes_unchanged = (
        input_hashes == final_hashes
    )

    summary = {

        "step": "20J-D",

        "purpose": (
            "Exact reconstruction of Step20H internal "
            "validation objective and held-out predictions."
        ),

        "validation_patients": len(validation_df),

        "kl_weight": KL_WEIGHT_FINAL,

        "loss_definition": (
            "Architecture evidential_loss total, averaged "
            "per patient, using Step20H forward_stable."
        ),

        "fold_checks": fold_reports,

        "global_validation_metrics": (
            global_validation_metrics
        ),

        "all_validation_losses_match": (
            all_loss_checks
        ),

        "all_heldout_predictions_match": (
            all_prediction_checks
        ),

        "original_input_hashes_unchanged": (
            hashes_unchanged
        ),

        "input_hashes": input_hashes,

        "final_hashes": final_hashes,

        "original_files_modified": False,

        "threshold_policy": (
            "Existing threshold 0.5. No threshold tuning."
        ),

        "source_label_confounding": True,

        "clinical_performance_claim": False,
    }

    with (
        OUTPUT / "step20j_d_reconstruction_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            default=str,
        )

    # ========================================================
    # 9. FINAL REPORT
    # ========================================================

    print("\n" + "=" * 88)
    print("STEP 20J-D FINAL STATUS")
    print("=" * 88)

    print(
        "Validation patients:",
        len(validation_df),
    )

    print(
        "Validation loss checks:",
        sum(
            x["validation_loss_match"]
            for x in fold_reports
        ),
        "/ 5",
    )

    print(
        "Held-out prediction checks:",
        sum(
            x["heldout_prediction_match"]
            for x in fold_reports
        ),
        "/ 5",
    )

    print(
        "Original input hashes unchanged:",
        hashes_unchanged,
    )

    print("\nGlobal validation metrics:")

    print(
        json.dumps(
            global_validation_metrics,
            indent=4,
        )
    )

    print("\nOutput directory:")
    print(OUTPUT)

    if (
        all_loss_checks
        and all_prediction_checks
        and hashes_unchanged
    ):

        print(
            "\nSTATUS: EXACT_RECONSTRUCTION_VERIFIED"
        )

    else:

        print(
            "\nSTATUS: RECONSTRUCTION_REQUIRES_REVIEW"
        )

    print(
        "\nOriginal Step20H checkpoints, histories, "
        "predictions, and fold assignments remain unchanged."
    )


if __name__ == "__main__":

    main()
 