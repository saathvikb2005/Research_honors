
from pathlib import Path
import csv
import json
import importlib.util
import gc
import math
import traceback

import torch
import torch.nn.functional as F


# ============================================================
# STEP 20C-A
# ECD-MIL TRAINING READINESS AUDIT
#
# Purpose:
# 1. Verify architecture and checkpoint compatibility.
# 2. Inspect the preserved primary cohort manifest.
# 3. Verify the preserved five-fold assignment file.
# 4. Locate existing single-channel Model 1 CT bags.
# 5. Inspect one real CT bag without modifying it.
# 6. Test evidential loss and KL annealing.
# 7. Test gradients and optimizer update.
# 8. Test real architecture inference and AMP compatibility.
# 9. Estimate GPU feasibility.
#
# No model training.
# No fold regeneration.
# No checkpoint overwrite.
# No dataset modification.
# ============================================================


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"

CHECKPOINT_PATH = (
    ROOT
    / "results"
    / "model_development"
    / "step20a_ecd_mil_architecture"
    / "ecd_mil_resnet18_architecture_initial.pt"
)

MANIFEST_PATH = (
    ROOT
    / "results"
    / "cohort_phase"
    / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

FOLD_PATH = (
    ROOT
    / "results"
    / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

CT_BAG_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step06_primary_cohort_v2"
    / "patient_bags"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20c_a_training_readiness"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
EXPECTED_PATIENTS = 122
EXPECTED_FOLDS = 5
EXPECTED_FOLD_ROWS = 610

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. RESULT MANAGEMENT
# ============================================================

RESULTS = []


def record(name, passed, detail=""):

    passed = bool(passed)

    RESULTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
        "detail": str(detail),
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{name}"
        + (f" | {detail}" if detail else "")
    )


def section(title):

    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def finite_tensor(tensor):

    return bool(
        torch.isfinite(tensor).all().item()
    )


def find_column(fieldnames, candidates):

    if not fieldnames:
        return None

    lookup = {
        str(name).strip().lower(): name
        for name in fieldnames
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


# ============================================================
# 3. FILE EXISTENCE AUDIT
# ============================================================

def audit_required_files():

    section("TEST GROUP 1: REQUIRED FILES")

    required = {
        "model_script": MODEL_SCRIPT,
        "architecture_checkpoint": CHECKPOINT_PATH,
        "integrated_manifest": MANIFEST_PATH,
        "preserved_fold_assignments": FOLD_PATH,
        "original_ct_bag_directory": CT_BAG_DIR,
    }

    for name, path in required.items():

        exists = path.exists()

        record(
            f"required_{name}",
            exists,
            str(path),
        )

    return all(path.exists() for path in required.values())


# ============================================================
# 4. ARCHITECTURE AND CHECKPOINT AUDIT
# ============================================================

def load_architecture():

    spec = importlib.util.spec_from_file_location(
        "ecd_mil_step20a",
        MODEL_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot import model script: {MODEL_SCRIPT}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model = module.ECDMILResNet18(
        encoder_chunk_size=1
    ).to(DEVICE)

    incompatibility = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint, module, incompatibility


def audit_architecture(model, checkpoint, incompatibility):

    section("TEST GROUP 2: ARCHITECTURE AND CHECKPOINT")

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    record(
        "strict_checkpoint_loading",
        len(incompatibility.missing_keys) == 0
        and len(incompatibility.unexpected_keys) == 0,
        (
            f"missing={len(incompatibility.missing_keys)}, "
            f"unexpected={len(incompatibility.unexpected_keys)}"
        ),
    )

    record(
        "expected_parameter_count",
        parameter_count == 11_367_619,
        f"parameters={parameter_count:,}",
    )

    record(
        "trainable_parameters_available",
        trainable_parameters == parameter_count,
        f"trainable={trainable_parameters:,}",
    )

    print(
        "Checkpoint keys:",
        list(checkpoint.keys()),
    )

    print(f"Total parameters: {parameter_count:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")

    return parameter_count


# ============================================================
# 5. MANIFEST AUDIT
# ============================================================

def read_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)
        rows = list(reader)

        return reader.fieldnames, rows



def audit_manifest():

    section("TEST GROUP 3: PRIMARY COHORT MANIFEST")

    fieldnames, rows = read_csv(MANIFEST_PATH)

    print("Manifest columns:")
    print(fieldnames)

    patient_col = find_column(
        fieldnames,
        [
            "patient_id",
            "patient",
            "case_id",
            "subject_id",
        ],
    )

    label_col = find_column(
        fieldnames,
        [
            "label",
            "binary_label",
            "target",
            "class_label",
        ],
    )

    cohort_col = find_column(
        fieldnames,
        [
            "cohort",
            "dataset",
            "source",
        ],
    )

    if patient_col is None or cohort_col is None:

        record(
            "manifest_required_columns",
            False,
            (
                f"patient_col={patient_col}, "
                f"cohort_col={cohort_col}"
            ),
        )

        return None

    all_patient_ids = {
        str(row[patient_col]).strip()
        for row in rows
        if row.get(patient_col)
    }

    # The primary five-fold cohort contains CPTAC and TCIA.
    # MSD remains reserved for positive-only external evaluation.
    primary_cohorts = {
        "CPTAC-PDA",
        "TCIA-Pancreas-CT",
    }

    primary_rows = [
        row
        for row in rows
        if str(row.get(cohort_col, "")).strip()
        in primary_cohorts
    ]

    primary_patient_ids = {
        str(row[patient_col]).strip()
        for row in primary_rows
        if row.get(patient_col)
    }

    label_summary = {}
    cohort_summary = {}

    for row in rows:

        cohort = str(row.get(cohort_col, "")).strip()

        cohort_summary[cohort] = (
            cohort_summary.get(cohort, 0) + 1
        )

        if label_col:

            label = str(row.get(label_col, "")).strip()

            label_summary[label] = (
                label_summary.get(label, 0) + 1
            )

    primary_cohort_summary = {}

    for row in primary_rows:

        cohort = str(row.get(cohort_col, "")).strip()

        primary_cohort_summary[cohort] = (
            primary_cohort_summary.get(cohort, 0) + 1
        )

    print("Full manifest patients:", len(all_patient_ids))
    print("Primary cohort patients:", len(primary_patient_ids))
    print("Full cohort summary:", cohort_summary)
    print("Primary cohort summary:", primary_cohort_summary)
    print("Label summary:", label_summary)

    record(
        "manifest_full_patient_count",
        len(all_patient_ids) == 171,
        f"unique={len(all_patient_ids)}",
    )

    record(
        "manifest_unique_patient_count",
        len(primary_patient_ids) == EXPECTED_PATIENTS,
        f"primary_unique={len(primary_patient_ids)}",
    )

    record(
        "manifest_row_count",
        len(rows) == 171,
        f"rows={len(rows)}",
    )

    record(
        "primary_cohort_row_count",
        len(primary_rows) == EXPECTED_PATIENTS,
        f"rows={len(primary_rows)}",
    )

    record(
        "primary_cohort_patient_uniqueness",
        len(primary_patient_ids) == len(primary_rows),
        (
            f"rows={len(primary_rows)}, "
            f"unique={len(primary_patient_ids)}"
        ),
    )

    record(
        "primary_cohort_definition",
        set(primary_cohort_summary.keys()) == primary_cohorts,
        str(primary_cohort_summary),
    )

    record(
        "manifest_label_column_available",
        label_col is not None,
        str(label_col),
    )

    return {
        "fieldnames": fieldnames,
        "rows": rows,
        "patient_col": patient_col,
        "label_col": label_col,
        "cohort_col": cohort_col,

        # Used by fold and primary CT bag audits.
        "patient_ids": primary_patient_ids,

        # Retain full manifest information separately.
        "all_patient_ids": all_patient_ids,

        "primary_rows": primary_rows,
        "label_summary": label_summary,
        "cohort_summary": cohort_summary,
        "primary_cohort_summary": primary_cohort_summary,
    }



# ============================================================
# 6. PRESERVED FOLD AUDIT
# ============================================================

def audit_folds(manifest_info):

    section("TEST GROUP 4: PRESERVED FIVE-FOLD ASSIGNMENTS")

    fieldnames, rows = read_csv(FOLD_PATH)

    print("Fold columns:")
    print(fieldnames)

    patient_col = find_column(
        fieldnames,
        [
            "patient_id",
            "patient",
            "case_id",
            "subject_id",
        ],
    )

    fold_col = find_column(
        fieldnames,
        [
            "fold",
            "fold_id",
            "outer_fold",
        ],
    )

    if patient_col is None or fold_col is None:

        record(
            "fold_required_columns",
            False,
            (
                f"patient_col={patient_col}, "
                f"fold_col={fold_col}"
            ),
        )

        return None

    patient_values = [
        str(row.get(patient_col, "")).strip()
        for row in rows
    ]

    fold_values = [
        str(row.get(fold_col, "")).strip()
        for row in rows
    ]

    unique_patients = set(patient_values)
    unique_folds = set(fold_values)

    record(
        "fold_patient_column",
        True,
        patient_col,
    )

    record(
        "fold_identifier_column",
        True,
        fold_col,
    )

    record(
        "fold_assignment_row_count",
        len(rows) == EXPECTED_FOLD_ROWS,
        f"rows={len(rows)}",
    )

    record(
        "fold_unique_patient_count",
        len(unique_patients) == EXPECTED_PATIENTS,
        f"unique={len(unique_patients)}",
    )

    record(
        "fold_count",
        len(unique_folds) == EXPECTED_FOLDS,
        f"folds={sorted(unique_folds)}",
    )

    if manifest_info is not None:

        manifest_patients = manifest_info["patient_ids"]

        record(
            "fold_manifest_patient_alignment",
            unique_patients == manifest_patients,
            (
                f"missing_from_folds="
                f"{len(manifest_patients - unique_patients)}, "
                f"extra_in_folds="
                f"{len(unique_patients - manifest_patients)}"
            ),
        )

    fold_sizes = {}

    for row in rows:

        fold = str(row.get(fold_col, "")).strip()
        patient = str(row.get(patient_col, "")).strip()

        fold_sizes.setdefault(fold, set()).add(patient)

    print("\nPatient counts by fold:")

    for fold in sorted(fold_sizes):

        print(
            f"Fold {fold}: "
            f"{len(fold_sizes[fold])} patient assignments"
        )

    # Check whether each patient appears exactly once per fold.
    appearances = {}

    for row in rows:

        patient = str(row.get(patient_col, "")).strip()
        fold = str(row.get(fold_col, "")).strip()

        appearances.setdefault(patient, []).append(fold)

    repeated_assignment_errors = []

    for patient, assigned_folds in appearances.items():

        if (
            len(assigned_folds) != EXPECTED_FOLDS
            or len(set(assigned_folds)) != EXPECTED_FOLDS
        ):

            repeated_assignment_errors.append(patient)

    record(
        "each_patient_has_five_fold_records",
        len(repeated_assignment_errors) == 0,
        (
            f"invalid_patients="
            f"{len(repeated_assignment_errors)}"
        ),
    )

    # Inspect split/role column if present.
    split_col = find_column(
        fieldnames,
        [
            "split",
            "role",
            "assignment",
            "partition",
        ],
    )

    if split_col:

        split_summary = {}

        for row in rows:

            split = str(row.get(split_col, "")).strip()

            split_summary[split] = (
                split_summary.get(split, 0) + 1
            )

        print("Split/role summary:", split_summary)

    else:

        split_summary = {}

        print(
            "No split/role column detected; "
            "preserved fold file structure will be reviewed."
        )

    return {
        "rows": rows,
        "fieldnames": fieldnames,
        "patient_col": patient_col,
        "fold_col": fold_col,
        "split_col": split_col,
        "fold_sizes": {
            fold: len(patients)
            for fold, patients in fold_sizes.items()
        },
        "split_summary": split_summary,
    }


# ============================================================
# 7. ORIGINAL CT BAG DISCOVERY
# ============================================================

SUPPORTED_BAG_EXTENSIONS = {
    ".pt",
    ".pth",
    ".npz",
    ".npy",
}


def discover_bag_files():

    files = []

    for path in CT_BAG_DIR.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_BAG_EXTENSIONS
        ):

            files.append(path)

    return sorted(files)


def match_patient_bag(patient_id, bag_files):

    exact = []

    for path in bag_files:

        if path.stem == patient_id:
            exact.append(path)

    if len(exact) == 1:
        return exact[0]

    if len(exact) > 1:
        return None

    partial = [
        path
        for path in bag_files
        if patient_id in path.stem
    ]

    if len(partial) == 1:
        return partial[0]

    return None


def inspect_bag_file(path):

    if path.suffix.lower() in {".pt", ".pth"}:

        data = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if isinstance(data, torch.Tensor):

            return {
                "container": "tensor",
                "keys": [],
                "shapes": [list(data.shape)],
                "dtypes": [str(data.dtype)],
            }

        if isinstance(data, dict):

            shapes = {}
            dtypes = {}

            for key, value in data.items():

                if isinstance(value, torch.Tensor):

                    shapes[str(key)] = list(value.shape)
                    dtypes[str(key)] = str(value.dtype)

                elif hasattr(value, "shape"):

                    shapes[str(key)] = list(value.shape)
                    dtypes[str(key)] = str(value.dtype)

            return {
                "container": "dictionary",
                "keys": [str(key) for key in data.keys()],
                "shapes": shapes,
                "dtypes": dtypes,
            }

        return {
            "container": type(data).__name__,
            "keys": [],
            "shapes": [],
            "dtypes": [],
        }

    if path.suffix.lower() == ".npy":

        import numpy as np

        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )

        return {
            "container": "numpy_array",
            "keys": [],
            "shapes": [list(array.shape)],
            "dtypes": [str(array.dtype)],
        }

    if path.suffix.lower() == ".npz":

        import numpy as np

        archive = np.load(
            path,
            allow_pickle=False,
        )

        return {
            "container": "numpy_archive",
            "keys": list(archive.files),
            "shapes": {
                key: list(archive[key].shape)
                for key in archive.files
            },
            "dtypes": {
                key: str(archive[key].dtype)
                for key in archive.files
            },
        }

    return {
        "container": "unknown",
        "keys": [],
        "shapes": [],
        "dtypes": [],
    }


def audit_ct_bags(manifest_info):

    section("TEST GROUP 5: ORIGINAL SINGLE-CHANNEL CT BAGS")

    bag_files = discover_bag_files()

    print(f"Bag directory: {CT_BAG_DIR}")
    print(f"Supported bag files discovered: {len(bag_files)}")

    record(
        "ct_bag_files_discovered",
        len(bag_files) > 0,
        f"files={len(bag_files)}",
    )

    if not bag_files:
        return None

    for path in bag_files[:10]:
        print("  ", path.relative_to(CT_BAG_DIR))

    if manifest_info is None:
        return None

    patient_ids = manifest_info["patient_ids"]

    matches = {}
    missing = []
    ambiguous = []

    for patient_id in sorted(patient_ids):

        match = match_patient_bag(
            patient_id,
            bag_files,
        )

        if match is None:

            possible = [
                path
                for path in bag_files
                if patient_id in path.stem
            ]

            if len(possible) > 1:
                ambiguous.append(patient_id)
            else:
                missing.append(patient_id)

        else:

            matches[patient_id] = match

    record(
        "patient_bag_matching",
        len(matches) == EXPECTED_PATIENTS,
        (
            f"matched={len(matches)}, "
            f"missing={len(missing)}, "
            f"ambiguous={len(ambiguous)}"
        ),
    )

    if missing:
        print("Missing bag examples:", missing[:10])

    if ambiguous:
        print("Ambiguous bag examples:", ambiguous[:10])

    # Inspect one actual bag without modifying it.
    if matches:

        patient_id = sorted(matches)[0]
        bag_path = matches[patient_id]

        print("\nInspecting one original bag:")
        print("Patient:", patient_id)
        print("File:", bag_path)

        try:

            inspection = inspect_bag_file(bag_path)

            print(
                json.dumps(
                    inspection,
                    indent=4,
                )
            )

            record(
                "sample_ct_bag_readable",
                True,
                (
                    f"patient={patient_id}, "
                    f"container={inspection['container']}"
                ),
            )

        except Exception as error:

            inspection = None

            record(
                "sample_ct_bag_readable",
                False,
                str(error),
            )

    else:

        inspection = None

    return {
        "files": bag_files,
        "matches": matches,
        "missing": missing,
        "ambiguous": ambiguous,
        "sample_inspection": inspection,
    }


# ============================================================
# 8. EVIDENTIAL LOSS IMPLEMENTATION
# ============================================================

def evidential_loss(alpha, targets, kl_weight):

    """
    Expected categorical cross-entropy under a Dirichlet
    distribution, with KL regularization toward uniform
    Dirichlet evidence.

    alpha: [batch, classes], strictly positive
    targets: [batch], integer class labels
    """

    num_classes = alpha.shape[-1]

    if alpha.ndim != 2:
        raise ValueError("alpha must have shape [batch, classes].")

    if targets.ndim != 1:
        raise ValueError("targets must have shape [batch].")

    if alpha.shape[0] != targets.shape[0]:
        raise ValueError("Batch dimensions do not match.")

    if not torch.all(alpha > 0):
        raise ValueError("Dirichlet alpha must be positive.")

    target_one_hot = F.one_hot(
        targets.long(),
        num_classes=num_classes,
    ).to(dtype=alpha.dtype)

    strength = alpha.sum(dim=1, keepdim=True)

    expected_ce = (
        target_one_hot
        * (
            torch.digamma(strength)
            - torch.digamma(alpha)
        )
    ).sum(dim=1).mean()

    adjusted_alpha = (
        target_one_hot
        + (1.0 - target_one_hot) * alpha
    )

    adjusted_strength = adjusted_alpha.sum(
        dim=1,
        keepdim=True,
    )

    log_beta_adjusted = (
        torch.lgamma(adjusted_alpha).sum(dim=1)
        - torch.lgamma(adjusted_strength.squeeze(1))
    )

    uniform_alpha = torch.ones_like(adjusted_alpha)

    log_beta_uniform = (
        torch.lgamma(uniform_alpha).sum(dim=1)
        - torch.lgamma(
            uniform_alpha.sum(dim=1)
        )
    )

    kl = (
        torch.lgamma(adjusted_strength.squeeze(1))
        - torch.lgamma(adjusted_alpha).sum(dim=1)
        - torch.lgamma(
            uniform_alpha.sum(dim=1)
        )
        + torch.lgamma(uniform_alpha).sum(dim=1)
        + (
            (adjusted_alpha - uniform_alpha)
            * (
                torch.digamma(adjusted_alpha)
                - torch.digamma(
                    adjusted_strength
                )
            )
        ).sum(dim=1)
    ).mean()

    total = expected_ce + kl_weight * kl

    return {
        "total": total,
        "expected_ce": expected_ce,
        "kl": kl,
    }


def kl_annealing_weight(
    epoch,
    warmup_epochs=10,
    maximum_weight=0.1,
):

    if warmup_epochs <= 0:
        return maximum_weight

    progress = min(
        max(epoch / warmup_epochs, 0.0),
        1.0,
    )

    return maximum_weight * progress


# ============================================================
# 9. LOSS, GRADIENT AND OPTIMIZER AUDIT
# ============================================================

def audit_evidential_loss():

    section("TEST GROUP 6: EVIDENTIAL LOSS AND GRADIENTS")

    alpha = torch.tensor(
        [
            [3.0, 1.0],
            [1.0, 4.0],
            [2.0, 2.0],
            [5.0, 1.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    targets = torch.tensor(
        [0, 1, 0, 0],
        dtype=torch.long,
    )

    weights = [
        kl_annealing_weight(epoch)
        for epoch in [0, 1, 5, 10, 20]
    ]

    print("KL annealing weights:", weights)

    record(
        "kl_annealing_monotonic",
        all(
            weights[i] <= weights[i + 1]
            for i in range(len(weights) - 1)
        ),
        str(weights),
    )

    record(
        "kl_annealing_reaches_maximum",
        math.isclose(weights[-1], 0.1),
        f"final_weight={weights[-1]:.6f}",
    )

    optimizer = torch.optim.AdamW(
        [alpha],
        lr=1e-3,
        weight_decay=1e-4,
    )

    optimizer.zero_grad(set_to_none=True)

    loss_values = evidential_loss(
        alpha,
        targets,
        kl_weight=0.1,
    )

    total_loss = loss_values["total"]

    record(
        "evidential_loss_finite",
        finite_tensor(total_loss),
        f"loss={total_loss.item():.8f}",
    )

    record(
        "expected_ce_finite",
        finite_tensor(loss_values["expected_ce"]),
        f"value={loss_values['expected_ce'].item():.8f}",
    )

    record(
        "dirichlet_kl_finite",
        finite_tensor(loss_values["kl"]),
        f"value={loss_values['kl'].item():.8f}",
    )

    total_loss.backward()

    gradient_valid = (
        alpha.grad is not None
        and finite_tensor(alpha.grad)
        and alpha.grad.abs().sum().item() > 0
    )

    record(
        "evidential_loss_gradients",
        gradient_valid,
        (
            "gradient_norm="
            f"{alpha.grad.norm().item():.8f}"
            if alpha.grad is not None
            else "gradient_missing"
        ),
    )

    before = alpha.detach().clone()

    optimizer.step()

    parameter_changed = not torch.equal(
        before,
        alpha.detach(),
    )

    record(
        "optimizer_parameter_update",
        parameter_changed,
        f"changed={parameter_changed}",
    )

    record(
        "positive_dirichlet_after_update",
        bool(torch.all(alpha.detach() > 0).item()),
    )


# ============================================================
# 10. MODEL FORWARD AND AMP AUDIT
# ============================================================

def extract_tensor_outputs(output):

    if not isinstance(output, dict):
        return {}

    return {
        key: value
        for key, value in output.items()
        if isinstance(value, torch.Tensor)
    }


def audit_model_execution(model):

    section("TEST GROUP 7: REAL ARCHITECTURE EXECUTION")

    model.eval()

    ct_bag = torch.rand(
        2,
        1,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE,
    )

    try:

        clear_memory()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():

            output = model(ct_bag)

        outputs = extract_tensor_outputs(output)

        print("Architecture output keys:")
        print(list(output.keys()) if isinstance(output, dict) else type(output))

        for key, value in outputs.items():

            print(
                f"{key}: shape={tuple(value.shape)}, "
                f"dtype={value.dtype}"
            )

        record(
            "real_model_forward",
            bool(outputs),
            f"tensor_outputs={list(outputs.keys())}",
        )

        output_finite = all(
            finite_tensor(value)
            for value in outputs.values()
        )

        record(
            "real_model_outputs_finite",
            output_finite,
        )

        if isinstance(output, dict):

            required_keys = [
                "probability",
                "attention",
                "conflict",
                "insufficiency",
            ]

            missing = [
                key
                for key in required_keys
                if key not in output
            ]

            record(
                "required_prediction_outputs",
                len(missing) == 0,
                (
                    "missing="
                    + str(missing)
                ),
            )

            if "attention" in output:

                attention_sum = output["attention"].sum().item()

                record(
                    "attention_normalization",
                    abs(attention_sum - 1.0) < 1e-5,
                    f"sum={attention_sum:.8f}",
                )

            if "probability" in output:

                probability = output["probability"]

                record(
                    "probability_normalization",
                    (
                        probability.shape == (2,)
                        and abs(
                            probability.sum().item() - 1.0
                        ) < 1e-5
                    ),
                    f"shape={tuple(probability.shape)}",
                )

        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else None
        )

        print(
            "Peak forward GPU allocation:",
            (
                f"{peak_memory:.2f} MB"
                if peak_memory is not None
                else "CPU"
            ),
        )

    except Exception as error:

        record(
            "real_model_forward",
            False,
            f"{type(error).__name__}: {error}",
        )

        traceback.print_exc()

        return

    finally:

        if "output" in locals():
            del output

        del ct_bag
        clear_memory()

    # Mixed precision test.
    if DEVICE.type == "cuda":

        try:

            ct_amp = torch.rand(
                2,
                1,
                IMAGE_SIZE,
                IMAGE_SIZE,
                device=DEVICE,
            )

            with torch.inference_mode():

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):

                    amp_output = model(ct_amp)

            amp_tensors = extract_tensor_outputs(amp_output)

            amp_finite = (
                bool(amp_tensors)
                and all(
                    finite_tensor(value)
                    for value in amp_tensors.values()
                )
            )

            record(
                "cuda_amp_forward_finite",
                amp_finite,
                f"outputs={list(amp_tensors.keys())}",
            )

            del amp_output
            del amp_tensors
            del ct_amp

            clear_memory()

        except Exception as error:

            record(
                "cuda_amp_forward_finite",
                False,
                f"{type(error).__name__}: {error}",
            )

            clear_memory()

    else:

        record(
            "cuda_amp_forward_finite",
            False,
            "CUDA unavailable; AMP test not executed.",
        )


# ============================================================
# 11. GPU CAPACITY REPORT
# ============================================================

def audit_gpu():

    section("TEST GROUP 8: GPU CAPACITY")

    if not torch.cuda.is_available():

        record(
            "cuda_available",
            False,
            "CUDA is unavailable.",
        )

        return

    properties = torch.cuda.get_device_properties(0)

    total_gb = properties.total_memory / (1024 ** 3)

    print("GPU:", properties.name)
    print(f"Total memory: {total_gb:.2f} GB")
    print(
        f"Allocated memory: "
        f"{torch.cuda.memory_allocated() / (1024 ** 2):.2f} MB"
    )

    record(
        "cuda_available",
        True,
        properties.name,
    )

    record(
        "gpu_memory_detected",
        total_gb > 0,
        f"{total_gb:.2f} GB",
    )

    print(
        "\nTraining note: the GPU memory report is not "
        "a guarantee that a full patient bag fits in memory."
    )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("\nECD-MIL STEP 20C-A")
    print("TRAINING READINESS AUDIT")
    print("=" * 76)

    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    files_ready = audit_required_files()

    model = None
    checkpoint = None
    module = None
    parameter_count = None

    manifest_info = None
    fold_info = None
    bag_info = None

    if files_ready:

        try:

            model, checkpoint, module, incompatibility = (
                load_architecture()
            )

            parameter_count = audit_architecture(
                model,
                checkpoint,
                incompatibility,
            )

        except Exception as error:

            record(
                "architecture_loading",
                False,
                f"{type(error).__name__}: {error}",
            )

            traceback.print_exc()

    else:

        record(
            "architecture_loading",
            False,
            "Required files are missing; architecture loading skipped.",
        )

    if MANIFEST_PATH.exists():

        try:
            manifest_info = audit_manifest()

        except Exception as error:

            record(
                "manifest_audit",
                False,
                str(error),
            )

    if FOLD_PATH.exists():

        try:
            fold_info = audit_folds(manifest_info)

        except Exception as error:

            record(
                "fold_audit",
                False,
                str(error),
            )

    if CT_BAG_DIR.exists():

        try:
            bag_info = audit_ct_bags(manifest_info)

        except Exception as error:

            record(
                "ct_bag_audit",
                False,
                str(error),
            )

            traceback.print_exc()

    audit_evidential_loss()

    if model is not None:

        audit_model_execution(model)

    else:

        record(
            "real_model_execution",
            False,
            "Architecture unavailable.",
        )

    audit_gpu()

    clear_memory()

    passed = sum(
        item["status"] == "PASS"
        for item in RESULTS
    )

    failed = len(RESULTS) - passed

    summary = {
        "step": "20C-A",
        "name": "ECD-MIL Training Readiness Audit",
        "synthetic_loss_test": True,
        "real_model_forward_test": model is not None,
        "training_performed": False,
        "dataset_modified": False,
        "folds_regenerated": False,
        "checkpoint_modified": False,
        "device": str(DEVICE),
        "parameter_count": parameter_count,
        "manifest": (
            {
                "unique_patients": len(
                    manifest_info["patient_ids"]
                ),
                "labels": manifest_info["label_summary"],
                "cohorts": manifest_info["cohort_summary"],
            }
            if manifest_info is not None
            else None
        ),
        "folds": (
            {
                "fold_sizes": fold_info["fold_sizes"],
                "split_summary": fold_info["split_summary"],
            }
            if fold_info is not None
            else None
        ),
        "ct_bags": (
            {
                "discovered_files": len(bag_info["files"]),
                "matched_patients": len(bag_info["matches"]),
                "missing_patients": bag_info["missing"],
                "ambiguous_patients": bag_info["ambiguous"],
                "sample_inspection": bag_info["sample_inspection"],
            }
            if bag_info is not None
            else None
        ),
        "tests": RESULTS,
        "total_checks": len(RESULTS),
        "passed": passed,
        "failed": failed,
        "status": (
            "AUDIT_CHECKS_PASSED"
            if failed == 0
            else "AUDIT_REQUIRES_REVIEW"
        ),
    }

    summary_path = (
        OUTPUT_DIR
        / "step20c_a_training_readiness_summary.json"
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

    print("\n" + "=" * 76)
    print("STEP 20C-A FINAL SUMMARY")
    print("=" * 76)

    print("Total checks:", len(RESULTS))
    print("Passed:", passed)
    print("Failed:", failed)
    print("Status:", summary["status"])

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nSummary:")
    print(summary_path)

    print(
        "\nIMPORTANT: Passing this audit does not authorize "
        "full training automatically. Review the actual bag "
        "structure, fold assignments, and loss integration "
        "before implementing the training loop."
    )


if __name__ == "__main__":
    main()
