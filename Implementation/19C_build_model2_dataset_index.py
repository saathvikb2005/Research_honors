
from pathlib import Path
import json
from datetime import datetime

import numpy as np
import pandas as pd


# ============================================================
# STEP 19C — BUILD MODEL 2 DATASET INDEX
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MODEL1_INDEX_DIR = (
    ROOT / "results" / "model_development"
    / "step07_dataset_index"
)

ANATOMICAL_DIR = (
    ROOT / "results" / "model_development"
    / "step18a_anatomical_bags"
)

MODEL2_OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step19c_model2_dataset_index"
)

MODEL2_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

PATIENT_INDEX_PATH = (
    MODEL1_INDEX_DIR / "patient_dataset_index.csv"
)

FOLD_INDEX_PATH = (
    MODEL1_INDEX_DIR / "five_fold_dataset_index.csv"
)

OUTPUT_PATIENT_INDEX = (
    MODEL2_OUTPUT_DIR
    / "model2_patient_dataset_index.csv"
)

OUTPUT_FOLD_INDEX = (
    MODEL2_OUTPUT_DIR
    / "model2_five_fold_dataset_index.csv"
)

OUTPUT_AUDIT = (
    MODEL2_OUTPUT_DIR
    / "model2_dataset_index_audit.csv"
)

OUTPUT_SUMMARY = (
    MODEL2_OUTPUT_DIR
    / "step19c_summary.json"
)


# ============================================================
# EXPECTED CONFIGURATION
# ============================================================

EXPECTED_PATIENTS = 122
EXPECTED_FOLD_ROWS = 610

EXPECTED_FOLDS = [1, 2, 3, 4, 5]

EXPECTED_CHANNELS = 2
EXPECTED_HEIGHT = 224
EXPECTED_WIDTH = 224


# ============================================================
# LOAD SOURCE INDEXES
# ============================================================

print("=" * 75)
print("STEP 19C — BUILD MODEL 2 DATASET INDEX")
print("=" * 75)

if not PATIENT_INDEX_PATH.is_file():
    raise FileNotFoundError(PATIENT_INDEX_PATH)

if not FOLD_INDEX_PATH.is_file():
    raise FileNotFoundError(FOLD_INDEX_PATH)

if not ANATOMICAL_DIR.is_dir():
    raise FileNotFoundError(ANATOMICAL_DIR)

patient_index = pd.read_csv(
    PATIENT_INDEX_PATH
)

fold_index = pd.read_csv(
    FOLD_INDEX_PATH
)

print("\nSOURCE INDEXES")
print("Patient index rows:", len(patient_index))
print("Fold index rows:", len(fold_index))


# ============================================================
# VALIDATE SOURCE INDEXES
# ============================================================

if len(patient_index) != EXPECTED_PATIENTS:
    raise ValueError(
        f"Expected {EXPECTED_PATIENTS} patients, "
        f"found {len(patient_index)}"
    )

if len(fold_index) != EXPECTED_FOLD_ROWS:
    raise ValueError(
        f"Expected {EXPECTED_FOLD_ROWS} fold rows, "
        f"found {len(fold_index)}"
    )

required_patient_columns = {
    "patient_id",
    "cohort",
    "label",
    "bag_key",
    "slice_count",
}

required_fold_columns = {
    "patient_id",
    "cohort_fold",
    "label_fold",
    "fold",
    "role",
}

missing_patient_columns = (
    required_patient_columns
    - set(patient_index.columns)
)

missing_fold_columns = (
    required_fold_columns
    - set(fold_index.columns)
)

if missing_patient_columns:
    raise ValueError(
        f"Missing patient columns: {missing_patient_columns}"
    )

if missing_fold_columns:
    raise ValueError(
        f"Missing fold columns: {missing_fold_columns}"
    )

if patient_index["patient_id"].duplicated().any():
    raise ValueError(
        "Duplicate patient IDs in source patient index."
    )

if set(fold_index["fold"].unique()) != set(EXPECTED_FOLDS):
    raise ValueError(
        "Unexpected fold numbers."
    )

if not set(fold_index["role"].unique()).issubset(
    {"train", "test"}
):
    raise ValueError(
        "Unexpected fold roles."
    )


# ============================================================
# BUILD MODEL 2 PATIENT INDEX
# ============================================================

print("\nBUILDING MODEL 2 PATIENT INDEX")

model2_patient_records = []
patient_audit_records = []

for _, row in patient_index.iterrows():

    patient_id = str(row["patient_id"])

    cohort = str(row["cohort"])

    label = int(row["label"])

    bag_path = (
        ANATOMICAL_DIR
        / f"{patient_id}_anatomical_bag.npz"
    )

    status = "PASS"
    error_message = ""

    slice_count = None
    bag_shape = None
    minimum_ct = None
    maximum_ct = None
    mask_foreground_pixels = None

    try:

        if not bag_path.is_file():
            raise FileNotFoundError(
                f"Missing anatomical bag: {bag_path}"
            )

        with np.load(
            bag_path,
            allow_pickle=False,
        ) as data:

            required_keys = {
                "images",
                "slice_indices",
                "patient_id",
                "cohort",
                "label",
            }

            missing_keys = (
                required_keys - set(data.files)
            )

            if missing_keys:
                raise ValueError(
                    f"Missing NPZ keys: {missing_keys}"
                )

            images = data["images"]

            stored_patient_id = str(
                data["patient_id"].item()
            )

            stored_cohort = str(
                data["cohort"].item()
            )

            stored_label = int(
                data["label"].item()
            )

            slice_indices = data["slice_indices"]

        if stored_patient_id != patient_id:
            raise ValueError(
                "Patient ID mismatch."
            )

        if stored_cohort != cohort:
            raise ValueError(
                "Cohort mismatch."
            )

        if stored_label != label:
            raise ValueError(
                "Label mismatch."
            )

        if images.ndim != 4:
            raise ValueError(
                f"Invalid dimensions: {images.shape}"
            )

        if images.shape[1:] != (
            EXPECTED_CHANNELS,
            EXPECTED_HEIGHT,
            EXPECTED_WIDTH,
        ):
            raise ValueError(
                f"Invalid bag shape: {images.shape}"
            )

        if images.shape[0] < 1:
            raise ValueError(
                "Empty patient bag."
            )

        if not np.isfinite(images).all():
            raise ValueError(
                "Non-finite image values."
            )

        ct_channel = images[:, 0]
        mask_channel = images[:, 1]

        if ct_channel.min() < 0 or ct_channel.max() > 1:
            raise ValueError(
                "CT values outside [0,1]."
            )

        if not np.isin(
            np.unique(mask_channel),
            [0.0, 1.0],
        ).all():
            raise ValueError(
                "Pancreas mask is not binary."
            )

        if mask_channel.sum() <= 0:
            raise ValueError(
                "Empty pancreas mask channel."
            )

        if len(slice_indices) != images.shape[0]:
            raise ValueError(
                "Slice index count mismatch."
            )

        # Confirm original Model 1 bag still exists.
        original_bag_path = Path(
            str(row["bag_path"])
        )

        if not original_bag_path.is_file():
            raise FileNotFoundError(
                f"Original Model 1 bag missing: "
                f"{original_bag_path}"
            )

        # Verify Model 1 and Model 2 CT channels are identical.
        with np.load(
            original_bag_path,
            allow_pickle=False,
        ) as original_data:

            original_images = original_data[
                str(row["bag_key"])
            ]

            original_slice_indices = (
                original_data["slice_indices"]
            )

        if original_images.ndim != 4:
            raise ValueError(
                "Unexpected Model 1 bag dimensions."
            )

        if original_images.shape[1] != 1:
            raise ValueError(
                "Model 1 bag must have one CT channel."
            )

        if original_images.shape[0] != images.shape[0]:
            raise ValueError(
                "Model 1 and Model 2 slice counts differ."
            )

        if not np.array_equal(
            original_slice_indices,
            slice_indices,
        ):
            raise ValueError(
                "Model 1 and Model 2 slice indices differ."
            )

        max_ct_difference = float(
            np.max(
                np.abs(
                    original_images[:, 0] - ct_channel
                )
            )
        )

        if max_ct_difference != 0.0:
            raise ValueError(
                f"CT channel mismatch: {max_ct_difference}"
            )

        slice_count = int(images.shape[0])

        bag_shape = str(tuple(images.shape))

        minimum_ct = float(ct_channel.min())

        maximum_ct = float(ct_channel.max())

        mask_foreground_pixels = int(
            mask_channel.sum()
        )

        model2_patient_records.append({

            "patient_id": patient_id,

            "cohort": cohort,

            "label": label,

            "bag_path": str(
                bag_path.resolve()
            ),

            "bag_filename": bag_path.name,

            "bag_key": "images",

            "bag_shape": bag_shape,

            "slice_count": slice_count,

            "minimum_value": minimum_ct,

            "maximum_value": maximum_ct,

            "mask_foreground_pixels": (
                mask_foreground_pixels
            ),

            "input_channels": EXPECTED_CHANNELS,

            "status": "PASS",

        })

    except Exception as exc:

        status = "FAIL"

        error_message = str(exc)

    patient_audit_records.append({

        "patient_id": patient_id,

        "cohort": cohort,

        "label": label,

        "status": status,

        "slice_count": slice_count,

        "bag_shape": bag_shape,

        "minimum_ct": minimum_ct,

        "maximum_ct": maximum_ct,

        "mask_foreground_pixels": (
            mask_foreground_pixels
        ),

        "error": error_message,

    })

    print(
        f"{patient_id:20s} | "
        f"Label={label} | "
        f"{status}"
    )


# ============================================================
# STOP IF ANY PATIENT FAILED
# ============================================================

audit_df = pd.DataFrame(
    patient_audit_records
)

audit_df.to_csv(
    OUTPUT_AUDIT,
    index=False,
)

failed_patients = audit_df[
    audit_df["status"] != "PASS"
]

if len(failed_patients) > 0:

    raise RuntimeError(
        f"{len(failed_patients)} patient bags failed. "
        f"Inspect {OUTPUT_AUDIT}"
    )

model2_patient_index = pd.DataFrame(
    model2_patient_records
)

if len(model2_patient_index) != EXPECTED_PATIENTS:
    raise RuntimeError(
        "Model 2 patient index count mismatch."
    )


# ============================================================
# CREATE PATIENT LOOKUP
# ============================================================

patient_lookup = model2_patient_index.set_index(
    "patient_id"
)


# ============================================================
# BUILD MODEL 2 FIVE-FOLD INDEX
# ============================================================

print("\nBUILDING MODEL 2 FIVE-FOLD INDEX")

model2_fold_records = []

for _, row in fold_index.iterrows():

    patient_id = str(row["patient_id"])

    if patient_id not in patient_lookup.index:
        raise ValueError(
            f"Patient missing from Model 2 index: {patient_id}"
        )

    patient_record = patient_lookup.loc[
        patient_id
    ]

    if int(row["label_fold"]) != int(
        patient_record["label"]
    ):
        raise ValueError(
            f"Label mismatch for {patient_id}"
        )

    if str(row["cohort_fold"]) != str(
        patient_record["cohort"]
    ):
        raise ValueError(
            f"Cohort mismatch for {patient_id}"
        )

    model2_fold_records.append({

        "case_uid": row["case_uid"],

        "patient_id": patient_id,

        "cohort": patient_record["cohort"],

        "label": int(patient_record["label"]),

        "fold": int(row["fold"]),

        "role": str(row["role"]),

        "bag_path": patient_record["bag_path"],

        "bag_filename": patient_record["bag_filename"],

        "bag_key": "images",

        "bag_shape": patient_record["bag_shape"],

        "slice_count": int(
            patient_record["slice_count"]
        ),

    })


model2_fold_index = pd.DataFrame(
    model2_fold_records
)


# ============================================================
# VERIFY FOLD PRESERVATION
# ============================================================

if len(model2_fold_index) != EXPECTED_FOLD_ROWS:
    raise ValueError(
        "Model 2 fold index row count mismatch."
    )

if not model2_fold_index["patient_id"].equals(
    fold_index["patient_id"].astype(str)
):
    raise ValueError(
        "Patient ordering changed during fold mapping."
    )

if not model2_fold_index["fold"].equals(
    fold_index["fold"].astype(int)
):
    raise ValueError(
        "Fold assignments changed."
    )

if not model2_fold_index["role"].equals(
    fold_index["role"].astype(str)
):
    raise ValueError(
        "Fold roles changed."
    )

if not model2_fold_index["label"].equals(
    fold_index["label_fold"].astype(int)
):
    raise ValueError(
        "Fold labels changed."
    )

if not model2_fold_index["cohort"].equals(
    fold_index["cohort_fold"].astype(str)
):
    raise ValueError(
        "Fold cohort identities changed."
    )


# ============================================================
# FOLD DISTRIBUTION CHECK
# ============================================================

fold_distribution = (
    model2_fold_index
    .groupby(["fold", "role"])
    .size()
    .reset_index(name="patient_count")
)

print("\nFOLD DISTRIBUTION")
print(
    fold_distribution.to_string(index=False)
)


# ============================================================
# SAVE INDEXES
# ============================================================

model2_patient_index.to_csv(
    OUTPUT_PATIENT_INDEX,
    index=False,
)

model2_fold_index.to_csv(
    OUTPUT_FOLD_INDEX,
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

cohort_counts = (
    model2_patient_index["cohort"]
    .value_counts()
    .to_dict()
)

label_counts = (
    model2_patient_index["label"]
    .value_counts()
    .to_dict()
)

summary = {

    "step": "19C",

    "status": "PASS",

    "created_at": datetime.now().isoformat(),

    "purpose": (
        "Create an independent Model 2 dataset index "
        "using anatomical CT-plus-pancreas-mask bags."
    ),

    "patients": int(
        len(model2_patient_index)
    ),

    "fold_rows": int(
        len(model2_fold_index)
    ),

    "patient_audit_passed": int(
        (audit_df["status"] == "PASS").sum()
    ),

    "patient_audit_failed": int(
        (audit_df["status"] != "PASS").sum()
    ),

    "cohort_counts": {
        str(k): int(v)
        for k, v in cohort_counts.items()
    },

    "label_counts": {
        str(k): int(v)
        for k, v in label_counts.items()
    },

    "fold_distribution": (
        fold_distribution.to_dict(
            orient="records"
        )
    ),

    "input_shape": [
        "N",
        EXPECTED_CHANNELS,
        EXPECTED_HEIGHT,
        EXPECTED_WIDTH,
    ],

    "channel_0": "CT",

    "channel_1": "Pancreas mask",

    "ct_equivalence_verified": True,

    "slice_indices_preserved": True,

    "patient_labels_preserved": True,

    "cohort_labels_preserved": True,

    "fold_assignments_preserved": True,

    "model1_files_modified": False,

    "original_fold_assignments_modified": False,

    "tumor_masks_used_as_input": False,

    "outputs": {

        "patient_index": str(
            OUTPUT_PATIENT_INDEX.resolve()
        ),

        "fold_index": str(
            OUTPUT_FOLD_INDEX.resolve()
        ),

        "patient_audit": str(
            OUTPUT_AUDIT.resolve()
        ),

    },

}

with open(
    OUTPUT_SUMMARY,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=4,
    )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("STEP 19C FINAL SUMMARY")
print("=" * 75)

print(
    "Patient index:",
    len(model2_patient_index),
)

print(
    "Fold index:",
    len(model2_fold_index),
)

print(
    "Patient audits passed:",
    len(audit_df),
)

print(
    "Patient audits failed:",
    len(failed_patients),
)

print("\nCOHORT COUNTS")

for cohort, count in cohort_counts.items():
    print(f"{cohort}: {count}")

print("\nLABEL COUNTS")

for label, count in label_counts.items():
    print(f"Label {label}: {count}")

print("\nCT equivalence: PASS")
print("Slice index preservation: PASS")
print("Patient label preservation: PASS")
print("Cohort preservation: PASS")
print("Fold preservation: PASS")

print("\nOUTPUTS")
print(OUTPUT_PATIENT_INDEX)
print(OUTPUT_FOLD_INDEX)
print(OUTPUT_AUDIT)
print(OUTPUT_SUMMARY)

print("\nModel 1 files modified: NO")
print("Original folds modified: NO")
print("Tumour masks used as input: NO")

print("\nSTEP 19C: PASS")
