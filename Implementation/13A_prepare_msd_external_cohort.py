
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib

from nibabel.processing import resample_from_to
from scipy.ndimage import zoom


# ============================================================
# STEP 13A: PREPARE EXTERNAL MSD COHORT
# ============================================================

ROOT = Path(
    r"D:\RESEARCH HONORS\Implementation"
)

MANIFEST_PATH = (
    ROOT / "results" / "cohort_phase"
    / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

CONFIG_PATH = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step13a_msd_external_preparation"
)

BAG_DIR = OUTPUT_DIR / "patient_bags"

BAG_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 1. LOAD FROZEN CONFIGURATION
# ============================================================

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(MANIFEST_PATH)

if not CONFIG_PATH.exists():
    raise FileNotFoundError(CONFIG_PATH)

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as f:

    CONFIG = json.load(f)


LOWER = float(
    CONFIG["intensity"]["lower_bound"]
)

UPPER = float(
    CONFIG["intensity"]["upper_bound"]
)

TARGET_SIZE = tuple(
    CONFIG["geometry"]["target_in_plane_size"]
)

SEED = int(
    CONFIG["reproducibility"]["random_seed"]
)

np.random.seed(SEED)


# ============================================================
# 2. LOAD EXTERNAL MSD RECORDS
# ============================================================

manifest = pd.read_csv(
    MANIFEST_PATH
)

required_columns = {
    "patient_id",
    "cohort",
    "label",
    "ct_path",
    "pancreas_mask_path"
}

missing = (
    required_columns - set(manifest.columns)
)

if missing:
    raise ValueError(
        f"Missing manifest columns: {missing}"
    )


msd = manifest[
    manifest["cohort"] == "MSD"
].copy()

msd = msd.sort_values(
    "patient_id"
).reset_index(drop=True)


if len(msd) != 49:
    raise RuntimeError(
        f"Expected 49 MSD cases, found {len(msd)}"
    )

if msd["patient_id"].nunique() != 49:
    raise RuntimeError(
        "Duplicate MSD patient IDs detected."
    )

if not (msd["label"].astype(int) == 1).all():
    raise RuntimeError(
        "Expected all MSD records to have label 1."
    )


# Confirm that MSD is not part of the primary cohort.
primary_ids = set(
    manifest.loc[
        manifest["cohort"].isin(
            ["CPTAC-PDA", "TCIA-Pancreas-CT"]
        ),
        "patient_id"
    ].astype(str)
)

msd_ids = set(
    msd["patient_id"].astype(str)
)

if primary_ids.intersection(msd_ids):
    raise RuntimeError(
        "MSD patients overlap with primary cohort."
    )

print("=" * 72)
print("STEP 13A: MSD EXTERNAL COHORT PREPARATION")
print("=" * 72)

print("MSD patients:", len(msd))
print("Primary cohort overlap:", 0)
print("Target image size:", TARGET_SIZE)
print("Intensity clipping:", LOWER, "to", UPPER)


# ============================================================
# 3. INTENSITY NORMALIZATION
# ============================================================

def normalize_ct(volume):

    volume = np.asarray(
        volume,
        dtype=np.float32
    )

    volume = np.nan_to_num(
        volume,
        nan=LOWER,
        posinf=UPPER,
        neginf=LOWER
    )

    volume = np.clip(
        volume,
        LOWER,
        UPPER
    )

    volume = (
        volume - LOWER
    ) / (
        UPPER - LOWER
    )

    return volume.astype(
        np.float32
    )


# ============================================================
# 4. LOAD NIFTI CT AND PANCREAS MASK
# ============================================================

def load_nifti(row):

    ct_path = Path(
        str(row["ct_path"])
    )

    mask_path = Path(
        str(row["pancreas_mask_path"])
    )

    if not ct_path.is_file():
        raise FileNotFoundError(ct_path)

    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    ct_img = nib.load(
        str(ct_path)
    )

    mask_img = nib.load(
        str(mask_path)
    )

    # Canonical RAS orientation.
    ct_ras = nib.as_closest_canonical(
        ct_img
    )

    # Align pancreas mask to canonical CT geometry.
    mask_aligned = resample_from_to(
        mask_img,
        (
            ct_ras.shape,
            ct_ras.affine
        ),
        order=0
    )

    ct = ct_ras.get_fdata(
        dtype=np.float32
    )

    mask = mask_aligned.get_fdata(
        dtype=np.float32
    )

    if ct.shape != mask.shape:
        raise RuntimeError(
            "CT and pancreas mask geometry mismatch."
        )

    # Convert X,Y,Z to axial Z,Y,X.
    ct = np.transpose(
        ct,
        (2, 1, 0)
    )

    mask = np.transpose(
        mask,
        (2, 1, 0)
    )

    mask = (
        mask > 0
    ).astype(np.uint8)

    ct = normalize_ct(ct)

    return ct, mask


# ============================================================
# 5. RESIZE AXIAL SLICE
# ============================================================

def resize_slice(image):

    height, width = image.shape

    target_height, target_width = TARGET_SIZE

    resized = zoom(
        image,
        (
            target_height / height,
            target_width / width
        ),
        order=1,
        mode="nearest",
        prefilter=False
    )

    if resized.shape != TARGET_SIZE:
        raise RuntimeError(
            f"Unexpected resized shape: {resized.shape}"
        )

    return resized.astype(
        np.float32
    )


# ============================================================
# 6. PREPARE ONE PATIENT BAG
# ============================================================

def prepare_patient(row):

    patient_id = str(
        row["patient_id"]
    )

    label = int(
        row["label"]
    )

    ct, pancreas_mask = load_nifti(
        row
    )

    if ct.shape != pancreas_mask.shape:
        raise RuntimeError(
            f"{patient_id}: CT/mask mismatch."
        )

    # Slice selection uses pancreas mask only.
    # Tumour masks are deliberately not loaded.
    slice_indices = np.where(
        pancreas_mask.reshape(
            pancreas_mask.shape[0],
            -1
        ).sum(axis=1) > 0
    )[0]

    if len(slice_indices) == 0:
        raise RuntimeError(
            f"{patient_id}: No pancreas-positive slices."
        )

    resized_slices = []

    for slice_index in slice_indices:

        image = ct[slice_index]

        resized = resize_slice(
            image
        )

        resized_slices.append(
            resized
        )

    bag = np.stack(
        resized_slices,
        axis=0
    )

    # Required model input:
    # N x 1 x 224 x 224
    bag = bag[:, np.newaxis, :, :]

    if bag.ndim != 4:
        raise RuntimeError(
            f"{patient_id}: Invalid bag dimensions."
        )

    if bag.shape[1:] != (
        1,
        224,
        224
    ):
        raise RuntimeError(
            f"{patient_id}: Invalid bag shape {bag.shape}"
        )

    if not np.isfinite(bag).all():
        raise RuntimeError(
            f"{patient_id}: Non-finite values."
        )

    if bag.min() < 0 or bag.max() > 1:
        raise RuntimeError(
            f"{patient_id}: Invalid normalized intensities."
        )

    output_path = (
        BAG_DIR / f"{patient_id}_bag.npz"
    )

    np.savez_compressed(
        output_path,
        images=bag.astype(np.float32),
        slice_indices=slice_indices.astype(np.int32),
        patient_id=np.asarray(patient_id),
        cohort=np.asarray("MSD"),
        label=np.int64(label)
    )

    # Reopen and verify saved bag.
    with np.load(
        output_path,
        allow_pickle=False
    ) as saved:

        saved_bag = saved["images"]

        if saved_bag.shape != bag.shape:
            raise RuntimeError(
                f"{patient_id}: Saved bag shape mismatch."
            )

        if not np.isfinite(saved_bag).all():
            raise RuntimeError(
                f"{patient_id}: Saved bag has invalid values."
            )

    return {
        "patient_id": patient_id,
        "cohort": "MSD",
        "label": label,
        "ct_path": str(row["ct_path"]),
        "pancreas_mask_path": str(
            row["pancreas_mask_path"]
        ),
        "bag_path": str(output_path),
        "bag_key": "images",
        "slice_count": int(len(slice_indices)),
        "bag_shape": str(tuple(bag.shape)),
        "minimum_intensity": float(bag.min()),
        "maximum_intensity": float(bag.max()),
        "status": "PASS",
        "error": ""
    }


# ============================================================
# 7. PROCESS ALL 49 PATIENTS
# ============================================================

records = []

failed = []

for index, row in msd.iterrows():

    patient_id = str(
        row["patient_id"]
    )

    print(
        f"\nProcessing {index + 1}/49: {patient_id}"
    )

    try:

        result = prepare_patient(row)

        records.append(result)

        print(
            "PASS | slices:",
            result["slice_count"],
            "| shape:",
            result["bag_shape"]
        )

    except Exception as error:

        failure = {
            "patient_id": patient_id,
            "error": str(error),
            "traceback": traceback.format_exc()
        }

        failed.append(failure)

        print(
            "FAILED:",
            patient_id,
            str(error)
        )


# ============================================================
# 8. SAVE REPORTS
# ============================================================

report = pd.DataFrame(
    records
)

report_path = (
    OUTPUT_DIR / "msd_external_bag_report.csv"
)

report.to_csv(
    report_path,
    index=False
)

failure_path = (
    OUTPUT_DIR / "msd_external_failures.json"
)

with open(
    failure_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        failed,
        f,
        indent=4
    )


summary = {
    "step": "13A",
    "status": (
        "PASS"
        if len(records) == 49 and len(failed) == 0
        else "INCOMPLETE"
    ),
    "expected_patients": 49,
    "processed_patients": len(records),
    "failed_patients": len(failed),
    "unique_patients": (
        int(report["patient_id"].nunique())
        if len(report)
        else 0
    ),
    "total_selected_slices": (
        int(report["slice_count"].sum())
        if len(report)
        else 0
    ),
    "image_shape": [1, 224, 224],
    "intensity_range": [LOWER, UPPER],
    "tumour_masks_loaded": False,
    "slice_selection": "Pancreas mask only",
    "primary_cohort_overlap": 0,
    "output_directory": str(OUTPUT_DIR)
}

with open(
    OUTPUT_DIR / "step13a_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("STEP 13A FINAL SUMMARY")
print("=" * 72)

print("Expected patients:", 49)
print("Processed patients:", len(records))
print("Failed patients:", len(failed))

if len(records) > 0:

    print(
        "Total selected slices:",
        int(report["slice_count"].sum())
    )

    print(
        "Unique patients:",
        report["patient_id"].nunique()
    )

print("\nOutput:", OUTPUT_DIR)

if len(records) == 49 and len(failed) == 0:

    print("\nSTEP 13A: PASS")

else:

    print("\nSTEP 13A: INCOMPLETE")
    print("Review the failure report before proceeding.")

