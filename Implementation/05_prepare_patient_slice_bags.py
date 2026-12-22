
# ============================================================
# 05_prepare_patient_slice_bags.py
# ============================================================
# Converts loaded 3D CT volumes into standardized 2D
# patient-level axial slice bags.
#
# Input:
#   Step 04 smoke-test NPZ files
#
# Output:
#   One NPZ slice bag per patient
#
# Standard format:
#   (N_slices, 1, 224, 224)
#
# NIfTI axis order: X,Y,Z -> Z,Y,X
# TCIA axis order: already Z,Y,X
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd

from scipy.ndimage import zoom


# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

INPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step04_volume_loader"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step05_slice_bags"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = (224, 224)

PATIENT_FILES = [
    "C3L_00395_smoke_test.npz",
    "pancreas_009_smoke_test.npz",
    "PANCREAS_0001_smoke_test.npz"
]


# ------------------------------------------------------------
# 2. AXIS STANDARDIZATION
# ------------------------------------------------------------

def standardize_axes(ct, mask, cohort):

    if cohort in ["CPTAC-PDA", "MSD"]:

        # NIfTI canonical RAS:
        # X,Y,Z -> Z,Y,X
        ct = np.transpose(ct, (2, 1, 0))
        mask = np.transpose(mask, (2, 1, 0))

    elif cohort == "TCIA-Pancreas-CT":

        # DICOM loader already produces Z,Y,X.
        pass

    else:
        raise ValueError(
            f"Unsupported cohort: {cohort}"
        )

    return ct, mask


# ------------------------------------------------------------
# 3. RESIZE ONE AXIAL SLICE
# ------------------------------------------------------------

def resize_slice(image, target_size):

    h, w = image.shape

    target_h, target_w = target_size

    factors = (
        target_h / h,
        target_w / w
    )

    resized = zoom(
        image,
        factors,
        order=1,
        mode="nearest",
        prefilter=False
    )

    return resized.astype(np.float32)


# ------------------------------------------------------------
# 4. PREPARE PATIENT SLICE BAG
# ------------------------------------------------------------

def prepare_patient(npz_path):

    data = np.load(
        npz_path,
        allow_pickle=False
    )

    ct = data["ct"].astype(np.float32)
    mask = data["pancreas_mask"].astype(np.uint8)

    patient_id = str(data["patient_id"].item())
    cohort = str(data["cohort"].item())
    label = int(data["label"].item())

    print("\nPatient:", patient_id)
    print("Cohort:", cohort)
    print("Original shape:", ct.shape)

    # Standardize axis order.
    ct, mask = standardize_axes(
        ct,
        mask,
        cohort
    )

    print("Standardized shape:", ct.shape)

    if ct.shape != mask.shape:
        raise RuntimeError(
            f"{patient_id}: CT/mask shape mismatch"
        )

    # Select only slices intersecting pancreas mask.
    pancreas_slice_indices = np.where(
        mask.reshape(mask.shape[0], -1).sum(axis=1) > 0
    )[0]

    if len(pancreas_slice_indices) == 0:
        raise RuntimeError(
            f"{patient_id}: No pancreas-positive slices"
        )

    print(
        "Pancreas-positive slices:",
        len(pancreas_slice_indices)
    )

    images = []
    slice_indices = []

    for index in pancreas_slice_indices:

        ct_slice = ct[index]

        resized = resize_slice(
            ct_slice,
            TARGET_SIZE
        )

        images.append(resized)
        slice_indices.append(int(index))

    images = np.stack(
        images,
        axis=0
    )

    # Add channel dimension.
    images = images[:, np.newaxis, :, :]

    images = images.astype(np.float32)

    if images.ndim != 4:
        raise RuntimeError(
            f"Unexpected bag dimensions: {images.shape}"
        )

    if images.shape[1:] != (1, 224, 224):
        raise RuntimeError(
            f"Incorrect slice dimensions: {images.shape}"
        )

    if not np.isfinite(images).all():
        raise RuntimeError(
            f"{patient_id}: Non-finite image values"
        )

    if images.min() < 0 or images.max() > 1:
        raise RuntimeError(
            f"{patient_id}: Intensity outside [0,1]"
        )

    output_path = (
        OUTPUT_DIR
        / f"{patient_id}_slice_bag.npz"
    )

    np.savez_compressed(
        output_path,
        images=images,
        slice_indices=np.asarray(
            slice_indices,
            dtype=np.int32
        ),
        patient_id=np.asarray(patient_id),
        cohort=np.asarray(cohort),
        label=np.int64(label)
    )

    return {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": label,
        "original_shape": str(ct.shape),
        "slice_count": len(images),
        "bag_shape": str(images.shape),
        "minimum": float(images.min()),
        "maximum": float(images.max()),
        "status": "PASS",
        "output": str(output_path)
    }


# ------------------------------------------------------------
# 5. PROCESS SMOKE-TEST PATIENTS
# ------------------------------------------------------------

results = []

print("=" * 70)
print("STEP 05: PATIENT SLICE BAG PREPARATION")
print("=" * 70)

for filename in PATIENT_FILES:

    input_path = INPUT_DIR / filename

    print("\n" + "-" * 60)

    if not input_path.exists():

        print("Missing input:", input_path)

        results.append({
            "patient_id": filename,
            "status": "FAIL",
            "error": "Input file missing"
        })

        continue

    try:

        result = prepare_patient(input_path)
        results.append(result)

        print("Slice bag shape:", result["bag_shape"])
        print("Saved:", result["output"])
        print("Status: PASS")

    except Exception as error:

        print("FAILED:", str(error))

        results.append({
            "patient_id": filename,
            "status": "FAIL",
            "error": str(error)
        })


# ------------------------------------------------------------
# 6. SAVE SUMMARY
# ------------------------------------------------------------

report = pd.DataFrame(results)

report_path = (
    OUTPUT_DIR / "step05_slice_bag_report.csv"
)

report.to_csv(
    report_path,
    index=False
)

print("\n" + "=" * 70)
print("STEP 05 SUMMARY")
print("=" * 70)

print(report.to_string(index=False))

passed = sum(
    item["status"] == "PASS"
    for item in results
)

failed = len(results) - passed

print("\nPassed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nSLICE BAG PREPARATION: PASS")
else:
    print("\nSLICE BAG PREPARATION: NEEDS FIXING")

print("\nOutput directory:", OUTPUT_DIR)
