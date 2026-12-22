
# ============================================================
# 06_prepare_primary_cohort.py
# ============================================================
# Prepare the complete 122-patient primary cohort.
#
# CPTAC-PDA: 42 positive patients
# TCIA:      80 control patients
# MSD:       excluded from primary preparation (external only)
#
# Output:
#   One axial slice bag per primary patient
#   Patient-level metadata
#   Preserved five-fold assignment table
#
# No tumour masks are loaded.
# ============================================================

from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom

from nibabel.processing import resample_from_to
from scipy.ndimage import zoom


# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

FOLDS_PATH = (
    ROOT / "results" / "cohort_phase" / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

MAPPING_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

CONFIG_PATH = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort"
)

BAG_DIR = OUTPUT_DIR / "patient_bags"

BAG_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. CONFIGURATION
# ------------------------------------------------------------

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

LOWER = float(CONFIG["intensity"]["lower_bound"])
UPPER = float(CONFIG["intensity"]["upper_bound"])

TARGET_SIZE = tuple(
    CONFIG["geometry"]["target_in_plane_size"]
)

SEED = int(CONFIG["reproducibility"]["random_seed"])

np.random.seed(SEED)


# ------------------------------------------------------------
# 3. LOAD METADATA
# ------------------------------------------------------------

manifest = pd.read_csv(MANIFEST_PATH)
folds = pd.read_csv(FOLDS_PATH)
mapping = pd.read_csv(MAPPING_PATH)

PRIMARY_COHORTS = [
    "CPTAC-PDA",
    "TCIA-Pancreas-CT"
]

primary = manifest[
    manifest["cohort"].isin(PRIMARY_COHORTS)
].copy()

primary = primary.sort_values(
    ["cohort", "patient_id"]
).reset_index(drop=True)

if primary["patient_id"].duplicated().any():
    raise RuntimeError(
        "Duplicate patient IDs in primary manifest"
    )

if len(primary) != 122:
    raise RuntimeError(
        f"Expected 122 primary patients, found {len(primary)}"
    )

if len(folds["patient_id"].unique()) != 122:
    raise RuntimeError(
        "Preserved folds do not contain 122 unique patients"
    )

# Verify all primary patients exist in fold assignments.
missing_fold_patients = set(
    primary["patient_id"]
) - set(
    folds["patient_id"]
)

if missing_fold_patients:
    raise RuntimeError(
        f"Patients missing from fold file: {missing_fold_patients}"
    )

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}


# ------------------------------------------------------------
# 4. INTENSITY NORMALIZATION
# ------------------------------------------------------------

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

    return volume.astype(np.float32)


# ------------------------------------------------------------
# 5. NIFTI LOADING
# ------------------------------------------------------------

def load_nifti(row):

    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    if not ct_path.is_file():
        raise FileNotFoundError(ct_path)

    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    ct_ras = nib.as_closest_canonical(ct_img)

    mask_aligned = resample_from_to(
        mask_img,
        (ct_ras.shape, ct_ras.affine),
        order=0
    )

    ct = ct_ras.get_fdata(
        dtype=np.float32
    )

    mask = mask_aligned.get_fdata(
        dtype=np.float32
    )

    # NIfTI canonical RAS array: X,Y,Z
    # Convert to axial bag order: Z,Y,X
    ct = np.transpose(ct, (2, 1, 0))
    mask = np.transpose(mask, (2, 1, 0))

    mask = (mask > 0).astype(np.uint8)

    return normalize_ct(ct), mask


# ------------------------------------------------------------
# 6. DICOM CT RECONSTRUCTION
# ------------------------------------------------------------

def load_dicom_ct(directory):

    directory = Path(str(directory))

    datasets = []

    for path in directory.iterdir():

        if not path.is_file():
            continue

        try:
            ds = pydicom.dcmread(str(path))

            if (
                getattr(ds, "Modality", "") == "CT"
                and hasattr(ds, "PixelData")
            ):
                datasets.append(ds)

        except Exception:
            continue

    if not datasets:
        raise RuntimeError(
            f"No CT DICOM files found in {directory}"
        )

    series_uids = {
        str(ds.SeriesInstanceUID)
        for ds in datasets
    }

    if len(series_uids) != 1:
        raise RuntimeError(
            "Expected exactly one CT series"
        )

    reference = datasets[0]

    orientation = np.asarray(
        reference.ImageOrientationPatient,
        dtype=np.float64
    )

    row_direction = orientation[:3]
    column_direction = orientation[3:]

    normal = np.cross(
        row_direction,
        column_direction
    )

    normal /= np.linalg.norm(normal)

    positioned = []

    for ds in datasets:

        position = np.asarray(
            ds.ImagePositionPatient,
            dtype=np.float64
        )

        location = float(
            np.dot(position, normal)
        )

        positioned.append((location, ds))

    positioned.sort(key=lambda item: item[0])

    locations = np.asarray(
        [item[0] for item in positioned],
        dtype=np.float64
    )

    if len(locations) > 1:

        differences = np.diff(locations)

        if np.any(differences <= 0):
            raise RuntimeError(
                "Duplicate or invalid CT slice positions"
            )

        if not np.allclose(
            differences,
            np.median(differences),
            rtol=0.05,
            atol=0.05
        ):
            raise RuntimeError(
                "Irregular CT slice spacing detected"
            )

    rows = int(reference.Rows)
    cols = int(reference.Columns)

    pixel_spacing = np.asarray(
        reference.PixelSpacing,
        dtype=np.float64
    )

    sop_lookup = {}
    slices = []

    for index, (_, ds) in enumerate(positioned):

        if (
            int(ds.Rows) != rows
            or int(ds.Columns) != cols
        ):
            raise RuntimeError(
                "Inconsistent CT dimensions"
            )

        if not np.allclose(
            np.asarray(ds.ImageOrientationPatient, dtype=float),
            orientation,
            atol=1e-4
        ):
            raise RuntimeError(
                "Inconsistent CT orientation"
            )

        if not np.allclose(
            np.asarray(ds.PixelSpacing, dtype=float),
            pixel_spacing,
            atol=1e-4
        ):
            raise RuntimeError(
                "Inconsistent CT pixel spacing"
            )

        pixels = ds.pixel_array.astype(np.float32)

        slope = float(
            getattr(ds, "RescaleSlope", 1.0)
        )

        intercept = float(
            getattr(ds, "RescaleIntercept", 0.0)
        )

        pixels = pixels * slope + intercept

        slices.append(pixels)

        sop_uid = str(ds.SOPInstanceUID)

        if sop_uid in sop_lookup:
            raise RuntimeError(
                "Duplicate CT SOP Instance UID"
            )

        sop_lookup[sop_uid] = index

    volume = np.stack(slices, axis=0)

    return {
        "volume": volume,
        "sop_lookup": sop_lookup
    }


# ------------------------------------------------------------
# 7. SEG FRAME REFERENCES
# ------------------------------------------------------------

def frame_references(frame_group):

    result = []

    derivations = getattr(
        frame_group,
        "DerivationImageSequence",
        []
    )

    for derivation in derivations:

        sources = getattr(
            derivation,
            "SourceImageSequence",
            []
        )

        for source in sources:

            if hasattr(source, "ReferencedSOPInstanceUID"):
                result.append(
                    str(source.ReferencedSOPInstanceUID)
                )

    if not result:

        sources = getattr(
            frame_group,
            "SourceImageSequence",
            []
        )

        for source in sources:

            if hasattr(source, "ReferencedSOPInstanceUID"):
                result.append(
                    str(source.ReferencedSOPInstanceUID)
                )

    return list(dict.fromkeys(result))


# ------------------------------------------------------------
# 8. TCIA SEG DECODING
# ------------------------------------------------------------

def load_tcia(row):

    patient_id = str(row["patient_id"])

    mapping_row = mapping_lookup.get(patient_id)

    if mapping_row is None:
        raise RuntimeError(
            f"Missing mapping for {patient_id}"
        )

    if str(mapping_row["status"]) != "PASS":
        raise RuntimeError(
            f"Mapping not PASS for {patient_id}"
        )

    ct_info = load_dicom_ct(
        row["dicom_directory"]
    )

    ct = ct_info["volume"]

    seg_path = Path(
        str(row["pancreas_mask_path"])
    )

    seg = pydicom.dcmread(str(seg_path))

    if str(getattr(seg, "Modality", "")) != "SEG":
        raise RuntimeError(
            "Annotation file is not DICOM SEG"
        )

    segment_items = getattr(
        seg,
        "SegmentSequence",
        []
    )

    pancreas_numbers = [
        int(item.SegmentNumber)
        for item in segment_items
        if "pancreas" in str(
            getattr(item, "SegmentLabel", "")
        ).lower()
    ]

    if len(pancreas_numbers) != 1:
        raise RuntimeError(
            f"Could not uniquely identify pancreas segment: "
            f"{pancreas_numbers}"
        )

    pancreas_number = pancreas_numbers[0]

    pixels = seg.pixel_array

    if pixels.ndim == 2:
        pixels = pixels[np.newaxis, :, :]

    frame_groups = getattr(
        seg,
        "PerFrameFunctionalGroupsSequence",
        []
    )

    if len(frame_groups) != pixels.shape[0]:
        raise RuntimeError(
            "SEG frame metadata mismatch"
        )

    depth, rows, cols = ct.shape

    mask = np.zeros(
        (depth, rows, cols),
        dtype=np.uint8
    )

    matched = 0

    for frame_index, frame_group in enumerate(frame_groups):

        segment_identification = getattr(
            frame_group,
            "SegmentIdentificationSequence",
            []
        )

        if not segment_identification:
            raise RuntimeError(
                "Missing segment identification"
            )

        segment_number = int(
            segment_identification[0].ReferencedSegmentNumber
        )

        if segment_number != pancreas_number:
            continue

        references = frame_references(frame_group)

        if len(references) != 1:
            raise RuntimeError(
                f"Expected one CT reference for frame "
                f"{frame_index}, got {len(references)}"
            )

        sop_uid = references[0]

        if sop_uid not in ct_info["sop_lookup"]:
            raise RuntimeError(
                f"Unknown referenced CT SOP UID: {sop_uid}"
            )

        ct_index = ct_info["sop_lookup"][sop_uid]

        frame = pixels[frame_index]

        if frame.shape != (rows, cols):
            raise RuntimeError(
                "SEG frame dimensions differ from CT"
            )

        mask[ct_index] = np.maximum(
            mask[ct_index],
            (frame > 0).astype(np.uint8)
        )

        matched += 1

    if mask.sum() == 0:
        raise RuntimeError(
            "Decoded TCIA pancreas mask is empty"
        )

    return normalize_ct(ct), mask, matched


# ------------------------------------------------------------
# 9. RESIZE AXIAL SLICES
# ------------------------------------------------------------

def resize_slice(image):

    h, w = image.shape

    target_h, target_w = TARGET_SIZE

    resized = zoom(
        image,
        (
            target_h / h,
            target_w / w
        ),
        order=1,
        mode="nearest",
        prefilter=False
    )

    if resized.shape != TARGET_SIZE:
        raise RuntimeError(
            f"Unexpected resized dimensions: {resized.shape}"
        )

    return resized.astype(np.float32)


# ------------------------------------------------------------
# 10. BUILD ONE PATIENT BAG
# ------------------------------------------------------------

def build_patient_bag(row):

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])
    label = int(row["label"])

    if cohort == "CPTAC-PDA":

        ct, mask = load_nifti(row)
        matched_frames = None

    elif cohort == "TCIA-Pancreas-CT":

        ct, mask, matched_frames = load_tcia(row)

    else:

        raise ValueError(
            f"Unexpected primary cohort: {cohort}"
        )

    if ct.shape != mask.shape:
        raise RuntimeError(
            f"{patient_id}: CT/mask mismatch"
        )

    # Select slices using pancreas masks only.
    slice_indices = np.where(
        mask.reshape(mask.shape[0], -1).sum(axis=1) > 0
    )[0]

    if len(slice_indices) == 0:
        raise RuntimeError(
            f"{patient_id}: No pancreas-positive slices"
        )

    bag = np.stack(
        [
            resize_slice(ct[index])
            for index in slice_indices
        ],
        axis=0
    )

    # (N, 1, 224, 224)
    bag = bag[:, np.newaxis, :, :]

    if not np.isfinite(bag).all():
        raise RuntimeError(
            f"{patient_id}: Non-finite values"
        )

    if bag.min() < 0 or bag.max() > 1:
        raise RuntimeError(
            f"{patient_id}: Invalid intensity range"
        )

    output_path = (
        BAG_DIR / f"{patient_id}_bag.npz"
    )

    np.savez_compressed(
        output_path,
        images=bag.astype(np.float32),
        slice_indices=slice_indices.astype(np.int32),
        patient_id=np.asarray(patient_id),
        cohort=np.asarray(cohort),
        label=np.int64(label)
    )

    return {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": label,
        "slice_count": len(slice_indices),
        "bag_shape": str(bag.shape),
        "matched_seg_frames": matched_frames,
        "output_path": str(output_path),
        "status": "PASS",
        "error": ""
    }


# ------------------------------------------------------------
# 11. PROCESS PRIMARY COHORT
# ------------------------------------------------------------

print("=" * 75)
print("STEP 06: FULL PRIMARY COHORT PREPARATION")
print("=" * 75)

print("Primary patients:", len(primary))
print(
    primary["cohort"].value_counts().to_string()
)

results = []

for index, row in primary.iterrows():

    patient_id = str(row["patient_id"])

    print(
        f"\n[{index + 1}/{len(primary)}] "
        f"{patient_id} | {row['cohort']}"
    )

    try:

        result = build_patient_bag(row)
        results.append(result)

        print(
            "PASS | slices:",
            result["slice_count"],
            "| bag:",
            result["bag_shape"]
        )

    except Exception as error:

        print("FAIL:", str(error))
        traceback.print_exc()

        results.append({
            "patient_id": patient_id,
            "cohort": str(row["cohort"]),
            "label": int(row["label"]),
            "slice_count": 0,
            "bag_shape": "",
            "matched_seg_frames": None,
            "output_path": "",
            "status": "FAIL",
            "error": str(error)
        })


# ------------------------------------------------------------
# 12. SAVE PATIENT METADATA
# ------------------------------------------------------------

report = pd.DataFrame(results)

report_path = (
    OUTPUT_DIR / "step06_patient_bag_report.csv"
)

report.to_csv(
    report_path,
    index=False
)

# Preserve the complete five-fold assignment file unchanged
# as a separate output artifact.
fold_copy_path = (
    OUTPUT_DIR / "preserved_five_fold_assignments.csv"
)

folds.to_csv(
    fold_copy_path,
    index=False
)


# ------------------------------------------------------------
# 13. VERIFY OUTPUTS
# ------------------------------------------------------------

passed = int(
    (report["status"] == "PASS").sum()
)

failed = int(
    (report["status"] == "FAIL").sum()
)

cptac_pass = int(
    (
        (report["cohort"] == "CPTAC-PDA")
        & (report["status"] == "PASS")
    ).sum()
)

tcia_pass = int(
    (
        (report["cohort"] == "TCIA-Pancreas-CT")
        & (report["status"] == "PASS")
    ).sum()
)

print("\n" + "=" * 75)
print("STEP 06 FINAL SUMMARY")
print("=" * 75)

print("Total primary patients:", len(report))
print("Successfully prepared:", passed)
print("Failed:", failed)

print("CPTAC successful:", cptac_pass, "/ 42")
print("TCIA successful:", tcia_pass, "/ 80")

print("\nBag directory:", BAG_DIR)
print("Patient report:", report_path)
print("Preserved folds:", fold_copy_path)

if passed == 122 and failed == 0:

    print("\nPRIMARY COHORT PREPARATION: PASS")

else:

    print("\nPRIMARY COHORT PREPARATION: INCOMPLETE")
    print(
        "Do not start model training until failures "
        "have been investigated."
    )

print("\nOriginal CT and mask files were not modified.")
print("MSD external cohort was not processed.")
