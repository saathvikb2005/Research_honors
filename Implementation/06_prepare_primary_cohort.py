
# ============================================================
# 06_prepare_primary_cohort.py
# ============================================================
# FULL PRIMARY COHORT PREPARATION - CORRECTED VERSION
#
# Primary cohort:
#   CPTAC-PDA:          42 positive patients
#   TCIA-Pancreas-CT:   80 control patients
#   Total:             122 patients
#
# External cohort:
#   MSD: 49 positive-only patients (not processed here)
#
# Features:
#   1. NIfTI loading with RAS reorientation
#   2. TCIA DICOM CT reconstruction
#   3. DICOM SEG mapping through referenced SOP UIDs
#   4. Frozen intensity preprocessing
#   5. Axial slice extraction using pancreas masks
#   6. 224 x 224 slice resizing
#   7. Patient-level bag generation
#   8. Resume support
#   9. Incremental progress reporting
#  10. Preserved five-fold assignment validation
#
# No tumour masks are loaded.
# Original source images and masks are never modified.
# ============================================================


# ------------------------------------------------------------
# 1. IMPORTS
# ------------------------------------------------------------

from pathlib import Path
import json
import traceback
import time

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom

from nibabel.processing import resample_from_to
from scipy.ndimage import zoom


# ------------------------------------------------------------
# 2. PATH CONFIGURATION
# ------------------------------------------------------------

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    ROOT
    / "results"
    / "cohort_phase"
    / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

FOLDS_PATH = (
    ROOT
    / "results"
    / "cohort_phase"
    / "script53_corrected"
    / "primary_5fold_assignments_preserved.csv"
)

MAPPING_PATH = (
    ROOT
    / "results"
    / "cohort_phase"
    / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

CONFIG_PATH = (
    ROOT
    / "results"
    / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

# Use a new output directory to preserve the original run.
OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step06_primary_cohort_v2"
)

BAG_DIR = OUTPUT_DIR / "patient_bags"

BAG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_PATH = (
    OUTPUT_DIR
    / "step06_patient_bag_report.csv"
)

FOLD_OUTPUT_PATH = (
    OUTPUT_DIR
    / "preserved_five_fold_assignments.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "step06_summary.json"
)


# ------------------------------------------------------------
# 3. CONFIGURATION
# ------------------------------------------------------------

print("=" * 75)
print("STEP 06 - CORRECTED PRIMARY COHORT PREPARATION")
print("=" * 75)

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as file:

    CONFIG = json.load(file)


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

if UPPER <= LOWER:
    raise ValueError("Invalid intensity clipping bounds.")

if len(TARGET_SIZE) != 2:
    raise ValueError("Target size must have two dimensions.")

print("Intensity range:", LOWER, "to", UPPER)
print("Target image size:", TARGET_SIZE)
print("Random seed:", SEED)
print("Output directory:", OUTPUT_DIR)


# ------------------------------------------------------------
# 4. LOAD DATASET METADATA
# ------------------------------------------------------------

print("\nLoading dataset metadata...")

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


# ------------------------------------------------------------
# 5. VALIDATE PRIMARY COHORT
# ------------------------------------------------------------

if len(primary) != 122:

    raise RuntimeError(
        f"Expected 122 primary patients, found {len(primary)}"
    )


if primary["patient_id"].duplicated().any():

    raise RuntimeError(
        "Duplicate patient IDs found in primary manifest."
    )


cohort_counts = primary["cohort"].value_counts().to_dict()

expected_counts = {
    "CPTAC-PDA": 42,
    "TCIA-Pancreas-CT": 80
}

for cohort, expected in expected_counts.items():

    actual = int(cohort_counts.get(cohort, 0))

    if actual != expected:

        raise RuntimeError(
            f"{cohort}: expected {expected}, found {actual}"
        )


print("\nPrimary cohort verified:")

for cohort, count in cohort_counts.items():

    print(f"{cohort}: {count}")


# ------------------------------------------------------------
# 6. VALIDATE PRESERVED FIVE-FOLD ASSIGNMENTS
# ------------------------------------------------------------

required_fold_columns = {
    "patient_id",
    "fold",
    "role"
}

if not required_fold_columns.issubset(folds.columns):

    raise RuntimeError(
        "Required fold columns are missing."
    )


if len(folds) != 610:

    raise RuntimeError(
        f"Expected 610 fold records, found {len(folds)}"
    )


if folds["patient_id"].nunique() != 122:

    raise RuntimeError(
        "Expected 122 unique patients in fold assignments."
    )


missing_fold_patients = (
    set(primary["patient_id"])
    - set(folds["patient_id"])
)

extra_fold_patients = (
    set(folds["patient_id"])
    - set(primary["patient_id"])
)

if missing_fold_patients:

    raise RuntimeError(
        f"Missing fold patients: {missing_fold_patients}"
    )

if extra_fold_patients:

    raise RuntimeError(
        f"Unexpected fold patients: {extra_fold_patients}"
    )


if set(folds["fold"].unique()) != {1, 2, 3, 4, 5}:

    raise RuntimeError(
        "Unexpected fold numbers."
    )


if not set(folds["role"].unique()).issubset(
    {"train", "test"}
):

    raise RuntimeError(
        "Unexpected fold role values."
    )


patient_fold_counts = folds.groupby(
    "patient_id"
)["fold"].nunique()

if not (patient_fold_counts == 5).all():

    raise RuntimeError(
        "Not every patient has five fold assignments."
    )


test_counts = (
    folds[folds["role"] == "test"]
    .groupby("patient_id")
    .size()
)

if not (test_counts == 1).all():

    raise RuntimeError(
        "Each patient must be test exactly once."
    )


# Save preserved assignments without regenerating them.
folds.to_csv(
    FOLD_OUTPUT_PATH,
    index=False
)

print("\nFive-fold assignments verified.")
print("Unique patients:", folds["patient_id"].nunique())


# ------------------------------------------------------------
# 7. TCIA MAPPING LOOKUP
# ------------------------------------------------------------

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}


if len(mapping_lookup) != 80:

    raise RuntimeError(
        "Expected 80 unique TCIA mapping records."
    )


# ------------------------------------------------------------
# 8. INTENSITY NORMALIZATION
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

    np.clip(
        volume,
        LOWER,
        UPPER,
        out=volume
    )

    volume -= LOWER

    volume /= (
        UPPER - LOWER
    )

    return volume.astype(
        np.float32,
        copy=False
    )


# ------------------------------------------------------------
# 9. NIFTI PATIENT LOADER
# ------------------------------------------------------------

def load_nifti(row):

    ct_path = Path(
        str(row["ct_path"])
    )

    mask_path = Path(
        str(row["pancreas_mask_path"])
    )

    if not ct_path.is_file():

        raise FileNotFoundError(
            f"CT missing: {ct_path}"
        )

    if not mask_path.is_file():

        raise FileNotFoundError(
            f"Pancreas mask missing: {mask_path}"
        )


    # Load NIfTI files.
    ct_img = nib.load(
        str(ct_path)
    )

    mask_img = nib.load(
        str(mask_path)
    )


    # Reorient CT to closest RAS orientation.
    ct_ras = nib.as_closest_canonical(
        ct_img
    )


    # Align mask to CT grid.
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


    if ct.ndim != 3 or mask.ndim != 3:

        raise RuntimeError(
            "Expected 3D NIfTI CT and mask."
        )


    # RAS array order:
    # X, Y, Z
    #
    # Axial slice bag order:
    # Z, Y, X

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


    if ct.shape != mask.shape:

        raise RuntimeError(
            "NIfTI CT/mask shape mismatch."
        )


    if np.count_nonzero(mask) == 0:

        raise RuntimeError(
            "Empty NIfTI pancreas mask."
        )


    return ct, mask


# ------------------------------------------------------------
# 10. DICOM CT RECONSTRUCTION
# ------------------------------------------------------------

def load_dicom_ct(directory):

    directory = Path(
        str(directory)
    )

    if not directory.is_dir():

        raise FileNotFoundError(
            f"DICOM directory missing: {directory}"
        )


    datasets = []

    for path in directory.iterdir():

        if not path.is_file():
            continue

        try:

            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=False
            )

            if (
                getattr(ds, "Modality", "") == "CT"
                and hasattr(ds, "PixelData")
            ):

                datasets.append(ds)

        except Exception:
            continue


    if not datasets:

        raise RuntimeError(
            f"No readable CT DICOM files in {directory}"
        )


    # Confirm a single CT series.
    series_uids = {
        str(ds.SeriesInstanceUID)
        for ds in datasets
    }

    if len(series_uids) != 1:

        raise RuntimeError(
            f"Expected one CT series, found {len(series_uids)}"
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


    # Physical slice sorting.
    positioned = []

    for ds in datasets:

        if not hasattr(ds, "ImagePositionPatient"):

            raise RuntimeError(
                "CT slice lacks ImagePositionPatient."
            )


        position = np.asarray(
            ds.ImagePositionPatient,
            dtype=np.float64
        )

        location = float(
            np.dot(position, normal)
        )

        positioned.append(
            (location, ds)
        )


    positioned.sort(
        key=lambda item: item[0]
    )


    locations = np.asarray(
        [
            item[0]
            for item in positioned
        ],
        dtype=np.float64
    )


    if len(locations) > 1:

        differences = np.diff(locations)

        if np.any(differences <= 0):

            raise RuntimeError(
                "Duplicate CT slice positions."
            )

        if not np.allclose(
            differences,
            np.median(differences),
            rtol=0.05,
            atol=0.05
        ):

            raise RuntimeError(
                "Irregular CT slice spacing detected."
            )


    rows = int(reference.Rows)

    cols = int(reference.Columns)


    pixel_spacing = np.asarray(
        reference.PixelSpacing,
        dtype=np.float64
    )


    slices = []

    sop_lookup = {}


    for index, (_, ds) in enumerate(positioned):

        if (
            int(ds.Rows) != rows
            or int(ds.Columns) != cols
        ):

            raise RuntimeError(
                "Inconsistent CT dimensions."
            )


        if not np.allclose(
            np.asarray(
                ds.ImageOrientationPatient,
                dtype=np.float64
            ),
            orientation,
            atol=1e-4
        ):

            raise RuntimeError(
                "Inconsistent CT orientation."
            )


        if not np.allclose(
            np.asarray(
                ds.PixelSpacing,
                dtype=np.float64
            ),
            pixel_spacing,
            atol=1e-4
        ):

            raise RuntimeError(
                "Inconsistent CT pixel spacing."
            )


        pixels = ds.pixel_array.astype(
            np.float32
        )


        slope = float(
            getattr(
                ds,
                "RescaleSlope",
                1.0
            )
        )

        intercept = float(
            getattr(
                ds,
                "RescaleIntercept",
                0.0
            )
        )


        pixels = (
            pixels * slope
        ) + intercept


        slices.append(pixels)


        sop_uid = str(
            ds.SOPInstanceUID
        )


        if sop_uid in sop_lookup:

            raise RuntimeError(
                "Duplicate CT SOP Instance UID."
            )


        sop_lookup[sop_uid] = index


    volume = np.stack(
        slices,
        axis=0
    )


    return {
        "volume": volume,
        "sop_lookup": sop_lookup
    }


# ------------------------------------------------------------
# 11. DICOM SEG FRAME REFERENCE EXTRACTION
# ------------------------------------------------------------

def frame_references(frame_group):

    references = []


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

            if hasattr(
                source,
                "ReferencedSOPInstanceUID"
            ):

                references.append(
                    str(
                        source.ReferencedSOPInstanceUID
                    )
                )


    if not references:

        sources = getattr(
            frame_group,
            "SourceImageSequence",
            []
        )


        for source in sources:

            if hasattr(
                source,
                "ReferencedSOPInstanceUID"
            ):

                references.append(
                    str(
                        source.ReferencedSOPInstanceUID
                    )
                )


    return list(
        dict.fromkeys(references)
    )


# ------------------------------------------------------------
# 12. TCIA SEG DECODING
# ------------------------------------------------------------

def load_tcia(row):

    patient_id = str(
        row["patient_id"]
    )


    mapping_row = mapping_lookup.get(
        patient_id
    )


    if mapping_row is None:

        raise RuntimeError(
            f"TCIA mapping missing for {patient_id}"
        )


    if str(mapping_row["status"]) != "PASS":

        raise RuntimeError(
            f"TCIA mapping failed for {patient_id}"
        )


    # Reconstruct CT.
    ct_info = load_dicom_ct(
        row["dicom_directory"]
    )

    ct = ct_info["volume"]


    # Read pancreas SEG.
    seg_path = Path(
        str(row["pancreas_mask_path"])
    )

    if not seg_path.is_file():

        raise FileNotFoundError(
            f"SEG missing: {seg_path}"
        )


    seg = pydicom.dcmread(
        str(seg_path)
    )


    if str(
        getattr(seg, "Modality", "")
    ) != "SEG":

        raise RuntimeError(
            "Annotation file is not DICOM SEG."
        )


    # Identify pancreas segment.
    segment_items = getattr(
        seg,
        "SegmentSequence",
        []
    )


    pancreas_numbers = [
        int(item.SegmentNumber)
        for item in segment_items
        if "pancreas" in str(
            getattr(
                item,
                "SegmentLabel",
                ""
            )
        ).lower()
    ]


    if len(pancreas_numbers) != 1:

        raise RuntimeError(
            f"Pancreas segment not uniquely identified: "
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
            "SEG frame metadata and pixel count mismatch."
        )


    depth, rows, cols = ct.shape


    mask = np.zeros(
        (depth, rows, cols),
        dtype=np.uint8
    )


    matched = 0


    for frame_index, frame_group in enumerate(
        frame_groups
    ):

        segment_identification = getattr(
            frame_group,
            "SegmentIdentificationSequence",
            []
        )


        if not segment_identification:

            raise RuntimeError(
                f"Missing segment identification "
                f"for frame {frame_index}"
            )


        segment_number = int(
            segment_identification[
                0
            ].ReferencedSegmentNumber
        )


        if segment_number != pancreas_number:
            continue


        references = frame_references(
            frame_group
        )


        if len(references) != 1:

            raise RuntimeError(
                f"Frame {frame_index}: expected one CT "
                f"reference, found {len(references)}"
            )


        sop_uid = references[0]


        if sop_uid not in ct_info["sop_lookup"]:

            raise RuntimeError(
                f"Referenced CT SOP UID not found: {sop_uid}"
            )


        ct_index = ct_info["sop_lookup"][sop_uid]


        frame = pixels[frame_index]


        if frame.shape != (rows, cols):

            raise RuntimeError(
                f"SEG frame shape mismatch: {frame.shape}"
            )


        mask[ct_index] = np.maximum(
            mask[ct_index],
            (frame > 0).astype(np.uint8)
        )


        matched += 1


    if matched == 0:

        raise RuntimeError(
            "No pancreas SEG frames matched."
        )


    if np.count_nonzero(mask) == 0:

        raise RuntimeError(
            "Decoded TCIA pancreas mask is empty."
        )


    ct = normalize_ct(ct)


    return ct, mask, matched


# ------------------------------------------------------------
# 13. SELECT PANCREAS-POSITIVE AXIAL SLICES
# ------------------------------------------------------------

def get_pancreas_slice_indices(mask):

    if mask.ndim != 3:

        raise ValueError(
            "Expected 3D pancreas mask."
        )


    # Slice-by-slice processing avoids creating a large
    # full-volume boolean array or large reduction temporary.
    indices = []

    for z in range(mask.shape[0]):

        if np.any(mask[z] != 0):

            indices.append(z)


    if not indices:

        raise RuntimeError(
            "No pancreas-positive slices found."
        )


    return np.asarray(
        indices,
        dtype=np.int32
    )


# ------------------------------------------------------------
# 14. RESIZE AXIAL SLICE
# ------------------------------------------------------------

def resize_slice(image):

    if image.ndim != 2:

        raise ValueError(
            f"Expected 2D slice, got {image.shape}"
        )


    target_h, target_w = TARGET_SIZE

    h, w = image.shape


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


    # Ensure exact target dimensions.
    if resized.shape != TARGET_SIZE:

        raise RuntimeError(
            f"Resized shape mismatch: {resized.shape}"
        )


    return resized.astype(
        np.float32
    )


# ------------------------------------------------------------
# 15. BUILD PATIENT SLICE BAG
# ------------------------------------------------------------

def build_patient_bag(row):

    patient_id = str(
        row["patient_id"]
    )

    cohort = str(
        row["cohort"]
    )

    label = int(
        row["label"]
    )


    print("Loading volume...")


    if cohort == "CPTAC-PDA":

        ct, mask = load_nifti(row)

        matched_frames = None


    elif cohort == "TCIA-Pancreas-CT":

        ct, mask, matched_frames = load_tcia(row)


    else:

        raise ValueError(
            f"Unsupported primary cohort: {cohort}"
        )


    if ct.shape != mask.shape:

        raise RuntimeError(
            f"{patient_id}: CT/mask shape mismatch."
        )


    # Fast slice-by-slice mask processing.
    slice_indices = get_pancreas_slice_indices(
        mask
    )


    print(
        "Selected pancreas slices:",
        len(slice_indices)
    )


    # Resize selected CT slices.
    bag = np.stack(
        [
            resize_slice(ct[index])
            for index in slice_indices
        ],
        axis=0
    )


    # Convert to:
    # N, Channel, Height, Width
    bag = bag[:, np.newaxis, :, :]


    bag = bag.astype(
        np.float32
    )


    if bag.shape[1:] != (
        1,
        TARGET_SIZE[0],
        TARGET_SIZE[1]
    ):

        raise RuntimeError(
            f"Invalid bag shape: {bag.shape}"
        )


    if not np.isfinite(bag).all():

        raise RuntimeError(
            f"{patient_id}: Non-finite bag values."
        )


    if bag.min() < 0 or bag.max() > 1:

        raise RuntimeError(
            f"{patient_id}: Intensity outside [0,1]."
        )


    output_path = (
        BAG_DIR
        / f"{patient_id}_bag.npz"
    )


    np.savez_compressed(
        output_path,
        images=bag,
        slice_indices=slice_indices,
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
# 16. VALIDATE EXISTING PATIENT BAG FOR RESUME
# ------------------------------------------------------------

def validate_existing_bag(
    path,
    row
):

    if not path.is_file():
        return None


    try:

        with np.load(
            path,
            allow_pickle=False
        ) as saved:

            images = saved["images"]

            indices = saved["slice_indices"]

            saved_id = str(
                saved["patient_id"].item()
            )

            saved_cohort = str(
                saved["cohort"].item()
            )

            saved_label = int(
                saved["label"].item()
            )


            expected_id = str(
                row["patient_id"]
            )

            expected_cohort = str(
                row["cohort"]
            )

            expected_label = int(
                row["label"]
            )


            valid = (

                saved_id == expected_id

                and saved_cohort == expected_cohort

                and saved_label == expected_label

                and images.ndim == 4

                and images.shape[1:] == (
                    1,
                    TARGET_SIZE[0],
                    TARGET_SIZE[1]
                )

                and len(indices) == len(images)

                and len(images) > 0

                and np.isfinite(images).all()

                and images.min() >= 0

                and images.max() <= 1

                and np.all(np.diff(indices) > 0)

            )


            if not valid:
                return None


            return {
                "patient_id": saved_id,
                "cohort": saved_cohort,
                "label": saved_label,
                "slice_count": len(images),
                "bag_shape": str(images.shape),
                "matched_seg_frames": None,
                "output_path": str(path),
                "status": "PASS",
                "error": ""
            }


    except Exception:

        return None


# ------------------------------------------------------------
# 17. SAVE PROGRESS AFTER EVERY PATIENT
# ------------------------------------------------------------

def save_progress(results):

    report = pd.DataFrame(results)

    report.to_csv(
        REPORT_PATH,
        index=False
    )


    summary = {

        "step": 6,

        "description": "Primary cohort slice bag preparation",

        "total_patients": len(primary),

        "processed_records": len(results),

        "passed": int(
            (report["status"] == "PASS").sum()
        ),

        "failed": int(
            (report["status"] == "FAIL").sum()
        ),

        "output_directory": str(OUTPUT_DIR),

        "bag_directory": str(BAG_DIR),

        "target_size": list(TARGET_SIZE),

        "intensity_range": [
            LOWER,
            UPPER
        ],

        "external_msd_processed": False

    }


    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )


# ------------------------------------------------------------
# 18. PROCESS ALL 122 PRIMARY PATIENTS
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("STARTING PRIMARY COHORT PROCESSING")
print("=" * 75)


results = []

start_time = time.time()


for index, row in primary.iterrows():

    patient_id = str(
        row["patient_id"]
    )

    cohort = str(
        row["cohort"]
    )


    print("\n" + "-" * 70)

    print(
        f"[{index + 1}/122] "
        f"{patient_id} | {cohort}"
    )

    print("-" * 70)


    output_path = (
        BAG_DIR
        / f"{patient_id}_bag.npz"
    )


    # --------------------------------------------------------
    # Resume support
    # --------------------------------------------------------

    existing = validate_existing_bag(
        output_path,
        row
    )


    if existing is not None:

        results.append(existing)

        print(
            "SKIPPED - existing valid bag",
            "| slices:",
            existing["slice_count"]
        )

        save_progress(results)

        continue


    # --------------------------------------------------------
    # Build new bag
    # --------------------------------------------------------

    try:

        result = build_patient_bag(row)

        results.append(result)

        print(
            "PASS | slices:",
            result["slice_count"]
        )

        print(
            "Bag shape:",
            result["bag_shape"]
        )


    except Exception as error:

        print(
            "FAIL:",
            str(error)
        )

        traceback.print_exc()


        results.append({

            "patient_id": patient_id,

            "cohort": cohort,

            "label": int(row["label"]),

            "slice_count": 0,

            "bag_shape": "",

            "matched_seg_frames": None,

            "output_path": "",

            "status": "FAIL",

            "error": str(error)

        })


    # Save progress after each patient.
    save_progress(results)


# ------------------------------------------------------------
# 19. FINAL REPORT
# ------------------------------------------------------------

report = pd.DataFrame(
    results
)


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


cptac_fail = int(
    (
        (report["cohort"] == "CPTAC-PDA")
        & (report["status"] == "FAIL")
    ).sum()
)


tcia_fail = int(
    (
        (report["cohort"] == "TCIA-Pancreas-CT")
        & (report["status"] == "FAIL")
    ).sum()
)


elapsed = time.time() - start_time


print("\n" + "=" * 75)
print("STEP 06 FINAL SUMMARY")
print("=" * 75)


print("Total primary patients:", len(report))

print("Successfully prepared:", passed)

print("Failed:", failed)

print("\nCPTAC-PDA:")

print("Passed:", cptac_pass, "/ 42")

print("Failed:", cptac_fail, "/ 42")


print("\nTCIA-Pancreas-CT:")

print("Passed:", tcia_pass, "/ 80")

print("Failed:", tcia_fail, "/ 80")


print(
    "\nTotal selected slices:",
    int(report["slice_count"].sum())
)


print(
    "Processing time:",
    round(elapsed / 60, 2),
    "minutes"
)


print("\nOutput directory:", OUTPUT_DIR)

print("Bag directory:", BAG_DIR)

print("Patient report:", REPORT_PATH)

print("Fold assignments:", FOLD_OUTPUT_PATH)


if passed == 122 and failed == 0:

    print(
        "\nPRIMARY COHORT PREPARATION: PASS"
    )

    print(
        "All 122 patient bags were successfully prepared."
    )

else:

    print(
        "\nPRIMARY COHORT PREPARATION: INCOMPLETE"
    )

    print(
        "Review the failed patients in the CSV report."
    )

    print(
        "Rerun this script to retry failed patients."
    )


print("\nOriginal CT and mask files were not modified.")

print("MSD external cohort was not processed.")

print("\nSTEP 06 FINISHED")
