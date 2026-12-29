
from pathlib import Path
import argparse
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom

from nibabel.processing import resample_from_to
from scipy.ndimage import zoom


# ============================================================
# 1. PATHS AND FROZEN PREPROCESSING CONFIGURATION
# ============================================================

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

BASE_BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step18a_anatomical_bags"
)

REPORT_PATH = OUTPUT_DIR / "step18a_patient_report.csv"
SUMMARY_PATH = OUTPUT_DIR / "step18a_summary.json"

# Frozen values from the closed preprocessing configuration.
LOWER = -200.0
UPPER = 300.0
TARGET_SIZE = (224, 224)

PRIMARY_COHORTS = {
    "CPTAC-PDA",
    "TCIA-Pancreas-CT",
}


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================

def validate_configuration():

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    configured_size = tuple(
        config["geometry"]["target_in_plane_size"]
    )

    if configured_size != TARGET_SIZE:
        raise RuntimeError(
            f"Target-size mismatch: {configured_size}"
        )

    if LOWER >= UPPER:
        raise RuntimeError("Invalid clipping bounds.")

    print("Frozen preprocessing configuration validated.")
    print("Intensity clipping:", LOWER, "to", UPPER)
    print("Target size:", TARGET_SIZE)


# ============================================================
# 3. NORMALIZATION
# ============================================================

def normalize_ct(volume):

    volume = np.asarray(volume, dtype=np.float32)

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
    volume /= (UPPER - LOWER)

    return volume.astype(np.float32, copy=False)


# ============================================================
# 4. NIFTI LOADING — CPTAC
# ============================================================

def load_nifti(row):

    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    if not ct_path.is_file():
        raise FileNotFoundError(f"CT missing: {ct_path}")

    if not mask_path.is_file():
        raise FileNotFoundError(
            f"Pancreas mask missing: {mask_path}"
        )

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    ct_ras = nib.as_closest_canonical(ct_img)

    mask_aligned = resample_from_to(
        mask_img,
        (ct_ras.shape, ct_ras.affine),
        order=0
    )

    ct = ct_ras.get_fdata(dtype=np.float32)
    mask = mask_aligned.get_fdata(dtype=np.float32)

    if ct.ndim != 3 or mask.ndim != 3:
        raise RuntimeError("Expected 3D NIfTI CT and mask.")

    # RAS X,Y,Z -> axial Z,Y,X
    ct = np.transpose(ct, (2, 1, 0))
    mask = np.transpose(mask, (2, 1, 0))

    mask = (mask > 0).astype(np.uint8)

    ct = normalize_ct(ct)

    if ct.shape != mask.shape:
        raise RuntimeError("NIfTI CT/mask shape mismatch.")

    if np.count_nonzero(mask) == 0:
        raise RuntimeError("Empty NIfTI pancreas mask.")

    return ct, mask, None


# ============================================================
# 5. DICOM CT RECONSTRUCTION — TCIA
# ============================================================

def load_dicom_ct(directory):

    directory = Path(str(directory))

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

    normal = np.cross(row_direction, column_direction)
    normal /= np.linalg.norm(normal)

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

        location = float(np.dot(position, normal))
        positioned.append((location, ds))

    positioned.sort(key=lambda item: item[0])

    locations = np.asarray(
        [item[0] for item in positioned],
        dtype=np.float64
    )

    if len(locations) > 1:

        differences = np.diff(locations)

        if np.any(differences <= 0):
            raise RuntimeError("Duplicate CT slice positions.")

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
            raise RuntimeError("Inconsistent CT dimensions.")

        if not np.allclose(
            np.asarray(ds.ImageOrientationPatient, dtype=np.float64),
            orientation,
            atol=1e-4
        ):
            raise RuntimeError("Inconsistent CT orientation.")

        if not np.allclose(
            np.asarray(ds.PixelSpacing, dtype=np.float64),
            pixel_spacing,
            atol=1e-4
        ):
            raise RuntimeError("Inconsistent CT pixel spacing.")

        pixels = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))

        pixels = (pixels * slope) + intercept

        slices.append(pixels)

        sop_uid = str(ds.SOPInstanceUID)

        if sop_uid in sop_lookup:
            raise RuntimeError(
                "Duplicate CT SOP Instance UID."
            )

        sop_lookup[sop_uid] = index

    volume = np.stack(slices, axis=0)

    return {
        "volume": volume,
        "sop_lookup": sop_lookup
    }


# ============================================================
# 6. DICOM SEG REFERENCE EXTRACTION
# ============================================================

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

            if hasattr(source, "ReferencedSOPInstanceUID"):
                references.append(
                    str(source.ReferencedSOPInstanceUID)
                )

    if not references:

        sources = getattr(
            frame_group,
            "SourceImageSequence",
            []
        )

        for source in sources:

            if hasattr(source, "ReferencedSOPInstanceUID"):
                references.append(
                    str(source.ReferencedSOPInstanceUID)
                )

    return list(dict.fromkeys(references))


# ============================================================
# 7. TCIA SEG DECODING
# ============================================================

def load_tcia(row, mapping_lookup):

    patient_id = str(row["patient_id"])

    mapping_row = mapping_lookup.get(patient_id)

    if mapping_row is None:
        raise RuntimeError(
            f"TCIA mapping missing for {patient_id}"
        )

    if str(mapping_row["status"]) != "PASS":
        raise RuntimeError(
            f"TCIA mapping failed for {patient_id}"
        )

    ct_info = load_dicom_ct(row["dicom_directory"])
    ct = ct_info["volume"]

    seg_path = Path(str(row["pancreas_mask_path"]))

    if not seg_path.is_file():
        raise FileNotFoundError(f"SEG missing: {seg_path}")

    seg = pydicom.dcmread(str(seg_path))

    if str(getattr(seg, "Modality", "")) != "SEG":
        raise RuntimeError("Annotation file is not DICOM SEG.")

    segment_items = getattr(seg, "SegmentSequence", [])

    pancreas_numbers = [
        int(item.SegmentNumber)
        for item in segment_items
        if "pancreas" in str(
            getattr(item, "SegmentLabel", "")
        ).lower()
    ]

    if len(pancreas_numbers) != 1:
        raise RuntimeError(
            "Pancreas segment not uniquely identified: "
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

    for frame_index, frame_group in enumerate(frame_groups):

        segment_identification = getattr(
            frame_group,
            "SegmentIdentificationSequence",
            []
        )

        if not segment_identification:
            raise RuntimeError(
                f"Missing segment identification for frame {frame_index}"
            )

        segment_number = int(
            segment_identification[0].ReferencedSegmentNumber
        )

        if segment_number != pancreas_number:
            continue

        references = frame_references(frame_group)

        if len(references) != 1:
            raise RuntimeError(
                f"Frame {frame_index}: expected one CT reference, "
                f"found {len(references)}"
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
        raise RuntimeError("No pancreas SEG frames matched.")

    if np.count_nonzero(mask) == 0:
        raise RuntimeError("Decoded TCIA pancreas mask is empty.")

    ct = normalize_ct(ct)

    return ct, mask, matched


# ============================================================
# 8. RESIZING AND SLICE SELECTION
# ============================================================

def get_pancreas_slice_indices(mask):

    if mask.ndim != 3:
        raise ValueError("Expected 3D pancreas mask.")

    indices = []

    for z in range(mask.shape[0]):

        if np.any(mask[z] != 0):
            indices.append(z)

    if not indices:
        raise RuntimeError(
            "No pancreas-positive slices found."
        )

    return np.asarray(indices, dtype=np.int32)


def resize_ct_slice(image):

    if image.ndim != 2:
        raise ValueError("Expected 2D CT slice.")

    h, w = image.shape
    target_h, target_w = TARGET_SIZE

    resized = zoom(
        image,
        (target_h / h, target_w / w),
        order=1,
        mode="nearest",
        prefilter=False
    )

    if resized.shape != TARGET_SIZE:
        raise RuntimeError(
            f"CT resize shape mismatch: {resized.shape}"
        )

    return resized.astype(np.float32)


def resize_mask_slice(mask):

    if mask.ndim != 2:
        raise ValueError("Expected 2D mask slice.")

    h, w = mask.shape
    target_h, target_w = TARGET_SIZE

    resized = zoom(
        mask.astype(np.uint8),
        (target_h / h, target_w / w),
        order=0,
        mode="nearest",
        prefilter=False
    )

    if resized.shape != TARGET_SIZE:
        raise RuntimeError(
            f"Mask resize shape mismatch: {resized.shape}"
        )

    resized = (resized > 0).astype(np.uint8)

    return resized


# ============================================================
# 9. EXISTING BAG CONSISTENCY CHECK
# ============================================================

def validate_against_model1_bag(patient_id, slice_indices):

    path = BASE_BAG_DIR / f"{patient_id}_bag.npz"

    if not path.is_file():
        raise FileNotFoundError(
            f"Existing Model 1 bag missing: {path}"
        )

    with np.load(path, allow_pickle=False) as saved:

        old_images = saved["images"]
        old_indices = saved["slice_indices"]

        saved_id = str(saved["patient_id"].item())

    if saved_id != patient_id:
        raise RuntimeError("Existing bag patient ID mismatch.")

    if old_images.ndim != 4 or old_images.shape[1] != 1:
        raise RuntimeError("Unexpected existing Model 1 bag shape.")

    if not np.array_equal(old_indices, slice_indices):
        raise RuntimeError(
            f"{patient_id}: New slice indices do not match Model 1."
        )

    return len(old_indices)



def validate_existing_anatomical_bag(row):

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])
    label = int(row["label"])

    output_path = OUTPUT_DIR / f"{patient_id}_anatomical_bag.npz"
    old_path = BASE_BAG_DIR / f"{patient_id}_bag.npz"

    if not output_path.is_file():
        return None

    if not old_path.is_file():
        raise FileNotFoundError(f"Model 1 bag missing for {patient_id}: {old_path}")

    with np.load(output_path, allow_pickle=False) as saved:
        images = saved["images"]
        indices = saved["slice_indices"]
        saved_id = str(saved["patient_id"].item())
        saved_cohort = str(saved["cohort"].item())
        saved_label = int(saved["label"])
        channel_names = saved["channel_names"].tolist()

    with np.load(old_path, allow_pickle=False) as old:
        old_images = old["images"]
        old_indices = old["slice_indices"]

    if saved_id != patient_id:
        raise RuntimeError("Existing anatomical bag patient ID mismatch.")
    if saved_cohort != cohort or saved_label != label:
        raise RuntimeError("Existing anatomical bag metadata mismatch.")
    if channel_names != ["ct", "pancreas_mask"]:
        raise RuntimeError("Unexpected anatomical channel names.")
    if images.ndim != 4 or images.shape[1:] != (2, 224, 224):
        raise RuntimeError(f"Invalid existing anatomical bag shape: {images.shape}")
    if old_images.ndim != 4 or old_images.shape[1] != 1:
        raise RuntimeError("Unexpected Model 1 bag shape.")
    if not np.array_equal(indices, old_indices):
        raise RuntimeError("Existing anatomical slice indices differ from Model 1.")
    if not np.array_equal(images[:, 0], old_images[:, 0]):
        raise RuntimeError("Existing anatomical CT channel differs from Model 1.")
    if not np.isfinite(images).all():
        raise RuntimeError("Existing anatomical bag contains non-finite values.")
    if images[:, 0].min() < 0 or images[:, 0].max() > 1:
        raise RuntimeError("Existing CT channel outside [0,1].")

    unique_mask_values = np.unique(images[:, 1])
    if not set(unique_mask_values.tolist()).issubset({0.0, 1.0}):
        raise RuntimeError("Existing pancreas mask is not binary.")
    if np.count_nonzero(images[:, 1]) == 0:
        raise RuntimeError("Existing pancreas mask is empty.")

    return {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": label,
        "slice_count": len(indices),
        "bag_shape": str(images.shape),
        "ct_min": float(images[:, 0].min()),
        "ct_max": float(images[:, 0].max()),
        "mask_pixels": int(np.count_nonzero(images[:, 1])),
        "mask_values": str(unique_mask_values.tolist()),
        "matched_seg_frames": None,
        "output_path": str(output_path),
        "status": "PASS_EXISTING",
        "error": ""
    }

# ============================================================
# 10. BUILD ANATOMICAL BAG
# ============================================================

def build_patient_bag(row, mapping_lookup):

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])
    label = int(row["label"])

    existing_result = validate_existing_anatomical_bag(row)
    if existing_result is not None:
        print("Existing anatomical bag validated. Reusing it.")
        return existing_result

    if cohort == "CPTAC-PDA":
        ct, mask, matched_frames = load_nifti(row)

    elif cohort == "TCIA-Pancreas-CT":
        ct, mask, matched_frames = load_tcia(
            row,
            mapping_lookup
        )

    else:
        raise ValueError(
            f"Unsupported primary cohort: {cohort}"
        )

    if ct.shape != mask.shape:
        raise RuntimeError(
            f"{patient_id}: CT/mask shape mismatch."
        )

    slice_indices = get_pancreas_slice_indices(mask)

    # Verify identical slice selection to Model 1.
    old_slice_count = validate_against_model1_bag(
        patient_id,
        slice_indices
    )

    if old_slice_count != len(slice_indices):
        raise RuntimeError("Slice-count consistency failure.")

    ct_slices = []
    mask_slices = []

    for index in slice_indices:

        ct_resized = resize_ct_slice(ct[index])
        mask_resized = resize_mask_slice(mask[index])

        ct_slices.append(ct_resized)
        mask_slices.append(mask_resized)

    ct_bag = np.stack(ct_slices, axis=0)
    mask_bag = np.stack(mask_slices, axis=0)

    # N,H,W -> N,1,H,W
    ct_bag = ct_bag[:, np.newaxis, :, :]
    mask_bag = mask_bag[:, np.newaxis, :, :]

    # Channel 0 = CT; channel 1 = pancreas mask.
    images = np.concatenate(
        [ct_bag, mask_bag.astype(np.float32)],
        axis=1
    ).astype(np.float32)

    expected_shape = (
        len(slice_indices),
        2,
        TARGET_SIZE[0],
        TARGET_SIZE[1]
    )

    if images.shape != expected_shape:
        raise RuntimeError(
            f"{patient_id}: Invalid anatomical bag shape "
            f"{images.shape}"
        )

    if not np.isfinite(images).all():
        raise RuntimeError(
            f"{patient_id}: Non-finite values in anatomical bag."
        )

    if images[:, 0].min() < 0 or images[:, 0].max() > 1:
        raise RuntimeError(
            f"{patient_id}: CT values outside [0,1]."
        )

    unique_mask_values = np.unique(images[:, 1])

    if not set(unique_mask_values.tolist()).issubset({0.0, 1.0}):
        raise RuntimeError(
            f"{patient_id}: Mask is not binary: {unique_mask_values}"
        )

    if np.count_nonzero(images[:, 1]) == 0:
        raise RuntimeError(
            f"{patient_id}: Resized pancreas mask is empty."
        )

    output_path = OUTPUT_DIR / f"{patient_id}_anatomical_bag.npz"

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {output_path}"
        )

    np.savez_compressed(
        output_path,
        images=images,
        slice_indices=slice_indices,
        patient_id=np.asarray(patient_id),
        cohort=np.asarray(cohort),
        label=np.int64(label),
        channel_names=np.asarray(
            ["ct", "pancreas_mask"]
        )
    )

    return {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": label,
        "slice_count": len(slice_indices),
        "bag_shape": str(images.shape),
        "ct_min": float(images[:, 0].min()),
        "ct_max": float(images[:, 0].max()),
        "mask_pixels": int(np.count_nonzero(images[:, 1])),
        "mask_values": str(unique_mask_values.tolist()),
        "matched_seg_frames": matched_frames,
        "output_path": str(output_path),
        "status": "PASS",
        "error": ""
    }


# ============================================================
# 11. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
    "--limit",
    type=int,
    default=3,
    help="Number of patients to process."
)

    parser.add_argument(
        "--patient-id",
        type=str,
        default=None,
        help="Process one specific patient."
    )

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be at least 1.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    validate_configuration()

    manifest = pd.read_csv(MANIFEST_PATH)
    folds = pd.read_csv(FOLDS_PATH)
    mapping = pd.read_csv(MAPPING_PATH)

    primary = manifest[
        manifest["cohort"].isin(PRIMARY_COHORTS)
    ].copy()

    if len(primary) != 122:
        raise RuntimeError(
            f"Expected 122 primary patients, found {len(primary)}"
        )

    if primary["patient_id"].duplicated().any():
        raise RuntimeError("Duplicate primary patient IDs.")

    fold_patients = set(folds["patient_id"].astype(str))
    manifest_patients = set(primary["patient_id"].astype(str))

    if fold_patients != manifest_patients:
        raise RuntimeError(
            "Manifest and preserved fold patient sets differ."
        )

    mapping_lookup = {
        str(row["patient_id"]): row
        for _, row in mapping.iterrows()
    }

    if len(mapping_lookup) != 80:
        raise RuntimeError(
            "Expected 80 unique TCIA mapping records."
        )

    # Stable ordering for reproducible test selection.
    primary = primary.sort_values(
        ["cohort", "patient_id"]
    ).reset_index(drop=True)

    if args.patient_id:

        selected = primary[
            primary["patient_id"].astype(str) == args.patient_id
        ]

        if len(selected) != 1:
            raise RuntimeError(
                f"Expected exactly one patient: {args.patient_id}"
            )

    else:
        selected = primary.head(args.limit)

    print("\n" + "=" * 70)
    print("STEP 18A — ANATOMICAL BAG CONSTRUCTION")
    print("=" * 70)

    print("Primary patients:", len(primary))
    print("Selected for this run:", len(selected))
    print("Output directory:", OUTPUT_DIR)

    results = []

    for _, row in selected.iterrows():

        patient_id = str(row["patient_id"])

        print("\nProcessing:", patient_id)

        try:
            result = build_patient_bag(
                row,
                mapping_lookup
            )

            results.append(result)

            print("Status:", result["status"])
            print("Shape:", result["bag_shape"])
            print("Slices:", result["slice_count"])
            print("Mask pixels:", result["mask_pixels"])

        except Exception as exc:

            traceback.print_exc()

            results.append({
                "patient_id": patient_id,
                "cohort": str(row["cohort"]),
                "label": int(row["label"]),
                "slice_count": 0,
                "bag_shape": "",
                "ct_min": None,
                "ct_max": None,
                "mask_pixels": 0,
                "mask_values": "",
                "matched_seg_frames": None,
                "output_path": "",
                "status": "FAIL",
                "error": str(exc)
            })

    run_report = pd.DataFrame(results)

    # Preserve prior successful patient rows across partial/resumed runs.
    if REPORT_PATH.is_file():
        previous_report = pd.read_csv(REPORT_PATH)
        combined_report = pd.concat(
            [previous_report, run_report],
            ignore_index=True
        )
        combined_report = combined_report.drop_duplicates(
            subset=["patient_id"], keep="last"
        )
    else:
        combined_report = run_report.copy()

    # Keep report order aligned with the manifest's stable cohort/patient order.
    order_lookup = {
        str(patient_id): index
        for index, patient_id in enumerate(primary["patient_id"].astype(str))
    }
    combined_report["_order"] = combined_report["patient_id"].astype(str).map(order_lookup)
    combined_report = combined_report.sort_values("_order").drop(columns="_order")
    combined_report.to_csv(REPORT_PATH, index=False)

    passed = int(
        combined_report["status"].isin(["PASS", "PASS_EXISTING"]).sum()
    )
    failed = int((combined_report["status"] == "FAIL").sum())
    newly_created = int((combined_report["status"] == "PASS").sum())
    reused = int((combined_report["status"] == "PASS_EXISTING").sum())
    pending = int(len(primary) - len(combined_report))

    summary = {
        "step": "18A",
        "description": "Anatomical-context bag construction",
        "patients_in_current_run": len(selected),
        "patients_reported_to_date": len(combined_report),
        "primary_cohort_expected": len(primary),
        "passed": passed,
        "newly_created": newly_created,
        "reused_after_validation": reused,
        "failed": failed,
        "pending": pending,
        "target_size": list(TARGET_SIZE),
        "channels": [
            "CT",
            "pancreas_mask"
        ],
        "intensity_range": [LOWER, UPPER],
        "mask_interpolation_order": 0,
        "ct_interpolation_order": 1,
        "tumor_masks_used": False,
        "preserved_folds_modified": False,
        "original_model1_bags_modified": False,
        "status": (
            "PASS" if failed == 0 and passed == len(primary)
            and len(combined_report) == len(primary)
            else "IN_PROGRESS" if failed == 0
            else "REVIEW_REQUIRED"
        ),
        "report_is_cumulative": True,
        "report_path": str(REPORT_PATH)
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 70)
    print("STEP 18A SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
