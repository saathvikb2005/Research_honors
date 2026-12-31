
# ============================================================
# STEP22E-E: COHORT-WIDE SAVED BAG SOURCE TRACEABILITY AUDIT
# ============================================================
# Audits all 122 primary-cohort patient bags.
#
# CPTAC-PDA:
#   Reconstructs NIfTI CT and pancreas mask using Step 6.
#
# TCIA-Pancreas-CT:
#   Reconstructs DICOM CT and pancreas SEG using Step 6.
#
# Checks:
#   1. Patient / cohort / label identity
#   2. Source mask-positive slice indices
#   3. Saved bag slice-index correspondence
#   4. Pixel-level reconstruction
#   5. Bag shape, finite values and intensity range
#
# READ-ONLY:
#   Does not modify source images, masks, saved bags,
#   checkpoints, or training outputs.
# ============================================================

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
# 1. PATHS
# ------------------------------------------------------------

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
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

BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22e_e_cohort_wide_traceability_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_REPORT_PATH = (
    OUTPUT_DIR / "step22e_e_patient_traceability.csv"
)

SLICE_REPORT_PATH = (
    OUTPUT_DIR / "step22e_e_slice_comparison.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "step22e_e_summary.json"
)

REPORT_PATH = (
    OUTPUT_DIR / "step22e_e_report.txt"
)


# ------------------------------------------------------------
# 2. CONFIGURATION
# ------------------------------------------------------------

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

LOWER = float(CONFIG["intensity"]["lower_bound"])
UPPER = float(CONFIG["intensity"]["upper_bound"])

TARGET_SIZE = tuple(
    int(x)
    for x in CONFIG["geometry"]["target_in_plane_size"]
)

if len(TARGET_SIZE) != 2:
    raise ValueError("Expected two target dimensions.")

PRIMARY_COHORTS = {
    "CPTAC-PDA": 42,
    "TCIA-Pancreas-CT": 80
}

if UPPER <= LOWER:
    raise ValueError("Invalid intensity bounds.")


# ------------------------------------------------------------
# 3. LOAD MANIFEST AND TCIA MAPPING
# ------------------------------------------------------------

manifest = pd.read_csv(MANIFEST_PATH)
mapping = pd.read_csv(MAPPING_PATH)

required_manifest_columns = {
    "patient_id",
    "cohort",
    "label",
    "ct_path",
    "pancreas_mask_path",
    "dicom_directory"
}

missing = required_manifest_columns - set(manifest.columns)

if missing:
    raise RuntimeError(
        f"Manifest columns missing: {sorted(missing)}"
    )

primary = manifest[
    manifest["cohort"].isin(PRIMARY_COHORTS)
].copy()

primary["patient_id"] = (
    primary["patient_id"].astype(str)
)

if len(primary) != 122:
    raise RuntimeError(
        f"Expected 122 primary patients, found {len(primary)}"
    )

if primary["patient_id"].duplicated().any():
    raise RuntimeError("Duplicate patient IDs in manifest.")

for cohort, expected in PRIMARY_COHORTS.items():
    actual = int((primary["cohort"] == cohort).sum())
    if actual != expected:
        raise RuntimeError(
            f"{cohort}: expected {expected}, found {actual}"
        )

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}


# ------------------------------------------------------------
# 4. COMMON PREPROCESSING FUNCTIONS
# ------------------------------------------------------------

def normalize_ct(volume):

    volume = np.asarray(volume, dtype=np.float32)

    volume = np.nan_to_num(
        volume,
        nan=LOWER,
        posinf=UPPER,
        neginf=LOWER
    )

    np.clip(volume, LOWER, UPPER, out=volume)

    volume -= LOWER
    volume /= (UPPER - LOWER)

    return volume.astype(np.float32, copy=False)


def get_slice_indices(mask):

    indices = []

    for z in range(mask.shape[0]):
        if np.any(mask[z] != 0):
            indices.append(z)

    if not indices:
        raise RuntimeError("No mask-positive slices found.")

    return np.asarray(indices, dtype=np.int32)


def resize_slice(image):

    if image.ndim != 2:
        raise ValueError(
            f"Expected 2D slice, received {image.shape}"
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

    if resized.shape != TARGET_SIZE:
        raise RuntimeError(
            f"Resize shape mismatch: {resized.shape}"
        )

    return resized.astype(np.float32)


def build_bag_from_volume(ct, mask):

    if ct.shape != mask.shape:
        raise RuntimeError(
            f"CT/mask shape mismatch: {ct.shape} vs {mask.shape}"
        )

    indices = get_slice_indices(mask)

    images = np.stack(
        [resize_slice(ct[index]) for index in indices],
        axis=0
    )

    images = images[:, np.newaxis, :, :].astype(np.float32)

    return images, indices


# ------------------------------------------------------------
# 5. CPTAC NIFTI RECONSTRUCTION
# ------------------------------------------------------------

def load_nifti_patient(row):

    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    if not ct_path.is_file():
        raise FileNotFoundError(f"CT missing: {ct_path}")

    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask missing: {mask_path}")

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    # Match Step 6.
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

    # RAS XYZ -> axial ZYX, matching Step 6.
    ct = np.transpose(ct, (2, 1, 0))
    mask = np.transpose(mask, (2, 1, 0))

    mask = (mask > 0).astype(np.uint8)

    ct = normalize_ct(ct)

    return ct, mask


# ------------------------------------------------------------
# 6. TCIA DICOM CT RECONSTRUCTION
# ------------------------------------------------------------

def load_dicom_ct(directory):

    directory = Path(str(directory))

    if not directory.is_dir():
        raise FileNotFoundError(
            f"DICOM directory missing: {directory}"
        )

    datasets = []

    # Match Step 6: inspect files directly in this directory.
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
            f"No readable CT DICOM files: {directory}"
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
                "Irregular CT slice spacing."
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

        pixels = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))

        pixels = pixels * slope + intercept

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


# ------------------------------------------------------------
# 7. DICOM SEG FRAME REFERENCES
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


# ------------------------------------------------------------
# 8. TCIA DICOM SEG RECONSTRUCTION
# ------------------------------------------------------------

def load_tcia_patient(row):

    patient_id = str(row["patient_id"])

    mapping_row = mapping_lookup.get(patient_id)

    if mapping_row is None:
        raise RuntimeError(
            f"TCIA mapping missing for {patient_id}"
        )

    if str(mapping_row["status"]) != "PASS":
        raise RuntimeError(
            f"TCIA mapping status is not PASS for {patient_id}"
        )

    ct_info = load_dicom_ct(row["dicom_directory"])
    ct = ct_info["volume"]

    seg_path = Path(str(row["pancreas_mask_path"]))

    if not seg_path.is_file():
        raise FileNotFoundError(
            f"SEG missing: {seg_path}"
        )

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

    matched_frames = 0

    for frame_index, frame_group in enumerate(frame_groups):

        segment_identification = getattr(
            frame_group,
            "SegmentIdentificationSequence",
            []
        )

        if not segment_identification:
            raise RuntimeError(
                f"Missing segment identification at frame {frame_index}"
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

        matched_frames += 1

    if matched_frames == 0:
        raise RuntimeError(
            "No pancreas SEG frames matched."
        )

    if np.count_nonzero(mask) == 0:
        raise RuntimeError(
            "Decoded pancreas SEG is empty."
        )

    ct = normalize_ct(ct)

    return ct, mask, matched_frames


# ------------------------------------------------------------
# 9. AUDIT ONE PATIENT
# ------------------------------------------------------------

def audit_patient(row):

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])
    expected_label = int(row["label"])

    result = {
        "patient_id": patient_id,
        "cohort": cohort,
        "expected_label": expected_label,
        "status": "ERROR",
        "bag_exists": False,
        "bag_patient_id_match": False,
        "bag_cohort_match": False,
        "bag_label_match": False,
        "source_slice_count": 0,
        "bag_slice_count": 0,
        "slice_indices_exact_match": False,
        "bag_indices_unique": False,
        "bag_indices_strictly_increasing": False,
        "bag_indices_in_bounds": False,
        "missing_source_indices": "",
        "unexpected_bag_indices": "",
        "bag_shape_valid": False,
        "bag_pixels_finite": False,
        "bag_values_in_range": False,
        "images_compared": 0,
        "exact_pixel_matches": 0,
        "mean_mae": None,
        "median_mae": None,
        "maximum_mae": None,
        "maximum_rmse": None,
        "maximum_absolute_difference": None,
        "matched_seg_frames": None,
        "errors": ""
    }

    slice_rows = []
    errors = []

    try:

        bag_path = BAG_DIR / f"{patient_id}_bag.npz"

        if not bag_path.is_file():
            raise FileNotFoundError(
                f"Saved bag missing: {bag_path}"
            )

        result["bag_exists"] = True

        # Reconstruct source using the Step 6 pathway.
        if cohort == "CPTAC-PDA":

            ct, mask = load_nifti_patient(row)
            matched_seg_frames = None

        elif cohort == "TCIA-Pancreas-CT":

            ct, mask, matched_seg_frames = load_tcia_patient(row)

        else:
            raise ValueError(
                f"Unsupported cohort: {cohort}"
            )

        result["matched_seg_frames"] = matched_seg_frames

        reconstructed_images, source_indices = (
            build_bag_from_volume(ct, mask)
        )

        result["source_slice_count"] = len(source_indices)

        # Read existing saved bag.
        with np.load(bag_path, allow_pickle=False) as data:

            required_keys = {
                "images",
                "slice_indices",
                "patient_id",
                "cohort",
                "label"
            }

            missing_keys = required_keys - set(data.files)

            if missing_keys:
                raise RuntimeError(
                    f"Bag keys missing: {sorted(missing_keys)}"
                )

            saved_images = np.asarray(
                data["images"],
                dtype=np.float32
            )

            saved_indices = np.asarray(
                data["slice_indices"],
                dtype=np.int64
            )

            saved_patient_id = str(
                np.asarray(data["patient_id"]).item()
            )

            saved_cohort = str(
                np.asarray(data["cohort"]).item()
            )

            saved_label = int(
                np.asarray(data["label"]).item()
            )

        result["bag_patient_id_match"] = (
            saved_patient_id == patient_id
        )

        result["bag_cohort_match"] = (
            saved_cohort == cohort
        )

        result["bag_label_match"] = (
            saved_label == expected_label
        )

        if not result["bag_patient_id_match"]:
            errors.append("Bag patient ID mismatch")

        if not result["bag_cohort_match"]:
            errors.append("Bag cohort mismatch")

        if not result["bag_label_match"]:
            errors.append("Bag label mismatch")

        result["bag_slice_count"] = len(saved_indices)

        result["bag_indices_unique"] = (
            len(np.unique(saved_indices)) == len(saved_indices)
        )

        result["bag_indices_strictly_increasing"] = (
            len(saved_indices) < 2
            or bool(np.all(np.diff(saved_indices) > 0))
        )

        result["bag_indices_in_bounds"] = bool(
            len(saved_indices) > 0
            and np.all(saved_indices >= 0)
            and np.all(saved_indices < mask.shape[0])
        )

        missing_indices = sorted(
            set(source_indices.tolist())
            - set(saved_indices.tolist())
        )

        unexpected_indices = sorted(
            set(saved_indices.tolist())
            - set(source_indices.tolist())
        )

        result["missing_source_indices"] = (
            ",".join(map(str, missing_indices))
        )

        result["unexpected_bag_indices"] = (
            ",".join(map(str, unexpected_indices))
        )

        result["slice_indices_exact_match"] = bool(
            np.array_equal(saved_indices, source_indices)
        )

        if not result["slice_indices_exact_match"]:
            errors.append("Slice-index mismatch")

        expected_shape = (
            len(source_indices),
            1,
            TARGET_SIZE[0],
            TARGET_SIZE[1]
        )

        result["bag_shape_valid"] = (
            saved_images.shape == expected_shape
        )

        if not result["bag_shape_valid"]:
            errors.append(
                f"Bag shape mismatch: {saved_images.shape}; "
                f"expected {expected_shape}"
            )

        result["bag_pixels_finite"] = bool(
            np.isfinite(saved_images).all()
        )

        result["bag_values_in_range"] = bool(
            saved_images.size > 0
            and saved_images.min() >= 0
            and saved_images.max() <= 1
        )

        if not result["bag_pixels_finite"]:
            errors.append("Non-finite saved bag pixels")

        if not result["bag_values_in_range"]:
            errors.append("Saved bag values outside [0,1]")

        # Pixel comparison only when arrays have matching shape.
        if saved_images.shape == reconstructed_images.shape:

            absolute_differences = np.abs(
                saved_images - reconstructed_images
            )

            per_slice_mae = []
            per_slice_rmse = []
            per_slice_max = []
            exact_count = 0

            for i in range(len(source_indices)):

                difference = absolute_differences[i]

                mae = float(np.mean(difference))
                rmse = float(
                    np.sqrt(np.mean(difference ** 2))
                )
                max_abs = float(np.max(difference))

                exact = bool(np.array_equal(
                    saved_images[i],
                    reconstructed_images[i]
                ))

                if exact:
                    exact_count += 1

                per_slice_mae.append(mae)
                per_slice_rmse.append(rmse)
                per_slice_max.append(max_abs)

                slice_rows.append({
                    "patient_id": patient_id,
                    "cohort": cohort,
                    "slice_order": i,
                    "source_slice_index": int(source_indices[i]),
                    "saved_slice_index": int(saved_indices[i])
                    if i < len(saved_indices) else None,
                    "mae": mae,
                    "rmse": rmse,
                    "maximum_absolute_difference": max_abs,
                    "exact_pixel_match": exact
                })

            result["images_compared"] = len(source_indices)
            result["exact_pixel_matches"] = exact_count

            result["mean_mae"] = float(
                np.mean(per_slice_mae)
            )

            result["median_mae"] = float(
                np.median(per_slice_mae)
            )

            result["maximum_mae"] = float(
                np.max(per_slice_mae)
            )

            result["maximum_rmse"] = float(
                np.max(per_slice_rmse)
            )

            result["maximum_absolute_difference"] = float(
                np.max(per_slice_max)
            )

            if exact_count != len(source_indices):
                errors.append("Pixel-level mismatch detected")

        else:
            errors.append(
                "Pixel comparison skipped because bag shape differs"
            )

        # Patient-level PASS requires all structural and pixel checks.
        all_checks = [
            result["bag_exists"],
            result["bag_patient_id_match"],
            result["bag_cohort_match"],
            result["bag_label_match"],
            result["slice_indices_exact_match"],
            result["bag_indices_unique"],
            result["bag_indices_strictly_increasing"],
            result["bag_indices_in_bounds"],
            result["bag_shape_valid"],
            result["bag_pixels_finite"],
            result["bag_values_in_range"],
            result["images_compared"] == result["source_slice_count"],
            result["exact_pixel_matches"] == result["source_slice_count"]
        ]

        result["status"] = (
            "PASS" if all(all_checks) else "REVIEW"
        )

    except Exception as exc:

        errors.append(
            f"{type(exc).__name__}: {str(exc)}"
        )

        result["status"] = "ERROR"

    result["errors"] = " | ".join(errors)

    return result, slice_rows


# ------------------------------------------------------------
# 10. MAIN AUDIT
# ------------------------------------------------------------

def main():

    start_time = time.time()

    print("=" * 78)
    print("STEP22E-E: COHORT-WIDE SAVED BAG TRACEABILITY AUDIT")
    print("=" * 78)

    print("Patients:", len(primary))
    print("CPTAC-PDA:", PRIMARY_COHORTS["CPTAC-PDA"])
    print("TCIA-Pancreas-CT:", PRIMARY_COHORTS["TCIA-Pancreas-CT"])
    print("Target size:", TARGET_SIZE)
    print("Output:", OUTPUT_DIR)

    patient_results = []
    slice_results = []

    for number, (_, row) in enumerate(
        primary.sort_values(
            ["cohort", "patient_id"]
        ).iterrows(),
        start=1
    ):

        patient_id = str(row["patient_id"])

        print(
            f"\n[{number:03d}/122] {patient_id} "
            f"| {row['cohort']}"
        )

        result, patient_slice_rows = audit_patient(row)

        patient_results.append(result)
        slice_results.extend(patient_slice_rows)

        print(
            f"Status: {result['status']} | "
            f"source slices={result['source_slice_count']} | "
            f"bag slices={result['bag_slice_count']} | "
            f"exact pixels={result['exact_pixel_matches']}/"
            f"{result['images_compared']}"
        )

        if result["errors"]:
            print("Issues:", result["errors"])

        # Save progress after every patient.
        pd.DataFrame(patient_results).to_csv(
            PATIENT_REPORT_PATH,
            index=False
        )

        pd.DataFrame(slice_results).to_csv(
            SLICE_REPORT_PATH,
            index=False
        )

    patient_df = pd.DataFrame(patient_results)
    slice_df = pd.DataFrame(slice_results)

    status_counts = (
        patient_df["status"].value_counts().to_dict()
    )

    cohort_summary = {}

    for cohort in PRIMARY_COHORTS:

        subset = patient_df[
            patient_df["cohort"] == cohort
        ]

        cohort_summary[cohort] = {
            "patients": int(len(subset)),
            "pass": int((subset["status"] == "PASS").sum()),
            "review": int((subset["status"] == "REVIEW").sum()),
            "error": int((subset["status"] == "ERROR").sum()),
            "source_slices": int(
                subset["source_slice_count"].sum()
            ),
            "bag_slices": int(
                subset["bag_slice_count"].sum()
            ),
            "images_compared": int(
                subset["images_compared"].sum()
            ),
            "exact_pixel_matches": int(
                subset["exact_pixel_matches"].sum()
            )
        }

    total_images = int(
        patient_df["images_compared"].sum()
    )

    total_exact = int(
        patient_df["exact_pixel_matches"].sum()
    )

    summary = {
        "step": "22E-E",
        "audit_type": "cohort_wide_saved_bag_source_traceability",
        "total_patients": int(len(patient_df)),
        "status_counts": status_counts,
        "cohort_summary": cohort_summary,
        "total_source_slices": int(
            patient_df["source_slice_count"].sum()
        ),
        "total_saved_bag_slices": int(
            patient_df["bag_slice_count"].sum()
        ),
        "total_images_compared": total_images,
        "total_exact_pixel_matches": total_exact,
        "overall_exact_pixel_match_fraction": (
            float(total_exact / total_images)
            if total_images else None
        ),
        "all_patients_pass": bool(
            len(patient_df) == 122
            and (patient_df["status"] == "PASS").all()
        ),
        "mean_patient_mae": (
            float(patient_df["mean_mae"].dropna().mean())
            if patient_df["mean_mae"].notna().any()
            else None
        ),
        "maximum_patient_mae": (
            float(patient_df["maximum_mae"].dropna().max())
            if patient_df["maximum_mae"].notna().any()
            else None
        ),
        "source_images_modified": False,
        "source_masks_modified": False,
        "saved_bags_modified": False,
        "checkpoints_modified": False,
        "training_performed": False,
        "elapsed_seconds": round(
            time.time() - start_time, 2
        )
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    report_lines = [
        "=" * 78,
        "STEP22E-E: COHORT-WIDE SAVED BAG TRACEABILITY REPORT",
        "=" * 78,
        "",
        f"Total patients: {summary['total_patients']}",
        f"Status counts: {status_counts}",
        f"Total source slices: {summary['total_source_slices']}",
        f"Total saved bag slices: {summary['total_saved_bag_slices']}",
        f"Images compared: {total_images}",
        f"Exact pixel matches: {total_exact}",
        f"All patients pass: {summary['all_patients_pass']}",
        "",
        "COHORT SUMMARY",
        json.dumps(cohort_summary, indent=4),
        "",
        "PATIENTS REQUIRING REVIEW OR ERROR"
    ]

    problem_rows = patient_df[
        patient_df["status"] != "PASS"
    ]

    if len(problem_rows) == 0:
        report_lines.append("None.")
    else:
        for _, item in problem_rows.iterrows():
            report_lines.append(
                f"{item['patient_id']} | {item['status']} | "
                f"{item['errors']}"
            )

    report_lines.extend([
        "",
        "INTEGRITY",
        "Source images modified: False",
        "Source masks modified: False",
        "Saved bags modified: False",
        "Checkpoints modified: False",
        "Training performed: False",
        "",
        f"Elapsed seconds: {summary['elapsed_seconds']}",
        "",
        "STEP22E-E AUDIT FINISHED."
    ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n" + "=" * 78)
    print("STEP22E-E FINAL SUMMARY")
    print("=" * 78)
    print(json.dumps(summary, indent=4))

    print("\nPatient CSV:", PATIENT_REPORT_PATH)
    print("Slice CSV:", SLICE_REPORT_PATH)
    print("Summary JSON:", SUMMARY_PATH)
    print("Report TXT:", REPORT_PATH)

    print("\nSTEP22E-E EXECUTION FINISHED.")


if __name__ == "__main__":
    main()
