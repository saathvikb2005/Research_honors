
# ============================================================
# STEP 22E-A
# VISUAL ANATOMICAL ALIGNMENT AND SLICE-SELECTION AUDIT
#
# Purpose:
#   Generate original-resolution CT + pancreas-mask overlays.
#   Create a patient-level visual review index.
#
# Read-only:
#   - Does not modify source CT or masks.
#   - Does not modify NPZ bags.
#   - Does not modify model checkpoints.
#   - Does not regenerate preprocessing outputs.
#
# Cohorts:
#   CPTAC-PDA       : NIfTI CT + NIfTI pancreas mask
#   TCIA-Pancreas-CT: DICOM CT + DICOM SEG
# ============================================================

from pathlib import Path
import json
import traceback
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
import matplotlib.pyplot as plt

from nibabel.processing import resample_from_to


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

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22e_a_visual_overlay_audit"
)

IMAGE_DIR = OUTPUT_DIR / "overlays"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_CSV = OUTPUT_DIR / "step22e_a_patient_visual_index.csv"
SUMMARY_JSON = OUTPUT_DIR / "step22e_a_summary.json"
REPORT_TXT = OUTPUT_DIR / "step22e_a_report.txt"


# ------------------------------------------------------------
# 2. SETTINGS
# ------------------------------------------------------------

PRIMARY_COHORTS = [
    "CPTAC-PDA",
    "TCIA-Pancreas-CT"
]

# Use first, middle and last mask-positive slices.
MASK_SLICE_FRACTIONS = [0.0, 0.5, 1.0]

# Include one additional overview slice at the median of
# the full CT volume.
INCLUDE_VOLUME_MIDDLE = True

# For visualisation only, display normalized CT values
# in grayscale. No data is written back.
FIGURE_DPI = 140

# A patient with fewer than this many mask-positive slices
# is flagged for visual review, not automatically rejected.
MIN_MASK_SLICES_FOR_REVIEW = 2

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------
# 3. HELPERS
# ------------------------------------------------------------

def safe_string(value):
    if value is None:
        return ""
    return str(value)


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def get_nifti_patient(row):
    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    if not ct_path.is_file():
        raise FileNotFoundError(f"NIfTI CT missing: {ct_path}")

    if not mask_path.is_file():
        raise FileNotFoundError(f"NIfTI mask missing: {mask_path}")

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    # Reproduce the established Step 6 NIfTI orientation path.
    ct_ras = nib.as_closest_canonical(ct_img)

    mask_aligned = resample_from_to(
        mask_img,
        (ct_ras.shape, ct_ras.affine),
        order=0
    )

    ct_xyz = ct_ras.get_fdata(dtype=np.float32)
    mask_xyz = mask_aligned.get_fdata(dtype=np.float32)

    if ct_xyz.ndim != 3 or mask_xyz.ndim != 3:
        raise ValueError("Expected 3D NIfTI CT and mask.")

    # Match Step 6 axial array convention: Z, Y, X.
    ct_zyx = np.transpose(ct_xyz, (2, 1, 0))
    mask_zyx = np.transpose(mask_xyz, (2, 1, 0))

    mask_zyx = (mask_zyx > 0).astype(np.uint8)

    if ct_zyx.shape != mask_zyx.shape:
        raise ValueError(
            f"Final CT/mask shape mismatch: "
            f"{ct_zyx.shape} vs {mask_zyx.shape}"
        )

    if not np.isfinite(ct_zyx).all():
        raise ValueError("Non-finite CT values found.")

    if int(mask_zyx.sum()) == 0:
        raise ValueError("Pancreas mask is empty after alignment.")

    # Effective voxel spacing in the transposed Z,Y,X array.
    zooms_xyz = nib.affines.voxel_sizes(ct_ras.affine)
    spacing_zyx = [
        float(zooms_xyz[2]),
        float(zooms_xyz[1]),
        float(zooms_xyz[0])
    ]

    return {
        "ct": ct_zyx,
        "mask": mask_zyx,
        "spacing_zyx_mm": spacing_zyx,
        "original_ct_orientation": "".join(
            nib.aff2axcodes(ct_img.affine)
        ),
        "original_mask_orientation": "".join(
            nib.aff2axcodes(mask_img.affine)
        ),
        "final_ct_orientation": "".join(
            nib.aff2axcodes(ct_ras.affine)
        ),
        "ct_path": str(ct_path),
        "mask_path": str(mask_path),
        "ct_shape": list(ct_zyx.shape),
        "mask_voxels": int(mask_zyx.sum())
    }


def get_first_sequence_item(container, name):
    sequence = getattr(container, name, None)
    if sequence and len(sequence) > 0:
        return sequence[0]
    return None


def get_seg_references(frame_group):
    refs = []

    for derivation in getattr(
        frame_group, "DerivationImageSequence", []
    ):
        for source in getattr(
            derivation, "SourceImageSequence", []
        ):
            uid = getattr(source, "ReferencedSOPInstanceUID", None)
            if uid:
                refs.append(str(uid))

    # Fallback used by the existing TCIA loader.
    if not refs:
        for source in getattr(frame_group, "SourceImageSequence", []):
            uid = getattr(source, "ReferencedSOPInstanceUID", None)
            if uid:
                refs.append(str(uid))

    return list(dict.fromkeys(refs))


def get_tcia_patient(row, mapping_row):
    ct_directory = Path(str(row["dicom_directory"]))
    seg_path = Path(str(row["pancreas_mask_path"]))

    if not ct_directory.is_dir():
        raise FileNotFoundError(f"DICOM CT directory missing: {ct_directory}")

    if not seg_path.is_file():
        raise FileNotFoundError(f"DICOM SEG missing: {seg_path}")

    # Read original CT slices and index by SOP Instance UID.
    ct_by_uid = {}

    for path in ct_directory.rglob("*"):
        if not path.is_file():
            continue

        try:
            ds = pydicom.dcmread(str(path), force=True)

            if str(getattr(ds, "Modality", "")) != "CT":
                continue

            if not hasattr(ds, "PixelData"):
                continue

            uid = str(getattr(ds, "SOPInstanceUID", ""))
            if not uid:
                continue

            if uid in ct_by_uid:
                raise ValueError(f"Duplicate CT SOP UID: {uid}")

            ct_by_uid[uid] = {
                "dataset": ds,
                "path": str(path)
            }

        except Exception:
            continue

    if not ct_by_uid:
        raise RuntimeError("No readable CT DICOM slices found.")

    # Choose the same series recorded by the mapping audit.
    expected_series = str(mapping_row["ct_series_uid"])

    series_matches = {
        uid: item for uid, item in ct_by_uid.items()
        if str(getattr(item["dataset"], "SeriesInstanceUID", ""))
        == expected_series
    }

    if not series_matches:
        raise RuntimeError(
            "No CT slices found for mapped CT SeriesInstanceUID."
        )

    ct_by_uid = series_matches

    # Establish slice order using DICOM physical coordinates.
    first_ds = next(iter(ct_by_uid.values()))["dataset"]

    iop = np.asarray(
        first_ds.ImageOrientationPatient, dtype=np.float64
    )
    row_direction = iop[:3]
    column_direction = iop[3:]
    normal = np.cross(row_direction, column_direction)
    normal /= np.linalg.norm(normal)

    ordered = []

    for uid, item in ct_by_uid.items():
        ds = item["dataset"]

        if not hasattr(ds, "ImagePositionPatient"):
            raise RuntimeError("CT slice lacks ImagePositionPatient.")

        position = np.asarray(
            ds.ImagePositionPatient, dtype=np.float64
        )

        location = float(np.dot(position, normal))
        ordered.append((location, uid, item))

    ordered.sort(key=lambda x: x[0])

    volume_slices = []
    uid_to_index = {}

    reference_rows = int(first_ds.Rows)
    reference_cols = int(first_ds.Columns)
    reference_spacing = np.asarray(
        first_ds.PixelSpacing, dtype=float
    )

    for index, (_, uid, item) in enumerate(ordered):
        ds = item["dataset"]

        if int(ds.Rows) != reference_rows:
            raise ValueError("Inconsistent CT rows.")

        if int(ds.Columns) != reference_cols:
            raise ValueError("Inconsistent CT columns.")

        if not np.allclose(
            np.asarray(ds.PixelSpacing, dtype=float),
            reference_spacing,
            atol=1e-4,
            rtol=0
        ):
            raise ValueError("Inconsistent CT pixel spacing.")

        pixels = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        pixels = pixels * slope + intercept

        volume_slices.append(pixels)
        uid_to_index[uid] = index

    ct = np.stack(volume_slices, axis=0)

    # Load SEG pixels and frame metadata.
    seg = pydicom.dcmread(str(seg_path), force=True)

    if str(getattr(seg, "Modality", "")) != "SEG":
        raise ValueError("Mask file is not DICOM SEG.")

    segment_items = getattr(seg, "SegmentSequence", [])
    pancreas_numbers = [
        int(item.SegmentNumber)
        for item in segment_items
        if "pancreas" in str(
            getattr(item, "SegmentLabel", "")
        ).lower()
    ]

    if len(pancreas_numbers) != 1:
        raise ValueError(
            f"Pancreas segment not uniquely identified: "
            f"{pancreas_numbers}"
        )

    pancreas_number = pancreas_numbers[0]

    seg_pixels = seg.pixel_array
    if seg_pixels.ndim == 2:
        seg_pixels = seg_pixels[np.newaxis, :, :]

    frame_groups = getattr(
        seg, "PerFrameFunctionalGroupsSequence", []
    )

    if len(frame_groups) != seg_pixels.shape[0]:
        raise ValueError("SEG frame count and metadata count differ.")

    depth, rows, cols = ct.shape
    mask = np.zeros((depth, rows, cols), dtype=np.uint8)

    mapped_frames = 0
    unmapped_frames = 0
    duplicate_target_slices = 0

    for frame_index, frame_group in enumerate(frame_groups):
        segment_id = get_first_sequence_item(
            frame_group, "SegmentIdentificationSequence"
        )

        if segment_id is None:
            continue

        frame_segment_number = int(
            getattr(segment_id, "ReferencedSegmentNumber", -1)
        )

        if frame_segment_number != pancreas_number:
            continue

        references = get_seg_references(frame_group)
        matched_uids = [uid for uid in references if uid in uid_to_index]

        if len(matched_uids) != 1:
            unmapped_frames += 1
            continue

        target_index = uid_to_index[matched_uids[0]]
        frame = np.asarray(seg_pixels[frame_index])

        if frame.shape != (rows, cols):
            raise ValueError(
                f"SEG frame dimension mismatch: {frame.shape}"
            )

        if np.any(mask[target_index]):
            duplicate_target_slices += 1

        mask[target_index] = np.maximum(
            mask[target_index],
            (frame > 0).astype(np.uint8)
        )

        mapped_frames += 1

    if int(mask.sum()) == 0:
        raise RuntimeError("No pancreas SEG foreground mapped to CT.")

    # Slice spacing measured from ordered physical positions.
    locations = np.asarray([x[0] for x in ordered], dtype=float)
    z_spacing = (
        float(np.median(np.diff(locations)))
        if len(locations) > 1 else float("nan")
    )

    return {
        "ct": ct,
        "mask": mask,
        "spacing_zyx_mm": [
            z_spacing,
            float(reference_spacing[0]),
            float(reference_spacing[1])
        ],
        "ct_path": str(ct_directory),
        "mask_path": str(seg_path),
        "ct_shape": list(ct.shape),
        "mask_voxels": int(mask.sum()),
        "ct_slice_count": int(depth),
        "seg_frame_count": int(len(frame_groups)),
        "mapped_pancreas_frames": int(mapped_frames),
        "unmapped_pancreas_frames": int(unmapped_frames),
        "duplicate_target_slices": int(duplicate_target_slices)
    }


def choose_slices(mask):
    occupied = np.flatnonzero(
        np.any(mask > 0, axis=(1, 2))
    )

    if len(occupied) == 0:
        raise ValueError("No mask-positive axial slices.")

    chosen = {
        "mask_first": int(occupied[0]),
        "mask_middle": int(occupied[len(occupied) // 2]),
        "mask_last": int(occupied[-1])
    }

    return occupied, chosen


def render_overlay(
    ct_slice,
    mask_slice,
    patient_id,
    cohort,
    slice_index,
    output_path,
    title_note
):
    fig, ax = plt.subplots(figsize=(7, 7))

    # CT is displayed in grayscale.
    ax.imshow(
        ct_slice,
        cmap="gray",
        interpolation="nearest"
    )

    # Transparent pancreas-mask overlay.
    overlay = np.ma.masked_where(
        mask_slice == 0,
        mask_slice
    )

    ax.imshow(
        overlay,
        cmap="autumn",
        alpha=0.42,
        interpolation="nearest",
        vmin=0,
        vmax=1
    )

    foreground = int(np.count_nonzero(mask_slice))

    ax.set_title(
        f"{patient_id} | {cohort}\n"
        f"{title_note} | axial index={slice_index} | "
        f"mask pixels={foreground}"
    )

    ax.axis("off")
    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    plt.close(fig)


# ------------------------------------------------------------
# 4. LOAD MANIFEST AND TCIA MAPPING
# ------------------------------------------------------------

print("=" * 78)
print("STEP 22E-A: VISUAL ANATOMICAL OVERLAY AUDIT")
print("=" * 78)

if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(MANIFEST_PATH)

manifest = pd.read_csv(MANIFEST_PATH)

primary = manifest[
    manifest["cohort"].isin(PRIMARY_COHORTS)
].copy()

primary["patient_id"] = primary["patient_id"].astype(str)

if primary["patient_id"].duplicated().any():
    raise RuntimeError("Duplicate patient IDs in primary manifest.")

if len(primary) != 122:
    raise RuntimeError(
        f"Expected 122 primary patients, found {len(primary)}"
    )

mapping = pd.read_csv(MAPPING_PATH)
mapping["patient_id"] = mapping["patient_id"].astype(str)

mapping_lookup = {
    row["patient_id"]: row
    for _, row in mapping.iterrows()
}


# ------------------------------------------------------------
# 5. PATIENT AUDIT
# ------------------------------------------------------------

records = []

for number, (_, row) in enumerate(primary.iterrows(), start=1):
    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])

    patient_dir = IMAGE_DIR / patient_id
    patient_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": json_safe(row.get("label", None)),
        "status": "ERROR",
        "error": "",
        "ct_shape": "",
        "mask_voxels": 0,
        "mask_positive_slices": 0,
        "first_mask_slice": None,
        "middle_mask_slice": None,
        "last_mask_slice": None,
        "volume_middle_slice": None,
        "spacing_z_mm": None,
        "spacing_y_mm": None,
        "spacing_x_mm": None,
        "overlay_first": "",
        "overlay_middle": "",
        "overlay_last": "",
        "overlay_volume_middle": "",
        "visual_review_required": True,
        "source_files_modified": False
    }

    try:
        print(
            f"\n[{number:03d}/122] "
            f"{patient_id} | {cohort}"
        )

        if cohort == "CPTAC-PDA":
            loaded = get_nifti_patient(row)

        elif cohort == "TCIA-Pancreas-CT":
            mapping_row = mapping_lookup.get(patient_id)

            if mapping_row is None:
                raise RuntimeError(
                    "Patient missing from TCIA mapping audit."
                )

            loaded = get_tcia_patient(row, mapping_row)

        else:
            raise ValueError(f"Unexpected cohort: {cohort}")

        ct = loaded["ct"]
        mask = loaded["mask"]

        occupied, chosen = choose_slices(mask)

        depth = int(ct.shape[0])
        volume_middle = depth // 2

        spacing = loaded["spacing_zyx_mm"]

        record.update({
            "ct_shape": str(list(ct.shape)),
            "mask_voxels": int(mask.sum()),
            "mask_positive_slices": int(len(occupied)),
            "first_mask_slice": chosen["mask_first"],
            "middle_mask_slice": chosen["mask_middle"],
            "last_mask_slice": chosen["mask_last"],
            "volume_middle_slice": volume_middle,
            "spacing_z_mm": float(spacing[0]),
            "spacing_y_mm": float(spacing[1]),
            "spacing_x_mm": float(spacing[2])
        })

        # Generate first, middle and last mask-positive overlays.
        for key, idx in chosen.items():
            filename = f"{key}_slice_{idx:04d}.png"
            output_path = patient_dir / filename

            render_overlay(
                ct_slice=ct[idx],
                mask_slice=mask[idx],
                patient_id=patient_id,
                cohort=cohort,
                slice_index=idx,
                output_path=output_path,
                title_note=key
            )

            record[f"overlay_{key.replace('mask_', '')}"] = str(
                output_path
            )

        # Generate the whole-volume middle slice for context.
        if INCLUDE_VOLUME_MIDDLE:
            idx = volume_middle
            output_path = (
                patient_dir / f"volume_middle_slice_{idx:04d}.png"
            )

            render_overlay(
                ct_slice=ct[idx],
                mask_slice=mask[idx],
                patient_id=patient_id,
                cohort=cohort,
                slice_index=idx,
                output_path=output_path,
                title_note="volume_middle"
            )

            record["overlay_volume_middle"] = str(output_path)

        record["visual_review_required"] = bool(
            len(occupied) < MIN_MASK_SLICES_FOR_REVIEW
            or loaded.get("unmapped_pancreas_frames", 0) > 0
        )

        record["status"] = "GENERATED"

        # Additional source-specific metadata.
        for key in [
            "original_ct_orientation",
            "original_mask_orientation",
            "final_ct_orientation",
            "ct_slice_count",
            "seg_frame_count",
            "mapped_pancreas_frames",
            "unmapped_pancreas_frames",
            "duplicate_target_slices"
        ]:
            if key in loaded:
                record[key] = json_safe(loaded[key])

        print(
            f"  CT shape: {ct.shape} | "
            f"mask slices: {len(occupied)} | "
            f"mask voxels: {int(mask.sum())}"
        )

    except Exception as exc:
        record["status"] = "ERROR"
        record["error"] = str(exc)
        record["traceback"] = traceback.format_exc()

        print("  ERROR:", exc)

    records.append(record)


# ------------------------------------------------------------
# 6. SAVE PATIENT INDEX
# ------------------------------------------------------------

report = pd.DataFrame(records)
report.to_csv(PATIENT_CSV, index=False)

status_counts = report["status"].value_counts().to_dict()

summary = {
    "step": "22E-A",
    "purpose": "Visual CT-pancreas-mask overlay generation",
    "patients_expected": 122,
    "patients_processed": int(len(report)),
    "status_counts": status_counts,
    "cohort_counts": report["cohort"].value_counts().to_dict(),
    "generated_patients": int(
        (report["status"] == "GENERATED").sum()
    ),
    "error_patients": int(
        (report["status"] == "ERROR").sum()
    ),
    "visual_review_required": int(
        report["visual_review_required"].fillna(True).sum()
    ),
    "total_mask_positive_slices": int(
        report["mask_positive_slices"].fillna(0).sum()
    ),
    "total_mask_voxels": int(
        report["mask_voxels"].fillna(0).sum()
    ),
    "source_ct_modified": False,
    "source_masks_modified": False,
    "npz_bags_modified": False,
    "model_checkpoints_modified": False,
    "clinical_anatomical_correctness_established": False,
    "visual_human_review_required": True,
    "patient_index": str(PATIENT_CSV),
    "overlay_directory": str(IMAGE_DIR)
}

with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, default=json_safe)

with open(REPORT_TXT, "w", encoding="utf-8") as f:
    f.write("STEP 22E-A VISUAL ANATOMICAL OVERLAY AUDIT\n")
    f.write("=" * 72 + "\n")
    f.write(json.dumps(summary, indent=4, default=json_safe))
    f.write("\n\nPATIENT RESULTS\n")
    f.write("=" * 72 + "\n")

    for _, item in report.iterrows():
        f.write(
            f"{item['patient_id']} | {item['cohort']} | "
            f"{item['status']} | "
            f"mask_slices={item['mask_positive_slices']} | "
            f"review={item['visual_review_required']}\n"
        )

print("\n" + "=" * 78)
print("STEP 22E-A COMPLETED")
print("=" * 78)
print(json.dumps(summary, indent=4, default=json_safe))
print("\nPatient index:", PATIENT_CSV)
print("Summary:", SUMMARY_JSON)
print("Report:", REPORT_TXT)
print("Overlays:", IMAGE_DIR)
print("\nNo source data, bags or checkpoints were modified.")
