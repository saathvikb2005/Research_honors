
# ============================================================
# 04_build_patient_volume_loader.py
# ============================================================
# Patient-level CT volume loader for:
#   1. CPTAC-PDA (NIfTI)
#   2. MSD (NIfTI)
#   3. TCIA-Pancreas-CT (DICOM + DICOM SEG)
#
# Smoke test: one patient from each cohort.
#
# Important:
# - No tumour masks are loaded.
# - Original source files are never modified.
# - Pancreas masks are used only for research ROI localization.
# - CT and pancreas masks are aligned in the same voxel grid.
# ============================================================

from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom

from nibabel.processing import resample_from_to


# ------------------------------------------------------------
# 1. PATHS AND CONFIGURATION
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

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step04_volume_loader"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)


# ------------------------------------------------------------
# 2. LOAD FROZEN CONFIGURATION
# ------------------------------------------------------------

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

LOWER_BOUND = float(CONFIG["intensity"]["lower_bound"])
UPPER_BOUND = float(CONFIG["intensity"]["upper_bound"])

TARGET_SIZE = tuple(
    CONFIG["geometry"]["target_in_plane_size"]
)

print("=" * 70)
print("PATIENT VOLUME LOADER")
print("=" * 70)

print("Intensity clipping:", LOWER_BOUND, "to", UPPER_BOUND)
print("Target in-plane size:", TARGET_SIZE)


# ------------------------------------------------------------
# 3. LOAD MANIFEST AND TCIA MAPPING
# ------------------------------------------------------------

manifest = pd.read_csv(MANIFEST_PATH)
mapping = pd.read_csv(MAPPING_PATH)

mapping_lookup = {
    str(row["patient_id"]): row
    for _, row in mapping.iterrows()
}

print("\nManifest patients:", len(manifest))
print("TCIA mapping records:", len(mapping))


# ------------------------------------------------------------
# 4. COMMON INTENSITY PREPROCESSING
# ------------------------------------------------------------

def normalize_ct(volume):
    """
    Apply the frozen intensity configuration.

    Input:
        3D CT volume

    Output:
        float32 volume in [0, 1]

    Note:
        This does not assume NIfTI values are calibrated HU.
    """

    volume = np.asarray(volume, dtype=np.float32)

    volume = np.nan_to_num(
        volume,
        nan=LOWER_BOUND,
        posinf=UPPER_BOUND,
        neginf=LOWER_BOUND
    )

    volume = np.clip(
        volume,
        LOWER_BOUND,
        UPPER_BOUND
    )

    volume = (
        volume - LOWER_BOUND
    ) / (
        UPPER_BOUND - LOWER_BOUND
    )

    return volume.astype(np.float32)


# ------------------------------------------------------------
# 5. NIFTI LOADER: CPTAC AND MSD
# ------------------------------------------------------------

def load_nifti_patient(row):

    patient_id = str(row["patient_id"])

    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    if not ct_path.is_file():
        raise FileNotFoundError(
            f"CT file missing: {ct_path}"
        )

    if not mask_path.is_file():
        raise FileNotFoundError(
            f"Pancreas mask missing: {mask_path}"
        )

    # Load source NIfTI files.
    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    # Reorient CT to closest RAS orientation.
    ct_ras = nib.as_closest_canonical(ct_img)

    # Resample pancreas mask directly onto the CT grid.
    # Nearest-neighbour interpolation preserves mask labels.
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

    mask = (mask > 0).astype(np.uint8)

    # Apply the frozen intensity transformation.
    ct = normalize_ct(ct)

    if ct.shape != mask.shape:
        raise RuntimeError(
            f"{patient_id}: CT and mask shape mismatch "
            f"{ct.shape} vs {mask.shape}"
        )

    if not np.isfinite(ct).all():
        raise RuntimeError(
            f"{patient_id}: Non-finite CT values"
        )

    if mask.sum() == 0:
        raise RuntimeError(
            f"{patient_id}: Empty pancreas mask"
        )

    return {
        "patient_id": patient_id,
        "cohort": str(row["cohort"]),
        "label": int(row["label"]),
        "ct": ct,
        "pancreas_mask": mask,
        "affine": ct_ras.affine,
        "spacing": nib.affines.voxel_sizes(
            ct_ras.affine
        ),
        "source_format": "NIFTI"
    }


# ------------------------------------------------------------
# 6. DICOM CT SERIES RECONSTRUCTION
# ------------------------------------------------------------

def read_dicom_ct_series(directory):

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
                hasattr(ds, "PixelData")
                and getattr(ds, "Modality", "") == "CT"
            ):
                datasets.append(ds)

        except Exception:
            continue

    if not datasets:
        raise RuntimeError(
            f"No readable CT DICOM files in {directory}"
        )

    # Verify common series.
    series_uids = {
        str(ds.SeriesInstanceUID)
        for ds in datasets
        if hasattr(ds, "SeriesInstanceUID")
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

    slice_normal = np.cross(
        row_direction,
        column_direction
    )

    slice_normal /= np.linalg.norm(slice_normal)

    # Sort by physical position, not filename or InstanceNumber.
    positioned = []

    for ds in datasets:

        if not hasattr(ds, "ImagePositionPatient"):
            raise RuntimeError(
                "CT slice lacks ImagePositionPatient"
            )

        position = np.asarray(
            ds.ImagePositionPatient,
            dtype=np.float64
        )

        location = float(
            np.dot(position, slice_normal)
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
                "Irregular CT slice spacing detected. "
                "Explicit resampling is required."
            )

    # Confirm consistent in-plane geometry.
    rows = int(reference.Rows)
    cols = int(reference.Columns)

    pixel_spacing = np.asarray(
        reference.PixelSpacing,
        dtype=np.float64
    )

    for _, ds in positioned:

        if (
            int(ds.Rows) != rows
            or int(ds.Columns) != cols
        ):
            raise RuntimeError(
                "Inconsistent CT slice dimensions"
            )

        if not np.allclose(
            np.asarray(ds.ImageOrientationPatient, dtype=float),
            orientation,
            atol=1e-4
        ):
            raise RuntimeError(
                "Inconsistent CT slice orientation"
            )

        if not np.allclose(
            np.asarray(ds.PixelSpacing, dtype=float),
            pixel_spacing,
            atol=1e-4
        ):
            raise RuntimeError(
                "Inconsistent CT pixel spacing"
            )

    # Reconstruct volume in z,y,x array order.
    slices = []
    sop_to_index = {}

    for index, (_, ds) in enumerate(positioned):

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

        if sop_uid in sop_to_index:
            raise RuntimeError(
                f"Duplicate CT SOP UID: {sop_uid}"
            )

        sop_to_index[sop_uid] = index

    volume = np.stack(
        slices,
        axis=0
    )

    return {
        "volume": volume,
        "datasets": [item[1] for item in positioned],
        "sop_to_index": sop_to_index,
        "locations": locations,
        "orientation": orientation,
        "pixel_spacing": pixel_spacing,
        "slice_normal": slice_normal
    }


# ------------------------------------------------------------
# 7. DICOM SEG FRAME REFERENCES
# ------------------------------------------------------------

def get_frame_referenced_sop_uids(frame_group):

    referenced = []

    # Standard SEG derivation/source references.
    derivation_sequences = getattr(
        frame_group,
        "DerivationImageSequence",
        []
    )

    for derivation in derivation_sequences:

        source_sequences = getattr(
            derivation,
            "SourceImageSequence",
            []
        )

        for source in source_sequences:

            if hasattr(source, "ReferencedSOPInstanceUID"):

                referenced.append(
                    str(source.ReferencedSOPInstanceUID)
                )

    # Fallback for alternate source-image reference placement.
    if not referenced:

        source_sequences = getattr(
            frame_group,
            "SourceImageSequence",
            []
        )

        for source in source_sequences:

            if hasattr(source, "ReferencedSOPInstanceUID"):

                referenced.append(
                    str(source.ReferencedSOPInstanceUID)
                )

    return list(dict.fromkeys(referenced))


# ------------------------------------------------------------
# 8. DICOM SEG PANCREAS MASK DECODING
# ------------------------------------------------------------

def load_tcia_pancreas_seg(
    seg_path,
    ct_information
):

    seg_path = Path(str(seg_path))

    if not seg_path.is_file():
        raise FileNotFoundError(
            f"SEG file missing: {seg_path}"
        )

    seg = pydicom.dcmread(str(seg_path))

    if str(getattr(seg, "Modality", "")) != "SEG":
        raise RuntimeError(
            "Provided annotation is not a DICOM SEG"
        )

    ct_volume = ct_information["volume"]

    depth, rows, cols = ct_volume.shape

    # Identify pancreas segment from segment metadata.
    segment_info = []

    for item in getattr(seg, "SegmentSequence", []):

        segment_info.append({
            "number": int(item.SegmentNumber),
            "label": str(
                getattr(item, "SegmentLabel", "")
            )
        })

    print("\nSEG segment metadata:")

    for item in segment_info:
        print(
            "Segment:",
            item["number"],
            "| Label:",
            item["label"]
        )

    pancreas_segments = [
        item["number"]
        for item in segment_info
        if "pancreas" in item["label"].lower()
    ]

    if len(pancreas_segments) != 1:
        raise RuntimeError(
            "Could not uniquely identify pancreas segment. "
            f"Candidates: {pancreas_segments}"
        )

    pancreas_segment_number = pancreas_segments[0]

    pixels = seg.pixel_array

    if pixels.ndim == 2:
        pixels = pixels[np.newaxis, :, :]

    if pixels.ndim != 3:
        raise RuntimeError(
            f"Unexpected SEG pixel dimensions: {pixels.shape}"
        )

    frame_groups = getattr(
        seg,
        "PerFrameFunctionalGroupsSequence",
        []
    )

    if len(frame_groups) != pixels.shape[0]:
        raise RuntimeError(
            "SEG frame metadata count does not match "
            "decoded pixel frame count"
        )

    pancreas_mask = np.zeros(
        (depth, rows, cols),
        dtype=np.uint8
    )

    matched_frames = 0

    for frame_index, frame_group in enumerate(frame_groups):

        # Determine the segment number represented by this frame.
        segment_identification = getattr(
            frame_group,
            "SegmentIdentificationSequence",
            []
        )

        if not segment_identification:
            raise RuntimeError(
                f"Missing segment identification for frame {frame_index}"
            )

        frame_segment_number = int(
            segment_identification[0].ReferencedSegmentNumber
        )

        if frame_segment_number != pancreas_segment_number:
            continue

        referenced_uids = get_frame_referenced_sop_uids(
            frame_group
        )

        if len(referenced_uids) != 1:
            raise RuntimeError(
                f"Frame {frame_index}: expected exactly one "
                f"referenced CT SOP UID, got {len(referenced_uids)}"
            )

        sop_uid = referenced_uids[0]

        if sop_uid not in ct_information["sop_to_index"]:
            raise RuntimeError(
                f"SEG references unknown CT SOP UID: {sop_uid}"
            )

        ct_index = ct_information["sop_to_index"][sop_uid]

        frame = pixels[frame_index]

        if frame.shape != (rows, cols):
            raise RuntimeError(
                f"SEG frame geometry mismatch: {frame.shape} "
                f"versus {(rows, cols)}"
            )

        pancreas_mask[ct_index] = np.maximum(
            pancreas_mask[ct_index],
            (frame > 0).astype(np.uint8)
        )

        matched_frames += 1

    if matched_frames == 0:
        raise RuntimeError(
            "No pancreas SEG frames matched the CT series"
        )

    if pancreas_mask.sum() == 0:
        raise RuntimeError(
            "Decoded pancreas mask is empty"
        )

    return pancreas_mask, matched_frames


# ------------------------------------------------------------
# 9. TCIA PATIENT LOADER
# ------------------------------------------------------------

def load_tcia_patient(row):

    patient_id = str(row["patient_id"])

    mapping_row = mapping_lookup.get(patient_id)

    if mapping_row is None:
        raise RuntimeError(
            f"No validated mapping record for {patient_id}"
        )

    if str(mapping_row["status"]) != "PASS":
        raise RuntimeError(
            f"TCIA mapping is not PASS for {patient_id}"
        )

    ct_information = read_dicom_ct_series(
        row["dicom_directory"]
    )

    ct = ct_information["volume"]

    pancreas_mask, matched_frames = load_tcia_pancreas_seg(
        row["pancreas_mask_path"],
        ct_information
    )

    # Confirm CT and SEG array geometry.
    if ct.shape != pancreas_mask.shape:
        raise RuntimeError(
            f"{patient_id}: CT/SEG shape mismatch "
            f"{ct.shape} vs {pancreas_mask.shape}"
        )

    ct = normalize_ct(ct)

    if not np.isfinite(ct).all():
        raise RuntimeError(
            f"{patient_id}: Non-finite CT values"
        )

    return {
        "patient_id": patient_id,
        "cohort": str(row["cohort"]),
        "label": int(row["label"]),
        "ct": ct,
        "pancreas_mask": pancreas_mask,
        "affine": None,
        "spacing": None,
        "source_format": "DICOM",
        "matched_seg_frames": matched_frames,
        "ct_slice_count": int(ct.shape[0])
    }


# ------------------------------------------------------------
# 10. PATIENT LOADER ROUTER
# ------------------------------------------------------------

def load_patient(row):

    cohort = str(row["cohort"])

    if cohort in ["CPTAC-PDA", "MSD"]:

        return load_nifti_patient(row)

    elif cohort == "TCIA-Pancreas-CT":

        return load_tcia_patient(row)

    else:

        raise ValueError(
            f"Unsupported cohort: {cohort}"
        )


# ------------------------------------------------------------
# 11. SELECT ONE PATIENT PER COHORT
# ------------------------------------------------------------

TEST_COHORTS = [
    "CPTAC-PDA",
    "MSD",
    "TCIA-Pancreas-CT"
]

results = []

print("\n" + "=" * 70)
print("STARTING THREE-COHORT SMOKE TEST")
print("=" * 70)

for cohort in TEST_COHORTS:

    print("\n" + "-" * 60)
    print("Loading cohort:", cohort)
    print("-" * 60)

    cohort_rows = manifest[
        manifest["cohort"] == cohort
    ]

    if cohort_rows.empty:
        raise RuntimeError(
            f"No patients found for {cohort}"
        )

    row = cohort_rows.iloc[0]

    try:

        patient = load_patient(row)

        ct = patient["ct"]
        mask = patient["pancreas_mask"]

        print("\nPatient:", patient["patient_id"])
        print("Label:", patient["label"])
        print("Source:", patient["source_format"])

        print("CT shape:", ct.shape)
        print("Mask shape:", mask.shape)

        print(
            "CT min/max:",
            float(ct.min()),
            float(ct.max())
        )

        print(
            "Mask values:",
            np.unique(mask).tolist()
        )

        print(
            "Pancreas voxels:",
            int(mask.sum())
        )

        print(
            "Pancreas occupancy:",
            round(
                100.0 * mask.sum() / mask.size,
                4
            ),
            "%"
        )

        if patient.get("spacing") is not None:
            print(
                "Voxel spacing:",
                patient["spacing"]
            )

        if "matched_seg_frames" in patient:

            print(
                "Matched SEG frames:",
                patient["matched_seg_frames"]
            )

            print(
                "CT slices:",
                patient["ct_slice_count"]
            )

        # Save a separate compressed smoke-test output.
        # Array order is retained as returned by the loader.
        output_file = (
            OUTPUT_DIR
            / f"{patient['patient_id']}_smoke_test.npz"
        )

        np.savez_compressed(
            output_file,
            ct=ct.astype(np.float32),
            pancreas_mask=mask.astype(np.uint8),
            label=np.int64(patient["label"]),
            patient_id=np.asarray(patient["patient_id"]),
            cohort=np.asarray(patient["cohort"])
        )

        print("Saved:", output_file)

        results.append({
            "patient_id": patient["patient_id"],
            "cohort": cohort,
            "label": patient["label"],
            "ct_shape": str(ct.shape),
            "mask_shape": str(mask.shape),
            "pancreas_voxels": int(mask.sum()),
            "status": "PASS"
        })

    except Exception as error:

        print("\nFAILED:", cohort)
        print("Error:", str(error))
        traceback.print_exc()

        results.append({
            "patient_id": str(row["patient_id"]),
            "cohort": cohort,
            "label": int(row["label"]),
            "ct_shape": None,
            "mask_shape": None,
            "pancreas_voxels": 0,
            "status": "FAIL",
            "error": str(error)
        })


# ------------------------------------------------------------
# 12. SAVE SMOKE TEST REPORT
# ------------------------------------------------------------

report = pd.DataFrame(results)

report_path = OUTPUT_DIR / "step04_smoke_test_report.csv"

report.to_csv(
    report_path,
    index=False
)

print("\n" + "=" * 70)
print("SMOKE TEST SUMMARY")
print("=" * 70)

print(report.to_string(index=False))

print("\nReport saved:", report_path)

passed = int(
    (report["status"] == "PASS").sum()
)

failed = int(
    (report["status"] == "FAIL").sum()
)

print("\nPassed:", passed)
print("Failed:", failed)

if failed == 0:

    print("\nTHREE-COHORT LOADER SMOKE TEST: PASS")

else:

    print("\nTHREE-COHORT LOADER SMOKE TEST: NEEDS FIXING")

print("\nNo source CT or mask files were modified.")
