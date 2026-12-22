
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt

# ============================================================
# PATHS
# ============================================================

CT_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-1 website\pancreas_ct"
)

SEG_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\TCIA_Pancreas_SEG"
    r"\Extracted\Pancreas-CT-SEG"
)

MATCH_CSV = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
    r"\tcia_ct_seg_series_matching_report.csv"
)

OUTPUT_DIR = MATCH_CSV.parent / "mask_content_audit"
OVERLAY_DIR = OUTPUT_DIR / "visual_overlays"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CONFIGURATION
# ============================================================

NUMBER_OF_OVERLAYS = 6
RANDOM_SEED = 42

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_referenced_sop(frame):
    """Extract the source CT SOP Instance UID from one SEG frame."""

    found = set()

    for derivation in getattr(
        frame, "DerivationImageSequence", []
    ):
        for source in getattr(
            derivation, "SourceImageSequence", []
        ):
            uid = getattr(
                source, "ReferencedSOPInstanceUID", None
            )
            if uid:
                found.add(str(uid))

    if len(found) == 1:
        return next(iter(found))

    return None


def get_segment_number(frame):
    """Get the segment number assigned to a SEG frame."""

    sequence = getattr(
        frame, "SegmentIdentificationSequence", []
    )

    if not sequence:
        return None

    return int(sequence[0].ReferencedSegmentNumber)


def decode_ct(ds):
    """Decode CT image and apply rescale parameters."""

    pixels = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    return pixels * slope + intercept


def get_windowed_ct(ct, ds):
    """Use DICOM window parameters when available."""

    center = getattr(ds, "WindowCenter", None)
    width = getattr(ds, "WindowWidth", None)

    if center is not None and width is not None:
        center = float(center[0] if hasattr(center, "__len__") else center)
        width = float(width[0] if hasattr(width, "__len__") else width)

        if width > 1:
            low = center - width / 2
            high = center + width / 2
            return np.clip(ct, low, high)

    # Fallback: robust intensity window
    low, high = np.percentile(ct, [1, 99])
    return np.clip(ct, low, high)


# ============================================================
# STEP 1: INDEX LOCAL CT FILES
# ============================================================

print("=" * 70)
print("SCRIPT 38: TCIA PANCREAS MASK CONTENT AUDIT")
print("=" * 70)

print("\nIndexing CT DICOM files...")

ct_index = {}

for path in CT_ROOT.rglob("*"):

    if not path.is_file():
        continue

    try:
        ds = pydicom.dcmread(
            str(path),
            stop_before_pixels=True,
            force=True
        )

        if str(getattr(ds, "Modality", "")).upper() != "CT":
            continue

        sop_uid = str(
            getattr(ds, "SOPInstanceUID", "")
        )

        ct_index[sop_uid] = path

    except Exception:
        continue

print("CT SOP instances indexed:", len(ct_index))


# ============================================================
# STEP 2: READ MATCH REPORT
# ============================================================

matches = pd.read_csv(MATCH_CSV)

case_results = []
slice_results = []
overlay_candidates = []

# ============================================================
# STEP 3: PROCESS SEGMENTATION OBJECTS
# ============================================================

print("\nProcessing SEG objects...")

for case_index, row in matches.iterrows():

    filename = str(row["seg_file"])
    seg_path = SEG_ROOT / filename
    expected_series = str(row["candidate_ct_series_uid"])

    try:

        ds = pydicom.dcmread(str(seg_path))

        pixel_array = ds.pixel_array

        if pixel_array.ndim == 2:
            pixel_array = pixel_array[np.newaxis, ...]

        frames = getattr(
            ds, "PerFrameFunctionalGroupsSequence", []
        )

        if len(frames) != pixel_array.shape[0]:
            raise ValueError(
                "Pixel frame count does not match metadata frame count"
            )

        segmentation_type = str(
            getattr(ds, "SegmentationType", "UNKNOWN")
        )

        max_fractional = getattr(
            ds, "MaximumFractionalValue", None
        )

        frame_foreground = []
        frame_errors = []

        total_foreground = 0
        nonempty_slices = 0
        valid_references = 0

        for frame_index, frame in enumerate(frames):

            frame_pixels = pixel_array[frame_index]

            # Count all nonzero segmentation pixels.
            mask = frame_pixels > 0

            foreground_count = int(mask.sum())

            total_foreground += foreground_count

            if foreground_count > 0:
                nonempty_slices += 1

            sop_uid = get_referenced_sop(frame)
            segment_number = get_segment_number(frame)

            ct_path = ct_index.get(sop_uid)

            reference_status = "MISSING"

            if ct_path is not None:

                try:
                    ct_header = pydicom.dcmread(
                        str(ct_path),
                        stop_before_pixels=True
                    )

                    reference_status = (
                        "PASS"
                        if str(ct_header.SeriesInstanceUID)
                        == expected_series
                        else "WRONG_SERIES"
                    )

                    if reference_status == "PASS":
                        valid_references += 1

                except Exception:
                    reference_status = "CT_READ_ERROR"

            else:
                ct_header = None

            slice_results.append({
                "seg_file": filename,
                "frame_number": frame_index + 1,
                "referenced_sop_uid": sop_uid,
                "segment_number": segment_number,
                "foreground_pixels": foreground_count,
                "mask_present": foreground_count > 0,
                "reference_status": reference_status
            })

            frame_foreground.append(foreground_count)

            frame_errors.append(
                reference_status != "PASS"
            )

        # Segment information
        segment_labels = []

        for segment in getattr(ds, "SegmentSequence", []):
            segment_labels.append(
                str(getattr(segment, "SegmentLabel", ""))
            )

        case_results.append({
            "seg_file": filename,
            "patient_id": str(
                getattr(ds, "PatientID", "")
            ),
            "segmentation_type": segmentation_type,
            "maximum_fractional_value": max_fractional,
            "frame_count": len(frames),
            "decoded_frame_count": pixel_array.shape[0],
            "total_foreground_pixels": total_foreground,
            "nonempty_slices": nonempty_slices,
            "empty_slices": len(frames) - nonempty_slices,
            "valid_ct_references": valid_references,
            "invalid_ct_references": sum(frame_errors),
            "segment_labels": ";".join(segment_labels),
            "mask_status": (
                "NONEMPTY"
                if total_foreground > 0
                else "EMPTY"
            ),
            "error": ""
        })

        if total_foreground > 0 and valid_references > 0:
            overlay_candidates.append({
                "seg_file": filename,
                "foreground_pixels": total_foreground
            })

    except Exception as error:

        case_results.append({
            "seg_file": filename,
            "error": str(error),
            "mask_status": "ERROR"
        })

    print(
        f"Processed {case_index + 1}/{len(matches)}: {filename}"
    )


# ============================================================
# STEP 4: SAVE CONTENT REPORTS
# ============================================================

case_df = pd.DataFrame(case_results)
slice_df = pd.DataFrame(slice_results)

case_report = OUTPUT_DIR / "tcia_pancreas_mask_case_report.csv"
slice_report = OUTPUT_DIR / "tcia_pancreas_mask_slice_report.csv"

case_df.to_csv(case_report, index=False)
slice_df.to_csv(slice_report, index=False)


# ============================================================
# STEP 5: SELECT REPRESENTATIVE CASES
# ============================================================

print("\nSelecting representative overlay cases...")

valid_cases = case_df[
    (case_df["mask_status"] == "NONEMPTY")
    & (case_df["invalid_ct_references"] == 0)
].copy()

if not valid_cases.empty:

    valid_cases = valid_cases.sort_values(
        "total_foreground_pixels"
    )

    # Select cases across the foreground-size distribution.
    positions = np.linspace(
        0,
        len(valid_cases) - 1,
        min(NUMBER_OF_OVERLAYS, len(valid_cases))
    ).round().astype(int)

    selected = valid_cases.iloc[positions]

    for _, selected_case in selected.iterrows():

        filename = selected_case["seg_file"]
        seg_path = SEG_ROOT / filename

        ds = pydicom.dcmread(str(seg_path))
        pixel_array = ds.pixel_array

        if pixel_array.ndim == 2:
            pixel_array = pixel_array[np.newaxis, ...]

        frames = ds.PerFrameFunctionalGroupsSequence

        # Choose the frame with the largest foreground mask.
        counts = [
            int((pixel_array[i] > 0).sum())
            for i in range(len(frames))
        ]

        frame_index = int(np.argmax(counts))
        mask = pixel_array[frame_index] > 0

        sop_uid = get_referenced_sop(frames[frame_index])
        ct_path = ct_index.get(sop_uid)

        if ct_path is None:
            continue

        ct_ds = pydicom.dcmread(str(ct_path))
        ct_image = decode_ct(ct_ds)
        display_image = get_windowed_ct(ct_image, ct_ds)

        if mask.shape != ct_image.shape:
            print(
                "Skipping overlay due to shape mismatch:",
                filename
            )
            continue

        fig, ax = plt.subplots(figsize=(8, 8))

        ax.imshow(display_image, cmap="gray")
        ax.imshow(
            np.ma.masked_where(~mask, mask),
            cmap="autumn",
            alpha=0.45,
            interpolation="none"
        )

        ax.set_title(
            f"{filename}\n"
            f"Frame {frame_index + 1} | "
            f"Foreground pixels: {counts[frame_index]}"
        )

        ax.axis("off")

        output_image = OVERLAY_DIR / (
            Path(filename).stem + "_overlay.png"
        )

        fig.savefig(
            output_image,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved overlay:", output_image.name)


# ============================================================
# STEP 6: SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SCRIPT 38 AUDIT SUMMARY")
print("=" * 70)

print("SEG cases:", len(case_df))
print(
    "Successful cases:",
    (case_df["error"].fillna("") == "").sum()
)

print(
    "Nonempty masks:",
    (case_df["mask_status"] == "NONEMPTY").sum()
)

print(
    "Empty masks:",
    (case_df["mask_status"] == "EMPTY").sum()
)

print(
    "Total foreground pixels:",
    case_df["total_foreground_pixels"].fillna(0).sum()
)

print(
    "Total nonempty slices:",
    case_df["nonempty_slices"].fillna(0).sum()
)

print(
    "Invalid CT references:",
    case_df["invalid_ct_references"].fillna(0).sum()
)

print("\nFOREGROUND PIXEL STATISTICS")

print(
    case_df["total_foreground_pixels"].describe()
)

print("\nCASE REPORT:")
print(case_report)

print("\nSLICE REPORT:")
print(slice_report)

print("\nOVERLAY DIRECTORY:")
print(OVERLAY_DIR)

print("\nSCRIPT 38 COMPLETED")
