
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt

from scipy import ndimage


# ============================================================
# SCRIPT 72A2
# TARGETED TCIA EXTREME-VALUE SPATIAL AUDIT
#
# Target:
#   Nine TCIA cases identified by Script 72A1.
#
# Analysis:
#   - Full-resolution CT pixels below -1024
#   - Pancreas SEG overlap
#   - Approximate body-envelope overlap
#   - Frame-level and patient-level distributions
#   - Representative visual panels
#
# No source CT, SEG, or patient data are modified.
# No patient is excluded.
# ============================================================


BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

SCRIPT72A1_CSV = (
    BASE_DIR / "results" / "preprocessing"
    / "script72A1_corrected_roi_extreme_audit"
    / "script72A1_case_roi_intensity.csv"
)

TCIA_MAPPING_PATH = (
    BASE_DIR / "results" / "cohort_phase" / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

FRAME_REFERENCE_PATH = (
    BASE_DIR / "results" / "pdac91_audit"
    / "control_cohort_audit"
    / "tcia_seg_frame_reference_report.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "preprocessing"
    / "script72A2_tcia_extreme_spatial_audit"
)

FIGURE_DIR = OUTPUT_DIR / "patient_visual_panels"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Analysis parameters
EXTREME_THRESHOLD = -1024.0

BODY_THRESHOLD = -700.0

CLOSING_RADIUS = 5

REPRESENTATIVE_FRAMES = 4

WINDOW_LOW = -1000.0
WINDOW_HIGH = 400.0


TARGET_PATIENTS = [
    "PANCREAS_0009",
    "PANCREAS_0020",
    "PANCREAS_0043",
    "PANCREAS_0008",
    "PANCREAS_0034",
    "PANCREAS_0005",
    "PANCREAS_0072",
    "PANCREAS_0038",
    "PANCREAS_0046",
]


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def safe_path(value):

    if pd.isna(value) or not str(value).strip():
        return None

    return Path(
        str(value).strip().strip('"')
    )


def get_frame_source_uid(frame_group):

    uids = []

    derivation_sequence = getattr(
        frame_group,
        "DerivationImageSequence",
        []
    )

    for derivation in derivation_sequence:

        source_sequence = getattr(
            derivation,
            "SourceImageSequence",
            []
        )

        for source in source_sequence:

            uid = getattr(
                source,
                "ReferencedSOPInstanceUID",
                None
            )

            if uid:
                uids.append(str(uid))

    unique = sorted(set(uids))

    if len(unique) != 1:

        raise ValueError(
            "Expected one unique source CT SOP UID per SEG frame; "
            f"found {len(unique)}"
        )

    return unique[0]


def index_ct_dicom(directory):

    uid_to_path = {}

    for path in directory.rglob("*"):

        if not path.is_file():
            continue

        try:

            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=True
            )

            if str(
                getattr(ds, "Modality", "")
            ) != "CT":

                continue

            uid = getattr(
                ds,
                "SOPInstanceUID",
                None
            )

            if uid:

                uid = str(uid)

                if uid in uid_to_path:

                    raise ValueError(
                        f"Duplicate CT SOP Instance UID: {uid}"
                    )

                uid_to_path[uid] = path

        except ValueError:
            raise

        except Exception:
            continue

    return uid_to_path


def make_disk(radius):

    y, x = np.ogrid[
        -radius:radius + 1,
        -radius:radius + 1
    ]

    return (
        x * x + y * y
    ) <= radius * radius


def estimate_body_envelope(ct_values):

    """
    Operational 2D body-envelope estimate.

    This is a heuristic:
      1. Threshold CT > BODY_THRESHOLD.
      2. Keep largest connected component.
      3. Apply morphological closing.
      4. Fill enclosed holes.

    This is NOT a validated clinical body segmentation.
    """

    candidate = (
        np.isfinite(ct_values)
        & (ct_values > BODY_THRESHOLD)
    )

    if not np.any(candidate):

        return np.zeros(
            ct_values.shape,
            dtype=bool
        )

    structure = np.ones(
        (3, 3),
        dtype=bool
    )

    labels, count = ndimage.label(
        candidate,
        structure=structure
    )

    if count == 0:

        return np.zeros(
            ct_values.shape,
            dtype=bool
        )

    sizes = np.bincount(
        labels.ravel()
    )

    sizes[0] = 0

    largest_label = int(
        np.argmax(sizes)
    )

    body = labels == largest_label

    body = ndimage.binary_closing(
        body,
        structure=make_disk(CLOSING_RADIUS)
    )

    body = ndimage.binary_fill_holes(body)

    return body.astype(bool)


def percentage(numerator, denominator):

    if denominator <= 0:
        return np.nan

    return float(
        numerator / denominator * 100
    )


def save_patient_panel(patient_id, frames):

    if not frames:
        return None

    fig, axes = plt.subplots(
        REPRESENTATIVE_FRAMES,
        4,
        figsize=(16, 13),
        squeeze=False
    )

    fig.suptitle(
        f"{patient_id} - Extreme-value spatial audit",
        fontsize=15
    )

    for row_index in range(REPRESENTATIVE_FRAMES):

        ax_ct = axes[row_index, 0]
        ax_extreme = axes[row_index, 1]
        ax_body = axes[row_index, 2]
        ax_pancreas = axes[row_index, 3]

        if row_index >= len(frames):

            for ax in [
                ax_ct,
                ax_extreme,
                ax_body,
                ax_pancreas
            ]:

                ax.axis("off")

            continue

        item = frames[row_index]

        ct = item["ct"]
        extreme = item["extreme"]
        body = item["body"]
        pancreas = item["pancreas"]

        frame_number = item["frame_number"]

        extreme_pct = item["extreme_pct"]

        ax_ct.imshow(
            ct,
            cmap="gray",
            vmin=WINDOW_LOW,
            vmax=WINDOW_HIGH
        )

        ax_ct.set_title(
            f"Frame {frame_number}: CT"
        )

        ax_extreme.imshow(
            ct,
            cmap="gray",
            vmin=WINDOW_LOW,
            vmax=WINDOW_HIGH
        )

        ax_extreme.imshow(
            np.ma.masked_where(
                ~extreme,
                extreme
            ),
            cmap="autumn",
            alpha=0.75
        )

        ax_extreme.set_title(
            f"Extreme pixels\n{extreme_pct:.2f}%"
        )

        ax_body.imshow(
            ct,
            cmap="gray",
            vmin=WINDOW_LOW,
            vmax=WINDOW_HIGH
        )

        ax_body.contour(
            body.astype(np.uint8),
            levels=[0.5],
            linewidths=0.8
        )

        ax_body.imshow(
            np.ma.masked_where(
                ~extreme,
                extreme
            ),
            cmap="autumn",
            alpha=0.65
        )

        ax_body.set_title(
            "Body envelope + extremes"
        )

        ax_pancreas.imshow(
            ct,
            cmap="gray",
            vmin=WINDOW_LOW,
            vmax=WINDOW_HIGH
        )

        ax_pancreas.contour(
            pancreas.astype(np.uint8),
            levels=[0.5],
            linewidths=1.0
        )

        ax_pancreas.imshow(
            np.ma.masked_where(
                ~extreme,
                extreme
            ),
            cmap="autumn",
            alpha=0.65
        )

        ax_pancreas.set_title(
            "Pancreas SEG + extremes"
        )

        for ax in [
            ax_ct,
            ax_extreme,
            ax_body,
            ax_pancreas
        ]:

            ax.axis("off")

    plt.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    output_path = (
        FIGURE_DIR
        / f"{patient_id}_extreme_spatial_panel.png"
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(output_path)


# ------------------------------------------------------------
# Process one patient
# ------------------------------------------------------------

def inspect_patient(
    patient_id,
    mapping_row,
    frame_report
):

    ct_directory = safe_path(
        mapping_row["ct_directory"]
    )

    seg_path = safe_path(
        mapping_row["seg_path"]
    )

    if ct_directory is None or not ct_directory.is_dir():

        raise FileNotFoundError(
            f"CT directory unavailable: {ct_directory}"
        )

    if seg_path is None or not seg_path.exists():

        raise FileNotFoundError(
            f"SEG unavailable: {seg_path}"
        )

    seg_name = seg_path.name

    references = frame_report[
        frame_report["seg_file"].astype(str) == seg_name
    ].copy()

    if references.empty:

        raise ValueError(
            f"No frame references found for {seg_name}"
        )

    references["frame_number"] = pd.to_numeric(
        references["frame_number"],
        errors="raise"
    )

    references = references.sort_values(
        "frame_number"
    )

    if not references[
        "exists_locally"
    ].astype(bool).all():

        raise ValueError(
            "Missing referenced CT instances in prior audit"
        )

    if not references[
        "belongs_to_expected_series"
    ].astype(bool).all():

        raise ValueError(
            "Unexpected CT series reference in prior audit"
        )

    seg_ds = pydicom.dcmread(
        str(seg_path)
    )

    seg_array = seg_ds.pixel_array

    if str(
        getattr(seg_ds, "Modality", "")
    ) != "SEG":

        raise ValueError("Input is not DICOM SEG")

    if str(
        getattr(seg_ds, "SegmentationType", "")
    ) != "BINARY":

        raise ValueError("Expected binary SEG")

    if len(seg_array.shape) != 3:

        raise ValueError(
            f"Unexpected SEG shape: {seg_array.shape}"
        )

    pancreas_segments = [

        segment
        for segment in seg_ds.SegmentSequence

        if str(
            getattr(segment, "SegmentLabel", "")
        ).strip().lower() == "pancreas"

    ]

    if len(pancreas_segments) != 1:

        raise ValueError(
            "Could not uniquely identify pancreas segment"
        )

    pancreas_segment_number = int(
        pancreas_segments[0].SegmentNumber
    )

    frame_groups = getattr(
        seg_ds,
        "PerFrameFunctionalGroupsSequence",
        []
    )

    if len(frame_groups) != len(seg_array):

        raise ValueError(
            "SEG frame count and functional-group count differ"
        )

    if len(references) != len(seg_array):

        raise ValueError(
            "Frame-reference count and SEG frame count differ"
        )

    uid_to_path = index_ct_dicom(
        ct_directory
    )

    if not uid_to_path:

        raise ValueError(
            "No CT DICOM instances indexed"
        )

    frame_records = []
    selected_frames = []

    patient_total_pixels = 0
    patient_finite_pixels = 0

    patient_extreme_count = 0
    patient_pancreas_count = 0
    patient_body_count = 0

    patient_extreme_in_pancreas = 0
    patient_extreme_in_body = 0

    patient_frame_errors = []

    for frame_index, frame_group in enumerate(frame_groups):

        frame_number = frame_index + 1

        try:

            reference = references[
                references["frame_number"] == frame_number
            ]

            if len(reference) != 1:

                raise ValueError(
                    f"Frame {frame_number}: invalid reference count"
                )

            uid_csv = str(
                reference.iloc[0]["referenced_sop_uid"]
            )

            uid_seg = get_frame_source_uid(
                frame_group
            )

            if uid_csv != uid_seg:

                raise ValueError(
                    "SEG source UID and audited CSV UID differ"
                )

            if uid_seg not in uid_to_path:

                raise FileNotFoundError(
                    f"Referenced CT UID unavailable: {uid_seg}"
                )

            segment_identification = getattr(
                frame_group,
                "SegmentIdentificationSequence",
                []
            )

            segment_numbers = {
                int(item.ReferencedSegmentNumber)
                for item in segment_identification
                if hasattr(item, "ReferencedSegmentNumber")
            }

            if segment_numbers != {
                pancreas_segment_number
            }:

                raise ValueError(
                    "Unexpected segment identification"
                )

            pancreas = (
                np.asarray(
                    seg_array[frame_index]
                ) > 0
            )

            ct_path = uid_to_path[uid_seg]

            ct_ds = pydicom.dcmread(
                str(ct_path),
                force=True
            )

            if str(
                ct_ds.SOPInstanceUID
            ) != uid_seg:

                raise ValueError(
                    "Loaded CT SOP UID mismatch"
                )

            if str(
                getattr(ct_ds, "Modality", "")
            ) != "CT":

                raise ValueError(
                    "Referenced instance is not CT"
                )

            ct_pixels = ct_ds.pixel_array.astype(
                np.float32
            )

            if ct_pixels.shape != pancreas.shape:

                raise ValueError(
                    "CT and SEG frame dimensions differ"
                )

            slope = float(
                getattr(ct_ds, "RescaleSlope", 1.0)
            )

            intercept = float(
                getattr(ct_ds, "RescaleIntercept", 0.0)
            )

            ct = (
                ct_pixels * slope + intercept
            )

            finite = np.isfinite(ct)

            extreme = (
                finite
                & (ct < EXTREME_THRESHOLD)
            )

            pancreas_finite = (
                pancreas & finite
            )

            background_finite = (
                (~pancreas) & finite
            )

            body = estimate_body_envelope(ct)

            body_finite = (
                body & finite
            )

            extreme_count = int(
                np.count_nonzero(extreme)
            )

            finite_count = int(
                np.count_nonzero(finite)
            )

            pancreas_count = int(
                np.count_nonzero(pancreas_finite)
            )

            body_count = int(
                np.count_nonzero(body_finite)
            )

            extreme_pancreas = int(
                np.count_nonzero(
                    extreme & pancreas_finite
                )
            )

            extreme_body = int(
                np.count_nonzero(
                    extreme & body_finite
                )
            )

            extreme_background = int(
                np.count_nonzero(
                    extreme & background_finite
                )
            )

            frame_record = {

                "patient_id": patient_id,

                "seg_file": seg_name,

                "frame_number": frame_number,

                "referenced_sop_uid": uid_seg,

                "ct_file": str(ct_path),

                "height": int(ct.shape[0]),

                "width": int(ct.shape[1]),

                "finite_pixel_count": finite_count,

                "extreme_pixel_count": extreme_count,

                "extreme_pixel_pct": percentage(
                    extreme_count,
                    finite_count
                ),

                "pancreas_pixel_count": pancreas_count,

                "body_envelope_pixel_count": body_count,

                "extreme_in_pancreas_count": (
                    extreme_pancreas
                ),

                "extreme_in_pancreas_pct": percentage(
                    extreme_pancreas,
                    pancreas_count
                ),

                "extreme_in_body_count": (
                    extreme_body
                ),

                "extreme_in_body_pct": percentage(
                    extreme_body,
                    body_count
                ),

                "extreme_in_background_count": (
                    extreme_background
                ),

                "extreme_in_background_pct": percentage(
                    extreme_background,
                    finite_count - pancreas_count
                ),

                "body_envelope_overlap_pct": percentage(
                    extreme_body,
                    extreme_count
                ),

                "rescale_slope": slope,

                "rescale_intercept": intercept,

                "status": "PASS",

                "error": "",
            }

            frame_records.append(
                frame_record
            )

            patient_total_pixels += int(
                ct.size
            )

            patient_finite_pixels += finite_count

            patient_extreme_count += extreme_count

            patient_pancreas_count += pancreas_count

            patient_body_count += body_count

            patient_extreme_in_pancreas += (
                extreme_pancreas
            )

            patient_extreme_in_body += (
                extreme_body
            )

            selected_frames.append({

                "frame_number": frame_number,

                "extreme_pct": frame_record[
                    "extreme_pixel_pct"
                ],

                "ct": ct.copy(),

                "extreme": extreme.copy(),

                "body": body.copy(),

                "pancreas": pancreas.copy(),

            })

        except Exception as exc:

            patient_frame_errors.append({

                "patient_id": patient_id,

                "frame_number": frame_number,

                "error": str(exc),

                "traceback": traceback.format_exc(),

            })

    if not frame_records:

        raise ValueError(
            "No frames were successfully processed"
        )

    frame_df = pd.DataFrame(
        frame_records
    )

    # Select the highest-extreme-fraction frames.
    selected_frames.sort(
        key=lambda item: item["extreme_pct"],
        reverse=True
    )

    selected_frames = selected_frames[
        :REPRESENTATIVE_FRAMES
    ]

    figure_path = save_patient_panel(
        patient_id,
        selected_frames
    )

    patient_summary = {

        "patient_id": patient_id,

        "seg_file": seg_name,

        "seg_frame_count": int(
            len(seg_array)
        ),

        "successful_frame_count": int(
            len(frame_records)
        ),

        "failed_frame_count": int(
            len(patient_frame_errors)
        ),

        "total_pixels": int(
            patient_total_pixels
        ),

        "finite_pixels": int(
            patient_finite_pixels
        ),

        "extreme_pixel_count": int(
            patient_extreme_count
        ),

        "extreme_pixel_pct": percentage(
            patient_extreme_count,
            patient_finite_pixels
        ),

        "pancreas_pixel_count": int(
            patient_pancreas_count
        ),

        "body_envelope_pixel_count": int(
            patient_body_count
        ),

        "extreme_in_pancreas_count": int(
            patient_extreme_in_pancreas
        ),

        "extreme_in_pancreas_pct": percentage(
            patient_extreme_in_pancreas,
            patient_pancreas_count
        ),

        "extreme_in_body_count": int(
            patient_extreme_in_body
        ),

        "extreme_in_body_pct": percentage(
            patient_extreme_in_body,
            patient_body_count
        ),

        "extreme_in_background_count": int(
            patient_extreme_count
            - patient_extreme_in_pancreas
        ),

        "body_envelope_overlap_pct": percentage(
            patient_extreme_in_body,
            patient_extreme_count
        ),

        "selected_visual_frames": int(
            len(selected_frames)
        ),

        "visual_panel": figure_path,

        "status": (
            "PASS"
            if not patient_frame_errors
            else "PARTIAL"
        ),

    }

    return (
        patient_summary,
        frame_records,
        patient_frame_errors
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("=" * 72)

    print(
        "SCRIPT 72A2 - TARGETED TCIA EXTREME-VALUE SPATIAL AUDIT"
    )

    print("=" * 72)

    for path in [
        SCRIPT72A1_CSV,
        TCIA_MAPPING_PATH,
        FRAME_REFERENCE_PATH
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    case_df = pd.read_csv(
        SCRIPT72A1_CSV
    )

    mapping_df = pd.read_csv(
        TCIA_MAPPING_PATH
    )

    frame_report = pd.read_csv(
        FRAME_REFERENCE_PATH
    )

    case_df["patient_id"] = (
        case_df["patient_id"].astype(str)
    )

    mapping_df["patient_id"] = (
        mapping_df["patient_id"].astype(str)
    )

    tcia_cases = case_df[
        case_df["cohort"] == "TCIA-Pancreas-CT"
    ].copy()

    tcia_cases["whole_below_minus_1024_exact_pct"] = (
        pd.to_numeric(
            tcia_cases[
                "whole_below_minus_1024_exact_pct"
            ],
            errors="coerce"
        )
    )

    selected = tcia_cases[
        tcia_cases[
            "whole_below_minus_1024_exact_pct"
        ] > 0
    ].copy()

    selected = selected.sort_values(
        "whole_below_minus_1024_exact_pct",
        ascending=False
    )

    selected_ids = selected[
        "patient_id"
    ].tolist()

    print("Flagged TCIA cases:", len(selected_ids))

    print("\nFlagged cases from Script 72A1:")

    print(
        selected[
            [
                "patient_id",
                "whole_below_minus_1024_exact_count",
                "whole_finite_pixel_count",
                "whole_below_minus_1024_exact_pct"
            ]
        ].to_string(index=False)
    )

    # Ensure the expected nine cases are being investigated.
    if set(selected_ids) != set(TARGET_PATIENTS):

        raise ValueError(
            "Flagged patient list differs from expected target list. "
            "Review Script 72A1 results before proceeding."
        )

    mapping_df = mapping_df.set_index(
        "patient_id",
        drop=False
    )

    patient_summaries = []
    all_frame_records = []
    all_errors = []

    for index, patient_id in enumerate(
        TARGET_PATIENTS,
        start=1
    ):

        print("\n" + "-" * 72)

        print(
            f"[{index}/{len(TARGET_PATIENTS)}] {patient_id}"
        )

        if patient_id not in mapping_df.index:

            raise KeyError(
                f"TCIA mapping missing: {patient_id}"
            )

        mapping_row = mapping_df.loc[
            patient_id
        ]

        if isinstance(mapping_row, pd.DataFrame):

            raise ValueError(
                f"Duplicate mapping rows: {patient_id}"
            )

        if str(
            mapping_row["status"]
        ).upper() != "PASS":

            raise ValueError(
                f"TCIA mapping not PASS: {patient_id}"
            )

        summary, frames, errors = inspect_patient(
            patient_id,
            mapping_row,
            frame_report
        )

        patient_summaries.append(
            summary
        )

        all_frame_records.extend(
            frames
        )

        all_errors.extend(
            errors
        )

        print(
            "Frames processed:",
            summary["successful_frame_count"]
        )

        print(
            "Extreme percentage:",
            f"{summary['extreme_pixel_pct']:.6f}%"
        )

        print(
            "Extreme pixels inside pancreas:",
            summary["extreme_in_pancreas_count"]
        )

        print(
            "Extreme pixels inside estimated body envelope:",
            summary["extreme_in_body_count"]
        )

        print(
            "Visual panel:",
            summary["visual_panel"]
        )

    patient_df = pd.DataFrame(
        patient_summaries
    )

    frame_df = pd.DataFrame(
        all_frame_records
    )

    error_df = pd.DataFrame(
        all_errors
    )

    # --------------------------------------------------------
    # Save patient summary
    # --------------------------------------------------------

    patient_path = (
        OUTPUT_DIR
        / "script72A2_patient_summary.csv"
    )

    patient_df.to_csv(
        patient_path,
        index=False
    )

    # --------------------------------------------------------
    # Save frame-level results
    # --------------------------------------------------------

    frame_path = (
        OUTPUT_DIR
        / "script72A2_frame_level_results.csv"
    )

    frame_df.to_csv(
        frame_path,
        index=False
    )

    # --------------------------------------------------------
    # Save errors, if present
    # --------------------------------------------------------

    error_path = (
        OUTPUT_DIR
        / "script72A2_frame_errors.csv"
    )

    error_df.to_csv(
        error_path,
        index=False
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    validation = []

    def add_check(name, condition, detail):

        validation.append({

            "check": name,

            "status": (
                "PASS" if condition else "FAIL"
            ),

            "detail": detail,

        })

    add_check(
        "Nine target patients processed",
        len(patient_df) == 9,
        f"Processed patients={len(patient_df)}"
    )

    add_check(
        "All target patient IDs unique",
        patient_df["patient_id"].nunique() == 9,
        f"Unique patients={patient_df['patient_id'].nunique()}"
    )

    add_check(
        "All expected patients present",
        set(patient_df["patient_id"]) == set(TARGET_PATIENTS),
        "Expected target patient IDs compared"
    )

    add_check(
        "No patient-level processing errors",
        patient_df["status"].eq("PASS").all(),
        f"Patient PASS={(patient_df['status'] == 'PASS').sum()}"
    )

    add_check(
        "Frame extreme percentages valid",
        frame_df["extreme_pixel_pct"].dropna().between(
            0, 100
        ).all(),
        "Frame percentages within 0-100"
    )

    add_check(
        "Frame pancreas percentages valid",
        frame_df["extreme_in_pancreas_pct"].dropna().between(
            0, 100
        ).all(),
        "Pancreas percentages within 0-100"
    )

    add_check(
        "No extreme pixels in pancreas ROI",
        frame_df["extreme_in_pancreas_count"].sum() == 0,
        "Full-resolution overlap count"
    )

    add_check(
        "No frame errors",
        len(error_df) == 0,
        f"Frame errors={len(error_df)}"
    )

    validation_df = pd.DataFrame(
        validation
    )

    validation_path = (
        OUTPUT_DIR
        / "script72A2_validation_checks.csv"
    )

    validation_df.to_csv(
        validation_path,
        index=False
    )

    # --------------------------------------------------------
    # JSON summary
    # --------------------------------------------------------

    json_summary = {

        "script": "72A2",

        "title": (
            "Targeted TCIA Extreme-Value Spatial Audit"
        ),

        "target_patients": TARGET_PATIENTS,

        "patient_count": int(
            len(patient_df)
        ),

        "successful_patients": int(
            (patient_df["status"] == "PASS").sum()
        ),

        "frame_records": int(
            len(frame_df)
        ),

        "frame_errors": int(
            len(error_df)
        ),

        "validation_checks": {

            "total": int(
                len(validation_df)
            ),

            "passed": int(
                (validation_df["status"] == "PASS").sum()
            ),

            "failed": int(
                (validation_df["status"] == "FAIL").sum()
            ),

        },

        "extreme_threshold": EXTREME_THRESHOLD,

        "body_threshold": BODY_THRESHOLD,

        "body_closing_radius": CLOSING_RADIUS,

        "body_envelope_method": (
            "2D CT thresholding, largest connected component, "
            "morphological closing and hole filling. "
            "This is a heuristic and not validated clinical "
            "body segmentation."
        ),

        "representative_frame_selection": (
            f"Top {REPRESENTATIVE_FRAMES} frames per patient "
            "ranked by extreme-value percentage."
        ),

        "source_images_modified": False,

        "source_masks_modified": False,

        "patients_excluded": 0,

        "clinical_interpretation": (
            "Not performed. Spatial patterns require manual "
            "review and cannot independently establish "
            "padding, corruption or tissue identity."
        ),

    }

    json_path = (
        OUTPUT_DIR
        / "script72A2_summary.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_summary,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Text report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR
        / "script72A2_audit_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SCRIPT 72A2 - TARGETED TCIA EXTREME-VALUE "
            "SPATIAL AUDIT\n"
        )

        file.write("=" * 72 + "\n\n")

        file.write(
            f"Target patients: {len(patient_df)}\n"
        )

        file.write(
            f"Successful patients: "
            f"{(patient_df['status'] == 'PASS').sum()}\n"
        )

        file.write(
            f"Frame records: {len(frame_df)}\n"
        )

        file.write(
            f"Frame errors: {len(error_df)}\n\n"
        )

        file.write("PATIENT SUMMARY\n")
        file.write("-" * 72 + "\n")

        file.write(
            patient_df.to_string(index=False)
        )

        file.write("\n\nVALIDATION CHECKS\n")
        file.write("-" * 72 + "\n")

        file.write(
            validation_df.to_string(index=False)
        )

        file.write("\n\nMETHODOLOGY\n")

        file.write(
            "1. Nine TCIA cases were selected using "
            "Script 72A1 results.\n"
        )

        file.write(
            "2. SEG frames were matched to CT images "
            "using source SOP Instance UIDs.\n"
        )

        file.write(
            "3. DICOM rescale slope and intercept were applied.\n"
        )

        file.write(
            "4. Extreme pixels were defined as values "
            "below -1024.\n"
        )

        file.write(
            "5. Extreme-value overlap with pancreas masks "
            "was calculated at full resolution.\n"
        )

        file.write(
            "6. A heuristic body envelope was estimated "
            "independently on each CT frame.\n"
        )

        file.write(
            "7. Four frames per patient with the highest "
            "extreme-value fraction were selected for "
            "visual review.\n"
        )

        file.write(
            "8. Body-envelope estimates are not validated "
            "clinical segmentations.\n"
        )

        file.write(
            "9. No source images or masks were modified.\n"
        )

        file.write(
            "10. No patient was excluded.\n"
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 72)

    print("SCRIPT 72A2 COMPLETED")

    print("=" * 72)

    print("\nPatient summary:")

    print(
        patient_df[
            [
                "patient_id",
                "successful_frame_count",
                "extreme_pixel_pct",
                "extreme_in_pancreas_count",
                "extreme_in_body_count",
                "body_envelope_overlap_pct",
                "status"
            ]
        ].to_string(index=False)
    )

    print("\nValidation:")

    print(
        validation_df.to_string(index=False)
    )

    print("\nOutput files:")

    print("Patient summary:", patient_path)

    print("Frame results:", frame_path)

    print("Validation:", validation_path)

    print("Errors:", error_path)

    print("JSON:", json_path)

    print("Report:", report_path)

    print("Visual panels:", FIGURE_DIR)


if __name__ == "__main__":
    main()
