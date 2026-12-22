
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import pydicom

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

OUT = MATCH_CSV.parent
OUT.mkdir(parents=True, exist_ok=True)

TOLERANCE_MM = 0.5
ORIENTATION_TOLERANCE = 1e-4


def sequence_item(ds, name):
    seq = getattr(ds, name, None)
    return seq[0] if seq else None


def get_frame_sequence_item(frame, shared, name):
    item = sequence_item(frame, name)
    if item is not None:
        return item
    return sequence_item(shared, name)


def get_referenced_sop(frame):
    refs = []

    derivation = getattr(
        frame, "DerivationImageSequence", []
    )

    for derivation_item in derivation:
        source_seq = getattr(
            derivation_item, "SourceImageSequence", []
        )

        for source in source_seq:
            uid = getattr(source, "ReferencedSOPInstanceUID", None)
            if uid:
                refs.append(str(uid))

    unique = list(set(refs))
    return unique[0] if len(unique) == 1 else None


print("=" * 70)
print("SCRIPT 37: TCIA SEG SPATIAL GEOMETRY AUDIT")
print("=" * 70)

# --------------------------------------------------
# STEP 1: INDEX CT GEOMETRY
# --------------------------------------------------
print("\nIndexing CT geometry...")

ct_index = {}
ct_errors = 0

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

        sop = str(ds.SOPInstanceUID)

        ct_index[sop] = {
            "series_uid": str(ds.SeriesInstanceUID),
            "patient_id": str(getattr(ds, "PatientID", "")),
            "rows": int(ds.Rows),
            "columns": int(ds.Columns),
            "pixel_spacing": np.array(
                ds.PixelSpacing, dtype=float
            ),
            "position": np.array(
                ds.ImagePositionPatient, dtype=float
            ),
            "orientation": np.array(
                ds.ImageOrientationPatient, dtype=float
            )
        }

    except Exception:
        ct_errors += 1

print("CT images indexed:", len(ct_index))
print("CT metadata errors:", ct_errors)

# --------------------------------------------------
# STEP 2: PROCESS SEG OBJECTS
# --------------------------------------------------
matches = pd.read_csv(MATCH_CSV)

frame_results = []
case_results = []
segment_results = []

print("\nAuditing SEG spatial geometry...")

for index, row in matches.iterrows():

    filename = str(row["seg_file"])
    seg_path = SEG_ROOT / filename
    expected_series = str(row["candidate_ct_series_uid"])

    try:
        ds = pydicom.dcmread(str(seg_path))

        pixel_array = ds.pixel_array

        shared = sequence_item(
            ds, "SharedFunctionalGroupsSequence"
        )

        per_frame = getattr(
            ds, "PerFrameFunctionalGroupsSequence", []
        )

        decoded_frames = (
            pixel_array.shape[0]
            if pixel_array.ndim >= 3
            else 1
        )

        case_checks = {
            "dimension_match": 0,
            "spacing_match": 0,
            "orientation_match": 0,
            "position_match": 0,
            "referenced_ct_found": 0,
            "valid_frame": 0
        }

        for frame_no, frame in enumerate(per_frame):

            sop_uid = get_referenced_sop(frame)

            if not sop_uid or sop_uid not in ct_index:
                frame_results.append({
                    "seg_file": filename,
                    "frame": frame_no + 1,
                    "referenced_sop_uid": sop_uid,
                    "status": "MISSING_OR_AMBIGUOUS_REFERENCE"
                })
                continue

            ct = ct_index[sop_uid]

            plane_position = get_frame_sequence_item(
                frame, shared, "PlanePositionSequence"
            )

            plane_orientation = get_frame_sequence_item(
                frame, shared, "PlaneOrientationSequence"
            )

            pixel_measures = get_frame_sequence_item(
                frame, shared, "PixelMeasuresSequence"
            )

            if plane_position is None or \
               plane_orientation is None or \
               pixel_measures is None:

                frame_results.append({
                    "seg_file": filename,
                    "frame": frame_no + 1,
                    "referenced_sop_uid": sop_uid,
                    "status": "MISSING_SPATIAL_METADATA"
                })
                continue

            seg_position = np.array(
                plane_position.ImagePositionPatient,
                dtype=float
            )

            seg_orientation = np.array(
                plane_orientation.ImageOrientationPatient,
                dtype=float
            )

            seg_spacing = np.array(
                pixel_measures.PixelSpacing,
                dtype=float
            )

            dimension_ok = (
                int(ds.Rows) == ct["rows"]
                and int(ds.Columns) == ct["columns"]
            )

            spacing_error = float(
                np.max(
                    np.abs(seg_spacing - ct["pixel_spacing"])
                )
            )

            spacing_ok = spacing_error <= 1e-4

            orientation_error = float(
                np.max(
                    np.abs(
                        seg_orientation - ct["orientation"]
                    )
                )
            )

            orientation_ok = (
                orientation_error <= ORIENTATION_TOLERANCE
            )

            position_error = float(
                np.linalg.norm(
                    seg_position - ct["position"]
                )
            )

            position_ok = (
                position_error <= TOLERANCE_MM
            )

            series_ok = (
                ct["series_uid"] == expected_series
            )

            case_checks["referenced_ct_found"] += 1
            case_checks["dimension_match"] += int(dimension_ok)
            case_checks["spacing_match"] += int(spacing_ok)
            case_checks["orientation_match"] += int(orientation_ok)
            case_checks["position_match"] += int(position_ok)

            valid = (
                dimension_ok
                and spacing_ok
                and orientation_ok
                and position_ok
                and series_ok
            )

            case_checks["valid_frame"] += int(valid)

            frame_results.append({
                "seg_file": filename,
                "frame": frame_no + 1,
                "referenced_sop_uid": sop_uid,
                "referenced_series_correct": series_ok,
                "dimension_match": dimension_ok,
                "spacing_error": spacing_error,
                "spacing_match": spacing_ok,
                "orientation_error": orientation_error,
                "orientation_match": orientation_ok,
                "position_error_mm": position_error,
                "position_match": position_ok,
                "status": "PASS" if valid else "REVIEW"
            })

        # Segment descriptions
        for segment in getattr(ds, "SegmentSequence", []):

            segment_results.append({
                "seg_file": filename,
                "segment_number": getattr(
                    segment, "SegmentNumber", None
                ),
                "segment_label": getattr(
                    segment, "SegmentLabel", ""
                ),
                "segment_description": getattr(
                    segment, "SegmentDescription", ""
                ),
                "algorithm_type": getattr(
                    segment, "SegmentAlgorithmType", ""
                ),
                "algorithm_name": getattr(
                    segment, "SegmentAlgorithmName", ""
                )
            })

        total = len(per_frame)

        case_results.append({
            "seg_file": filename,
            "decoded_frame_count": decoded_frames,
            "per_frame_metadata_count": total,
            **case_checks,
            "all_frames_valid": (
                total > 0
                and case_checks["valid_frame"] == total
            ),
            "error": ""
        })

    except Exception as error:

        case_results.append({
            "seg_file": filename,
            "error": str(error)
        })

    print(f"Processed {index + 1}/{len(matches)}: {filename}")


# --------------------------------------------------
# STEP 3: SAVE REPORTS
# --------------------------------------------------
frame_df = pd.DataFrame(frame_results)
case_df = pd.DataFrame(case_results)
segment_df = pd.DataFrame(segment_results)

frame_path = OUT / "tcia_seg_spatial_frame_report.csv"
case_path = OUT / "tcia_seg_spatial_case_report.csv"
segment_path = OUT / "tcia_seg_segment_description_report.csv"

frame_df.to_csv(frame_path, index=False)
case_df.to_csv(case_path, index=False)
segment_df.to_csv(segment_path, index=False)


# --------------------------------------------------
# STEP 4: SUMMARY
# --------------------------------------------------
print("\n" + "=" * 70)
print("SCRIPT 37 SUMMARY")
print("=" * 70)

print("SEG cases processed:", len(case_df))
print("SEG frame records:", len(frame_df))

if not case_df.empty:
    print(
        "Cases with all frames valid:",
        case_df["all_frames_valid"].fillna(False).sum()
    )

if not frame_df.empty:
    print(
        "Frames passing all geometry checks:",
        (frame_df["status"] == "PASS").sum()
    )

    print(
        "Frames requiring review:",
        (frame_df["status"] != "PASS").sum()
    )

print("\nSEGMENT DESCRIPTIONS")
print(segment_df.head(20).to_string(index=False))

print("\nREPORTS SAVED:")
print(frame_path)
print(case_path)
print(segment_path)

print("\nSCRIPT 37 COMPLETED")
