
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom


ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MAPPING_PATH = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step17i_tcia_physical_alignment_audit"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

POSITION_TOLERANCE_MM = 0.1
ORIENTATION_TOLERANCE = 1e-4
SPACING_TOLERANCE_MM = 1e-3


def sequence_item(container, sequence_name):
    sequence = getattr(container, sequence_name, None)
    if sequence:
        return sequence[0]
    return None


def get_seg_frame_references(frame_group):
    references = []

    derivation = getattr(
        frame_group, "DerivationImageSequence", []
    )

    for derivation_item in derivation:
        sources = getattr(
            derivation_item, "SourceImageSequence", []
        )

        for source in sources:
            uid = getattr(
                source, "ReferencedSOPInstanceUID", None
            )
            if uid:
                references.append(str(uid))

    return references


def get_frame_geometry(ds, frame_group):
    shared = sequence_item(
        ds, "SharedFunctionalGroupsSequence"
    )

    position_group = sequence_item(
        frame_group, "PlanePositionSequence"
    )

    orientation_group = sequence_item(
        frame_group, "PlaneOrientationSequence"
    )

    measures_group = sequence_item(
        frame_group, "PixelMeasuresSequence"
    )

    if shared is not None:
        if orientation_group is None:
            orientation_group = sequence_item(
                shared, "PlaneOrientationSequence"
            )

        if measures_group is None:
            measures_group = sequence_item(
                shared, "PixelMeasuresSequence"
            )

    position = (
        getattr(position_group, "ImagePositionPatient", None)
        if position_group is not None else None
    )

    orientation = (
        getattr(
            orientation_group,
            "ImageOrientationPatient",
            None
        )
        if orientation_group is not None else None
    )

    spacing = (
        getattr(measures_group, "PixelSpacing", None)
        if measures_group is not None else None
    )

    return {
        "position": (
            np.asarray(position, dtype=float)
            if position is not None else None
        ),
        "orientation": (
            np.asarray(orientation, dtype=float)
            if orientation is not None else None
        ),
        "spacing": (
            np.asarray(spacing, dtype=float)
            if spacing is not None else None
        )
    }


def compare_arrays(a, b, tolerance):
    if a is None or b is None:
        return None

    if np.asarray(a).shape != np.asarray(b).shape:
        return False

    return bool(
        np.allclose(
            a, b, atol=tolerance, rtol=0
        )
    )


def main():

    mapping = pd.read_csv(MAPPING_PATH)

    results = []

    print("=" * 78)
    print("STEP 17I: TCIA SEG PHYSICAL ALIGNMENT AUDIT")
    print("=" * 78)

    for _, row in mapping.iterrows():

        patient = str(row["patient_id"])
        seg_path = Path(str(row["seg_path"]))
        ct_directory = Path(str(row["ct_directory"]))

        record = {
            "patient_id": patient,
            "seg_file": seg_path.name,
            "ct_series_uid_expected": str(
                row["ct_series_uid"]
            ),
            "mapping_status": str(row["status"]),
            "seg_exists": seg_path.is_file(),
            "ct_directory_exists": ct_directory.is_dir(),
            "seg_frame_count": 0,
            "referenced_frames": 0,
            "matched_frames": 0,
            "missing_references": 0,
            "frame_of_reference_match": None,
            "series_uid_match": None,
            "position_match_count": 0,
            "orientation_match_count": 0,
            "spacing_match_count": 0,
            "geometry_checks_available": 0,
            "status": "ERROR",
            "errors": ""
        }

        errors = []

        try:

            if not seg_path.is_file():
                raise FileNotFoundError(
                    f"SEG missing: {seg_path}"
                )

            if not ct_directory.is_dir():
                raise FileNotFoundError(
                    f"CT directory missing: {ct_directory}"
                )

            seg = pydicom.dcmread(
                str(seg_path), stop_before_pixels=True
            )

            record["seg_frame_count"] = int(
                getattr(seg, "NumberOfFrames", 0)
            )

            seg_for_uid = str(
                getattr(seg, "FrameOfReferenceUID", "")
            )

            seg_series_uid = str(
                getattr(seg, "SeriesInstanceUID", "")
            )

            # Read CT headers and index by SOP Instance UID.
            ct_by_sop = {}

            for ct_file in ct_directory.rglob("*.dcm"):

                try:
                    ct = pydicom.dcmread(
                        str(ct_file),
                        stop_before_pixels=True
                    )

                    if str(getattr(ct, "Modality", "")) != "CT":
                        continue

                    sop_uid = str(
                        getattr(ct, "SOPInstanceUID", "")
                    )

                    if not sop_uid:
                        continue

                    ct_by_sop[sop_uid] = {
                        "dataset": ct,
                        "path": str(ct_file)
                    }

                except Exception as exc:
                    errors.append(
                        f"CT header error {ct_file.name}: {exc}"
                    )

            ct_series_uids = {
                str(item["dataset"].SeriesInstanceUID)
                for item in ct_by_sop.values()
                if hasattr(item["dataset"], "SeriesInstanceUID")
            }

            record["ct_header_count"] = len(ct_by_sop)

            record["series_uid_match"] = (
                str(row["ct_series_uid"]) in ct_series_uids
            )

            frame_of_reference_values = {
                str(getattr(item["dataset"],
                            "FrameOfReferenceUID", ""))
                for item in ct_by_sop.values()
            }

            frame_of_reference_values.discard("")

            record["frame_of_reference_match"] = (
                bool(seg_for_uid)
                and seg_for_uid in frame_of_reference_values
            )

            per_frame = getattr(
                seg, "PerFrameFunctionalGroupsSequence", []
            )

            record["seg_frame_count"] = len(per_frame)

            position_checks = []
            orientation_checks = []
            spacing_checks = []

            for frame_index, frame_group in enumerate(per_frame):

                references = get_seg_frame_references(
                    frame_group
                )

                if not references:
                    record["missing_references"] += 1
                    continue

                record["referenced_frames"] += 1

                # A frame may reference more than one source image.
                matched = [
                    uid for uid in references
                    if uid in ct_by_sop
                ]

                if not matched:
                    record["missing_references"] += 1
                    continue

                if len(matched) > 1:
                    errors.append(
                        f"Frame {frame_index}: multiple CT "
                        f"references found"
                    )

                ct_uid = matched[0]
                ct = ct_by_sop[ct_uid]["dataset"]

                record["matched_frames"] += 1

                seg_geometry = get_frame_geometry(
                    seg, frame_group
                )

                ct_position = getattr(
                    ct, "ImagePositionPatient", None
                )
                ct_orientation = getattr(
                    ct, "ImageOrientationPatient", None
                )
                ct_spacing = getattr(
                    ct, "PixelSpacing", None
                )

                position_ok = compare_arrays(
                    seg_geometry["position"],
                    np.asarray(ct_position, dtype=float)
                    if ct_position is not None else None,
                    POSITION_TOLERANCE_MM
                )

                orientation_ok = compare_arrays(
                    seg_geometry["orientation"],
                    np.asarray(ct_orientation, dtype=float)
                    if ct_orientation is not None else None,
                    ORIENTATION_TOLERANCE
                )

                spacing_ok = compare_arrays(
                    seg_geometry["spacing"],
                    np.asarray(ct_spacing, dtype=float)
                    if ct_spacing is not None else None,
                    SPACING_TOLERANCE_MM
                )

                for value, collection in [
                    (position_ok, position_checks),
                    (orientation_ok, orientation_checks),
                    (spacing_ok, spacing_checks)
                ]:
                    if value is not None:
                        collection.append(value)

            record["position_match_count"] = sum(
                position_checks
            )
            record["orientation_match_count"] = sum(
                orientation_checks
            )
            record["spacing_match_count"] = sum(
                spacing_checks
            )

            record["geometry_checks_available"] = (
                len(position_checks)
                + len(orientation_checks)
                + len(spacing_checks)
            )

            required = record["seg_frame_count"]

            all_frames_referenced = (
                record["referenced_frames"] == required
            )

            all_frames_matched = (
                record["matched_frames"] == required
            )

            geometry_available = (
                len(position_checks) == required
                and len(orientation_checks) == required
                and len(spacing_checks) == required
            )

            geometry_pass = (
                geometry_available
                and all(position_checks)
                and all(orientation_checks)
                and all(spacing_checks)
            )

            identity_pass = (
                record["frame_of_reference_match"] is True
                and record["series_uid_match"] is True
            )

            if (
                required > 0
                and all_frames_referenced
                and all_frames_matched
                and geometry_pass
                and identity_pass
                and not errors
            ):
                record["status"] = "PASS"

            else:
                record["status"] = "REVIEW"

                if not all_frames_referenced:
                    errors.append("Not all SEG frames have references")

                if not all_frames_matched:
                    errors.append("Not all SEG frames match local CT")

                if not geometry_available:
                    errors.append(
                        "One or more physical geometry fields unavailable"
                    )

                if not geometry_pass and geometry_available:
                    errors.append(
                        "One or more physical geometry comparisons failed"
                    )

                if not identity_pass:
                    errors.append(
                        "Frame of Reference or Series UID mismatch"
                    )

        except Exception as exc:

            record["status"] = "ERROR"
            errors.append(str(exc))

        record["errors"] = " | ".join(errors)

        results.append(record)

        print(
            f"{patient:18s} | "
            f"frames={record['seg_frame_count']:3d} | "
            f"matched={record['matched_frames']:3d} | "
            f"{record['status']}"
        )

    report = pd.DataFrame(results)

    csv_path = OUTPUT / "tcia_physical_alignment_audit.csv"
    json_path = OUTPUT / "step17i_summary.json"

    report.to_csv(csv_path, index=False)

    summary = {
        "step": "17I",
        "patients": len(report),
        "status_counts": (
            report["status"].value_counts().to_dict()
        ),
        "total_seg_frames": int(
            report["seg_frame_count"].sum()
        ),
        "total_referenced_frames": int(
            report["referenced_frames"].sum()
        ),
        "total_matched_frames": int(
            report["matched_frames"].sum()
        ),
        "total_missing_references": int(
            report["missing_references"].sum()
        ),
        "frame_of_reference_matches": int(
            report["frame_of_reference_match"]
            .fillna(False).sum()
        ),
        "series_uid_matches": int(
            report["series_uid_match"]
            .fillna(False).sum()
        ),
        "position_comparisons_passed": int(
            report["position_match_count"].sum()
        ),
        "orientation_comparisons_passed": int(
            report["orientation_match_count"].sum()
        ),
        "spacing_comparisons_passed": int(
            report["spacing_match_count"].sum()
        ),
        "inspection_only": True,
        "original_files_modified": False
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 78)
    print("STEP 17I SUMMARY")
    print("=" * 78)
    print(json.dumps(summary, indent=4))

    print("\nCSV:", csv_path)
    print("JSON:", json_path)

    print("\nSTEP 17I AUDIT COMPLETED")


if __name__ == "__main__":
    main()
