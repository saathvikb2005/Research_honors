
from pathlib import Path
from collections import defaultdict
import pandas as pd
import pydicom

# --------------------------------------------------
# PATHS
# --------------------------------------------------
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

OUTPUT_DIR = MATCH_CSV.parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# HELPER: RECURSIVELY COLLECT REFERENCED SOP UIDs
# --------------------------------------------------
def collect_sop_references(dataset):
    references = []

    for element in dataset:
        if element.keyword == "ReferencedSOPInstanceUID":
            if element.value:
                references.append(str(element.value))

        elif element.VR == "SQ":
            for item in element.value:
                references.extend(
                    collect_sop_references(item)
                )

    return references


# --------------------------------------------------
# STEP 1: INDEX LOCAL CT SOP INSTANCES
# --------------------------------------------------
print("=" * 70)
print("SCRIPT 36: TCIA SEG SOP INSTANCE REFERENCE AUDIT")
print("=" * 70)

ct_sop_to_series = {}
ct_series_to_sops = defaultdict(set)

ct_files = 0
ct_errors = 0

print("\nIndexing local CT DICOM files...")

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
        ).strip()

        series_uid = str(
            getattr(ds, "SeriesInstanceUID", "")
        ).strip()

        if sop_uid and series_uid:
            ct_sop_to_series[sop_uid] = series_uid
            ct_series_to_sops[series_uid].add(sop_uid)
            ct_files += 1

    except Exception:
        ct_errors += 1

print("CT files indexed:", ct_files)
print("Unique CT SOP UIDs:", len(ct_sop_to_series))
print("CT read errors:", ct_errors)


# --------------------------------------------------
# STEP 2: READ SCRIPT 35 MATCH REPORT
# --------------------------------------------------
matches = pd.read_csv(MATCH_CSV)

# --------------------------------------------------
# STEP 3: AUDIT EACH SEG OBJECT
# --------------------------------------------------
results = []
frame_results = []
segment_results = []

print("\nAuditing SEG references...")

for index, row in matches.iterrows():

    filename = str(row["seg_file"])
    seg_path = SEG_ROOT / filename

    expected_series_uid = str(
        row["candidate_ct_series_uid"]
    )

    try:
        ds = pydicom.dcmread(str(seg_path))

        all_refs = collect_sop_references(ds)

        unique_refs = set(all_refs)

        present_refs = [
            uid for uid in unique_refs
            if uid in ct_sop_to_series
        ]

        missing_refs = [
            uid for uid in unique_refs
            if uid not in ct_sop_to_series
        ]

        correct_series_refs = [
            uid for uid in present_refs
            if ct_sop_to_series[uid] == expected_series_uid
        ]

        wrong_series_refs = [
            uid for uid in present_refs
            if ct_sop_to_series[uid] != expected_series_uid
        ]

        # Per-frame reference audit
        per_frame = getattr(
            ds, "PerFrameFunctionalGroupsSequence", []
        )

        frames_with_refs = 0

        for frame_index, frame in enumerate(per_frame):

            frame_refs = collect_sop_references(frame)
            frame_unique = set(frame_refs)

            if frame_unique:
                frames_with_refs += 1

            for uid in frame_unique:
                exists = uid in ct_sop_to_series

                frame_results.append({
                    "seg_file": filename,
                    "frame_number": frame_index + 1,
                    "referenced_sop_uid": uid,
                    "exists_locally": exists,
                    "belongs_to_expected_series": (
                        exists and
                        ct_sop_to_series[uid] == expected_series_uid
                    ) if exists else False
                })

        # Segment metadata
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

        results.append({
            "seg_file": filename,
            "seg_patient_id": str(
                getattr(ds, "PatientID", "")
            ),
            "expected_ct_series_uid": expected_series_uid,
            "number_of_frames": len(per_frame),
            "total_sop_references": len(all_refs),
            "unique_sop_references": len(unique_refs),
            "references_found_locally": len(present_refs),
            "references_missing_locally": len(missing_refs),
            "references_in_expected_series": len(
                correct_series_refs
            ),
            "references_in_wrong_series": len(
                wrong_series_refs
            ),
            "frames_with_references": frames_with_refs,
            "frames_without_references": (
                len(per_frame) - frames_with_refs
            ),
            "segment_count": len(
                getattr(ds, "SegmentSequence", [])
            ),
            "error": ""
        })

    except Exception as error:
        results.append({
            "seg_file": filename,
            "expected_ct_series_uid": expected_series_uid,
            "error": str(error)
        })

    print(f"Processed {index + 1}/{len(matches)}: {filename}")


# --------------------------------------------------
# STEP 4: SAVE REPORTS
# --------------------------------------------------
main_report = pd.DataFrame(results)
frame_report = pd.DataFrame(frame_results)
segment_report = pd.DataFrame(segment_results)

main_path = OUTPUT_DIR / "tcia_seg_sop_reference_report.csv"
frame_path = OUTPUT_DIR / "tcia_seg_frame_reference_report.csv"
segment_path = OUTPUT_DIR / "tcia_seg_segment_metadata_report.csv"

main_report.to_csv(main_path, index=False)
frame_report.to_csv(frame_path, index=False)
segment_report.to_csv(segment_path, index=False)


# --------------------------------------------------
# STEP 5: SUMMARY
# --------------------------------------------------
print("\n" + "=" * 70)
print("SCRIPT 36 AUDIT SUMMARY")
print("=" * 70)

print("SEG files processed:", len(main_report))
print("Successful SEG audits:", (main_report["error"] == "").sum())
print("Total frame-reference records:", len(frame_report))
print("Total segment metadata records:", len(segment_report))

if not main_report.empty and "references_missing_locally" in main_report:
    print(
        "Total missing SOP references:",
        main_report["references_missing_locally"].sum()
    )
    print(
        "Total wrong-series references:",
        main_report["references_in_wrong_series"].sum()
    )
    print(
        "Total frames without references:",
        main_report["frames_without_references"].sum()
    )

print("\nFIRST 10 SEG RESULTS")
print(main_report.head(10).to_string(index=False))

print("\nREPORTS SAVED:")
print(main_path)
print(frame_path)
print(segment_path)

print("\nSCRIPT 36 COMPLETED")
