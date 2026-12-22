
from pathlib import Path
import pandas as pd
import pydicom
from collections import defaultdict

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

AUDIT_CSV = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
    r"\tcia_seg_metadata_audit.csv"
)

OUTPUT_DIR = AUDIT_CSV.parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# STEP 1: SCAN LOCAL CT DICOM FILES
# --------------------------------------------------
print("=" * 70)
print("SCRIPT 35: TCIA CT-SEG MATCHING AUDIT")
print("=" * 70)

ct_series = defaultdict(set)
ct_patients = defaultdict(set)
ct_file_count = 0

print("\nScanning local CT DICOM files...")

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

        series_uid = str(
            getattr(ds, "SeriesInstanceUID", "")
        ).strip()

        sop_uid = str(
            getattr(ds, "SOPInstanceUID", "")
        ).strip()

        patient_id = str(
            getattr(ds, "PatientID", "")
        ).strip()

        if series_uid and sop_uid:
            ct_series[series_uid].add(sop_uid)
            ct_patients[series_uid].add(patient_id)
            ct_file_count += 1

    except Exception:
        continue

print("CT DICOM files indexed:", ct_file_count)
print("Unique CT Series UIDs:", len(ct_series))

# --------------------------------------------------
# STEP 2: READ SCRIPT 34 REPORT
# --------------------------------------------------
df = pd.read_csv(AUDIT_CSV)

results = []

# --------------------------------------------------
# STEP 3: MATCH SEG REFERENCED SERIES TO CT
# --------------------------------------------------
print("\nMatching SEG references with local CT series...")

for _, row in df.iterrows():

    seg_series_uid = str(row["series_instance_uid"])

    references = str(
        row["referenced_series_uids"]
    ).split(";")

    # Exclude the SEG object's own Series UID.
    candidate_ct_uids = [
        uid.strip()
        for uid in references
        if uid.strip() and uid.strip() != seg_series_uid
    ]

    for candidate_uid in candidate_ct_uids:

        matched = candidate_uid in ct_series

        results.append({
            "seg_file": row["file"],
            "seg_patient_id": row["patient_id"],
            "candidate_ct_series_uid": candidate_uid,
            "matched_local_ct": matched,
            "local_ct_sop_count": (
                len(ct_series[candidate_uid])
                if matched else 0
            ),
            "local_ct_patient_ids": (
                ";".join(sorted(ct_patients[candidate_uid]))
                if matched else ""
            ),
            "seg_frame_count": row["number_of_frames"],
            "seg_referenced_sop_count": (
                row["referenced_sop_count"]
            )
        })

# --------------------------------------------------
# STEP 4: SAVE REPORT
# --------------------------------------------------
report = pd.DataFrame(results)

output_file = (
    OUTPUT_DIR / "tcia_ct_seg_series_matching_report.csv"
)

report.to_csv(output_file, index=False)

# --------------------------------------------------
# STEP 5: SUMMARY
# --------------------------------------------------
print("\n" + "=" * 70)
print("MATCHING SUMMARY")
print("=" * 70)

print("SEG files:", len(df))
print("Candidate CT references:", len(report))

if not report.empty:
    print(
        "Matched CT series:",
        report["matched_local_ct"].sum()
    )

    print(
        "Unmatched CT references:",
        (~report["matched_local_ct"]).sum()
    )

    print(
        "Unique matched CT series:",
        report.loc[
            report["matched_local_ct"],
            "candidate_ct_series_uid"
        ].nunique()
    )

print("\nFIRST 10 MATCHING RESULTS")
print(report.head(10).to_string(index=False))

print("\nREPORT SAVED:")
print(output_file)

print("\nSCRIPT 35 COMPLETED")
