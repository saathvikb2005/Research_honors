
from pathlib import Path
import csv
from collections import Counter
import pydicom

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\TCIA_Pancreas_SEG"
    r"\Extracted\Pancreas-CT-SEG"
)

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUT / "tcia_seg_metadata_audit.csv"

print("=" * 70)
print("SCRIPT 34: TCIA DICOM SEGMENTATION METADATA AUDIT")
print("=" * 70)

# --------------------------------------------------
# CHECK INPUT
# --------------------------------------------------

if not ROOT.exists():
    raise FileNotFoundError(f"Segmentation folder not found: {ROOT}")

files = sorted(ROOT.glob("*.dcm"))

print("\nBASIC INFORMATION")
print("Segmentation files:", len(files))

if not files:
    raise RuntimeError("No DICOM files found.")

# --------------------------------------------------
# METADATA EXTRACTION
# --------------------------------------------------

rows = []

def collect_references(dataset):
    """Collect referenced series and SOP instance UIDs."""
    series_uids = set()
    sop_uids = set()

    def walk(ds):
        for element in ds:
            if element.VR == "SQ":
                for item in element.value:
                    walk(item)

            if element.keyword == "SeriesInstanceUID":
                if element.value:
                    series_uids.add(str(element.value))

            elif element.keyword == "ReferencedSOPInstanceUID":
                if element.value:
                    sop_uids.add(str(element.value))

    walk(dataset)
    return series_uids, sop_uids


for index, path in enumerate(files, 1):
    print(f"Inspecting {index}/{len(files)}: {path.name}")

    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)

        series_uids, sop_uids = collect_references(ds)

        rows.append({
            "file": path.name,
            "modality": str(getattr(ds, "Modality", "")),
            "sop_class_uid": str(getattr(ds, "SOPClassUID", "")),
            "patient_id": str(getattr(ds, "PatientID", "")),
            "study_instance_uid": str(
                getattr(ds, "StudyInstanceUID", "")
            ),
            "series_instance_uid": str(
                getattr(ds, "SeriesInstanceUID", "")
            ),
            "number_of_frames": str(
                getattr(ds, "NumberOfFrames", "")
            ),
            "referenced_series_uids": ";".join(
                sorted(series_uids)
            ),
            "referenced_sop_count": len(sop_uids),
            "error": ""
        })

    except Exception as exc:
        rows.append({
            "file": path.name,
            "modality": "",
            "sop_class_uid": "",
            "patient_id": "",
            "study_instance_uid": "",
            "series_instance_uid": "",
            "number_of_frames": "",
            "referenced_series_uids": "",
            "referenced_sop_count": 0,
            "error": repr(exc)
        })

# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

fieldnames = [
    "file",
    "modality",
    "sop_class_uid",
    "patient_id",
    "study_instance_uid",
    "series_instance_uid",
    "number_of_frames",
    "referenced_series_uids",
    "referenced_sop_count",
    "error"
]

with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\nAUDIT SUMMARY")
print("Files inspected:", len(rows))
print("Successful reads:", sum(not r["error"] for r in rows))
print("Failed reads:", sum(bool(r["error"]) for r in rows))

print("\nMODALITY COUNTS")
print(Counter(r["modality"] for r in rows))

print("\nUNIQUE PATIENT IDs")
print(len({
    r["patient_id"] for r in rows if r["patient_id"]
}))

print("\nUNIQUE REFERENCED SERIES UIDs")
print(len({
    uid
    for r in rows
    for uid in r["referenced_series_uids"].split(";")
    if uid
}))

print("\nFIRST FIVE RECORDS")
for row in rows[:5]:
    print(row)

print("\nREPORT SAVED:")
print(CSV_PATH)

print("\nSCRIPT 34 COMPLETED")
