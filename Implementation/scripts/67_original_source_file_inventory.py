from pathlib import Path
import pandas as pd
import json
from collections import Counter
from datetime import datetime

BASE = Path(r"D:\RESEARCH HONORS\Implementation")

ROOTS = [
    Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91"),
    Path(r"D:\RESEARCH HONORS\DATASETS\DATASET-1 website"),
    Path(r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"),
    Path(r"D:\FINAL_PROJECT\DATASETS"),
]

MANIFEST = (
    BASE / "results" / "cohort_phase" /
    "script53_corrected" / "preprocessing_manifest.csv"
)

OUT = (
    BASE / "results" / "preprocessing" /
    "script67_original_source_file_inventory"
)
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("SCRIPT 67 - ORIGINAL SOURCE FILE INVENTORY")
print("=" * 76)

manifest = pd.read_csv(MANIFEST, dtype=str)
positive = manifest[
    manifest["cohort"].isin(["CPTAC-PDA", "MSD"])
].copy()

patient_ids = set(positive["patient_id"].dropna().str.lower())

extensions = {
    ".dcm": "DICOM",
    ".nii": "NIFTI",
    ".gz": "GZIP_OR_NIFTI",
    ".zip": "ZIP_ARCHIVE",
    ".tar": "TAR_ARCHIVE",
    ".7z": "7Z_ARCHIVE",
    ".json": "JSON_METADATA",
    ".csv": "CSV_METADATA",
    ".txt": "TEXT_RECORD",
    ".log": "LOG",
    ".xml": "XML_METADATA",
    ".xlsx": "EXCEL_METADATA",
}

records = []
errors = []
patient_matches = []

for root in ROOTS:
    print(f"\nScanning: {root}")

    if not root.exists():
        print("  ROOT NOT FOUND")
        errors.append({
            "root": str(root),
            "error": "ROOT_NOT_FOUND"
        })
        continue

    count = 0

    for path in root.rglob("*"):
        try:
            if not path.is_file():
                continue

            count += 1
            ext = path.suffix.lower()

            if ext not in extensions:
                continue

            name_lower = path.name.lower()
            parent_lower = str(path.parent).lower()

            matched_ids = [
                pid for pid in patient_ids
                if pid in name_lower or pid in parent_lower
            ]

            record = {
                "root": str(root),
                "file_path": str(path),
                "file_name": path.name,
                "extension": ext,
                "file_type": extensions[ext],
                "size_bytes": path.stat().st_size,
                "patient_id_matches": ";".join(matched_ids),
                "patient_match_count": len(matched_ids),
            }

            records.append(record)

            if matched_ids:
                patient_matches.append(record)

        except Exception as exc:
            errors.append({
                "root": str(root),
                "path": str(path),
                "error": str(exc)
            })

    print(f"  Files visited: {count}")

df = pd.DataFrame(records)
matches = pd.DataFrame(patient_matches)

if not df.empty:
    df.to_csv(
        OUT / "script67_file_inventory.csv",
        index=False
    )

if not matches.empty:
    matches.to_csv(
        OUT / "script67_patient_identifier_file_matches.csv",
        index=False
    )

type_counts = (
    df["file_type"].value_counts().to_dict()
    if not df.empty else {}
)

summary = {
    "script": 67,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "positive_manifest_patients": len(patient_ids),
    "roots_scanned": [str(p) for p in ROOTS],
    "files_catalogued": len(df),
    "patient_identifier_file_matches": len(matches),
    "file_type_counts": type_counts,
    "errors": errors,
    "limitations": [
        "Filename matching does not establish patient identity by itself.",
        "Archive contents are not extracted by this inventory.",
        "No image pixels or masks are read or modified.",
        "Absence from searched folders does not prove global unavailability."
    ]
}

with open(
    OUT / "script67_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

report = [
    "SCRIPT 67 - ORIGINAL SOURCE FILE INVENTORY",
    "=" * 60,
    f"Positive manifest patients: {len(patient_ids)}",
    f"Files catalogued: {len(df)}",
    f"Patient-identifier file matches: {len(matches)}",
    "",
    "FILE TYPE COUNTS"
]

for key, value in type_counts.items():
    report.append(f"{key}: {value}")

report += [
    "",
    "ROOT SCAN ERRORS",
    str(len(errors)),
    "",
    "IMPORTANT LIMITATIONS",
    "- Filename matches are candidate links, not verified identity.",
    "- Archives were inventoried, not extracted.",
    "- No images or masks were modified.",
    "- Search was limited to the specified roots."
]

(OUT / "script67_audit_report.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "\n".join(report))
print("\nOutput directory:")
print(OUT)
print("\nSCRIPT 67 COMPLETED")