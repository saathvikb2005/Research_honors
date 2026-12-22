
from pathlib import Path
import pandas as pd
import pydicom

# ============================================================
# SCRIPT 43: TCIA MANIFEST + PANCREAS SEG INTEGRATION
# ============================================================

print("=" * 72)
print("SCRIPT 43: TCIA ANNOTATION INTEGRATION")
print("=" * 72)

# -------------------- PATHS --------------------

PROJECT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    PROJECT / "results" / "cohort_phase"
    / "combined_cohort_manifest.csv"
)

AUDIT_DIR = (
    PROJECT / "results" / "pdac91_audit"
    / "control_cohort_audit"
)

MATCH_PATH = AUDIT_DIR / "tcia_ct_seg_series_matching_report.csv"
SEG_METADATA_PATH = AUDIT_DIR / "tcia_seg_metadata_audit.csv"

SEG_DIR = Path(
    r"D:\RESEARCH HONORS\DATASETS\TCIA_Pancreas_SEG"
    r"\Extracted\Pancreas-CT-SEG"
)

OUTPUT_DIR = PROJECT / "results" / "cohort_phase" / "script43"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_MANIFEST = OUTPUT_DIR / "integrated_cohort_manifest_v2.csv"
OUTPUT_AUDIT = OUTPUT_DIR / "tcia_annotation_mapping_audit.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "script43_summary.txt"

# -------------------- LOAD FILES --------------------

for path in [
    MANIFEST_PATH,
    MATCH_PATH,
    SEG_METADATA_PATH,
    SEG_DIR
]:
    if not path.exists():
        raise FileNotFoundError(f"Required path not found: {path}")

manifest = pd.read_csv(MANIFEST_PATH, dtype=str).fillna("")
match = pd.read_csv(MATCH_PATH, dtype=str).fillna("")
seg_meta = pd.read_csv(SEG_METADATA_PATH, dtype=str).fillna("")

print(f"Original manifest records: {len(manifest)}")
print(f"CT-SEG matching records: {len(match)}")
print(f"SEG metadata records: {len(seg_meta)}")

# -------------------- VALIDATE COLUMNS --------------------

required_manifest = {
    "patient_id", "cohort", "label",
    "ct_path", "pancreas_mask_path",
    "dicom_directory", "dicom_file_count"
}

required_match = {
    "seg_file", "seg_patient_id",
    "candidate_ct_series_uid", "matched_local_ct",
    "local_ct_patient_ids", "seg_frame_count",
    "seg_referenced_sop_count"
}

required_meta = {
    "file", "modality", "patient_id",
    "series_instance_uid", "referenced_series_uids",
    "number_of_frames", "error"
}

for name, df, required in [
    ("Manifest", manifest, required_manifest),
    ("Matching report", match, required_match),
    ("SEG metadata", seg_meta, required_meta)
]:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")

# -------------------- CHECK ORIGINAL MANIFEST --------------------

if len(manifest) != 171:
    raise ValueError(
        f"Expected 171 manifest records, found {len(manifest)}"
    )

if manifest["patient_id"].duplicated().any():
    duplicates = manifest.loc[
        manifest["patient_id"].duplicated(False), "patient_id"
    ].tolist()
    raise ValueError(f"Duplicate patient IDs in manifest: {duplicates}")

tcia_mask = manifest["cohort"].eq("TCIA-Pancreas-CT")
tcia = manifest.loc[tcia_mask].copy()

if len(tcia) != 80:
    raise ValueError(f"Expected 80 TCIA records, found {len(tcia)}")

# -------------------- CHECK REPORT COUNTS --------------------

if len(match) != 80 or len(seg_meta) != 80:
    raise ValueError("Expected exactly 80 rows in both audit reports.")

if match["seg_patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in matching report.")

if seg_meta["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in SEG metadata report.")

if match["seg_file"].duplicated().any():
    raise ValueError("Duplicate SEG filenames in matching report.")

# -------------------- CREATE LOOKUP TABLES --------------------

match_by_patient = match.set_index("seg_patient_id").to_dict("index")
meta_by_patient = seg_meta.set_index("patient_id").to_dict("index")

manifest_patients = set(tcia["patient_id"])
match_patients = set(match["seg_patient_id"])
meta_patients = set(seg_meta["patient_id"])

if manifest_patients != match_patients:
    raise ValueError(
        "TCIA manifest and matching report patient IDs do not match."
    )

if manifest_patients != meta_patients:
    raise ValueError(
        "TCIA manifest and SEG metadata patient IDs do not match."
    )

if set(match_by_patient) != manifest_patients:
    raise ValueError("Matching-report lookup does not cover all TCIA patients.")

if set(meta_by_patient) != manifest_patients:
    raise ValueError("SEG metadata lookup does not cover all TCIA patients.")

# -------------------- VERIFY EACH TCIA CASE --------------------

audit_rows = []
updated_rows = []

for _, row in tcia.iterrows():

    patient_id = row["patient_id"]
    match_row = match_by_patient[patient_id]
    meta_row = meta_by_patient[patient_id]

    seg_filename = match_row["seg_file"]
    seg_path = SEG_DIR / seg_filename
    ct_directory = Path(row["dicom_directory"])

    errors = []

    # CT directory
    if not ct_directory.is_dir():
        errors.append("CT directory missing")

    # SEG file
    if not seg_path.is_file():
        errors.append("SEG file missing")

    # Matching report
    if match_row["matched_local_ct"].strip().lower() != "true":
        errors.append("CT-series matching not successful")

    if match_row["local_ct_patient_ids"] != patient_id:
        errors.append("CT patient ID mismatch")

    # Patient identity was already verified by comparing the complete
    # manifest, matching-report, and SEG-metadata patient ID sets above.
    # seg_patient_id is the dictionary key and is not stored inside match_row.

    # SEG metadata report
    if meta_row["modality"] != "SEG":
        errors.append("SEG modality mismatch")

    # patient_id is the dictionary key and is not stored inside meta_row.
    # The complete patient ID sets were already compared above.

    if meta_row["error"].strip():
        errors.append("SEG metadata report contains an error")

    # Verify referenced CT series UID
    ct_series_uid = match_row["candidate_ct_series_uid"]
    referenced_series = [
        x.strip()
        for x in meta_row["referenced_series_uids"].split(";")
        if x.strip()
    ]

    if ct_series_uid not in referenced_series:
        errors.append("CT series UID absent from SEG references")

    if meta_row["file"] != seg_filename:
        errors.append("SEG filename mismatch between reports")

    # Read actual SEG DICOM metadata
    if seg_path.is_file():
        try:
            ds = pydicom.dcmread(
                str(seg_path),
                stop_before_pixels=True
            )

            if str(getattr(ds, "PatientID", "")) != patient_id:
                errors.append("Actual SEG DICOM PatientID mismatch")

            if str(getattr(ds, "Modality", "")) != "SEG":
                errors.append("Actual DICOM modality is not SEG")

            actual_frames = int(
                getattr(ds, "NumberOfFrames", 0)
            )

            reported_frames = int(meta_row["number_of_frames"])

            if actual_frames != reported_frames:
                errors.append("SEG frame count mismatch")

        except Exception as exc:
            errors.append(f"SEG DICOM read error: {exc}")

    # Build audit record
    audit_rows.append({
        "patient_id": patient_id,
        "seg_file": seg_filename,
        "ct_directory": str(ct_directory),
        "seg_path": str(seg_path),
        "ct_series_uid": ct_series_uid,
        "seg_series_uid": meta_row["series_instance_uid"],
        "ct_directory_exists": ct_directory.is_dir(),
        "seg_file_exists": seg_path.is_file(),
        "matched_local_ct": match_row["matched_local_ct"],
        "seg_frame_count": meta_row["number_of_frames"],
        "referenced_sop_count": match_row["seg_referenced_sop_count"],
        "status": "PASS" if not errors else "FAIL",
        "errors": " | ".join(errors)
    })

    if errors:
        print(f"FAIL: {patient_id}: {'; '.join(errors)}")
        continue

    # Update a copy of the manifest record
    updated = row.to_dict()

    # TCIA CT remains in its original DICOM directory.
    # Do not fabricate a NIfTI CT path.
    updated["ct_path"] = ""

    # Store the verified pancreas SEG DICOM path.
    updated["pancreas_mask_path"] = str(seg_path)

    # TCIA has no tumour segmentation in this resource.
    updated["tumor_mask_path"] = ""

    # Additional provenance fields
    updated["ct_format"] = "DICOM"
    updated["pancreas_mask_format"] = "DICOM_SEG"
    updated["ct_series_uid"] = ct_series_uid
    updated["seg_series_uid"] = meta_row["series_instance_uid"]
    updated["seg_file_name"] = seg_filename

    updated_rows.append(updated)

# -------------------- FINAL VALIDATION --------------------

audit_df = pd.DataFrame(audit_rows)

passed = int((audit_df["status"] == "PASS").sum())
failed = int((audit_df["status"] == "FAIL").sum())

print("\n" + "=" * 72)
print("SCRIPT 43 VALIDATION SUMMARY")
print("=" * 72)
print(f"TCIA cases examined: {len(audit_df)}")
print(f"Successful mappings: {passed}")
print(f"Failed mappings: {failed}")

audit_df.to_csv(OUTPUT_AUDIT, index=False)

# Never create a partially integrated manifest.
if failed != 0 or passed != 80:
    raise RuntimeError(
        "Integration stopped. Review the mapping audit CSV. "
        "No updated manifest was written."
    )

# Update only TCIA rows; preserve other cohort records.
updated_lookup = {
    row["patient_id"]: row for row in updated_rows
}

final_records = []

for _, row in manifest.iterrows():
    record = row.to_dict()

    if record["cohort"] == "TCIA-Pancreas-CT":
        record.update(updated_lookup[record["patient_id"]])

    final_records.append(record)

final_manifest = pd.DataFrame(final_records)

# Final cohort counts
cohort_counts = final_manifest.groupby(
    ["cohort", "label"]
).size()

final_manifest.to_csv(OUTPUT_MANIFEST, index=False)

summary = [
    "SCRIPT 43: TCIA ANNOTATION INTEGRATION",
    "=" * 50,
    f"Original manifest records: {len(manifest)}",
    f"Final manifest records: {len(final_manifest)}",
    f"TCIA mappings passed: {passed}",
    f"TCIA mappings failed: {failed}",
    "",
    "COHORT DISTRIBUTION:",
    cohort_counts.to_string(),
    "",
    f"Updated manifest: {OUTPUT_MANIFEST}",
    f"Mapping audit: {OUTPUT_AUDIT}",
]

OUTPUT_SUMMARY.write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print("\nOUTPUTS:")
print(OUTPUT_MANIFEST)
print(OUTPUT_AUDIT)
print(OUTPUT_SUMMARY)

print("\nSCRIPT 43 COMPLETED SUCCESSFULLY")
