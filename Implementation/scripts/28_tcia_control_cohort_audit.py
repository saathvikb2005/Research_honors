
from pathlib import Path
import pandas as pd

BASE = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-1 website\pancreas_ct"
)

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
)
OUT.mkdir(parents=True, exist_ok=True)

print("SCRIPT 28: TCIA CONTROL COHORT AUDIT")
print("=" * 60)
print("Dataset path:", BASE)

if not BASE.exists():
    raise FileNotFoundError(BASE)

# --------------------------------------------------
# 1. FILE INVENTORY
# --------------------------------------------------

all_files = [p for p in BASE.rglob("*") if p.is_file()]

dicom_files = [
    p for p in all_files
    if p.suffix.lower() == ".dcm"
]

nifti_files = [
    p for p in all_files
    if p.name.lower().endswith((".nii", ".nii.gz"))
]

csv_files = list(BASE.rglob("*.csv"))
excel_files = (
    list(BASE.rglob("*.xlsx"))
    + list(BASE.rglob("*.xls"))
)

print("\nFILE INVENTORY")
print("Total files:", len(all_files))
print("DICOM files:", len(dicom_files))
print("NIfTI files:", len(nifti_files))
print("CSV files:", len(csv_files))
print("Excel files:", len(excel_files))

# --------------------------------------------------
# 2. METADATA INSPECTION
# --------------------------------------------------

metadata_frames = []

print("\nMETADATA FILES")

for file in csv_files:
    try:
        df = pd.read_csv(file)
        print(f"\nCSV: {file.name}")
        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        metadata_frames.append({
            "file": str(file),
            "format": "CSV",
            "rows": len(df),
            "columns": ", ".join(map(str, df.columns))
        })

    except Exception as e:
        print("Could not read:", file, e)

for file in excel_files:
    try:
        sheets = pd.read_excel(file, sheet_name=None)

        print(f"\nEXCEL: {file.name}")

        for sheet_name, df in sheets.items():
            print("Sheet:", sheet_name)
            print("Rows:", len(df))
            print("Columns:", list(df.columns))

            metadata_frames.append({
                "file": str(file),
                "format": "Excel",
                "rows": len(df),
                "columns": ", ".join(map(str, df.columns))
            })

    except Exception as e:
        print("Could not read:", file, e)

# --------------------------------------------------
# 3. DICOM PATIENT/SERIES INVENTORY
# --------------------------------------------------

print("\nDICOM HEADER INSPECTION")

dicom_records = []

try:
    import pydicom

    for i, file in enumerate(dicom_files, 1):
        try:
            ds = pydicom.dcmread(
                str(file),
                stop_before_pixels=True,
                force=True
            )

            dicom_records.append({
                "file": str(file),
                "patient_id": str(
                    getattr(ds, "PatientID", "")
                ),
                "study_uid": str(
                    getattr(ds, "StudyInstanceUID", "")
                ),
                "series_uid": str(
                    getattr(ds, "SeriesInstanceUID", "")
                ),
                "modality": str(
                    getattr(ds, "Modality", "")
                ),
                "series_description": str(
                    getattr(ds, "SeriesDescription", "")
                ),
                "study_description": str(
                    getattr(ds, "StudyDescription", "")
                ),
                "slice_thickness": str(
                    getattr(ds, "SliceThickness", "")
                ),
            })

        except Exception as e:
            dicom_records.append({
                "file": str(file),
                "error": str(e)
            })

        if i % 500 == 0:
            print(f"Inspected {i}/{len(dicom_files)} DICOM files")

except ImportError:
    print("pydicom is not installed; header audit skipped.")

# --------------------------------------------------
# 4. SAVE REPORTS
# --------------------------------------------------

if metadata_frames:
    pd.DataFrame(metadata_frames).to_csv(
        OUT / "tcia_metadata_inventory.csv",
        index=False
    )

if dicom_records:
    dicom_df = pd.DataFrame(dicom_records)

    dicom_df.to_csv(
        OUT / "tcia_dicom_header_inventory.csv",
        index=False
    )

    if "patient_id" in dicom_df.columns:
        print(
            "\nUnique DICOM Patient IDs:",
            dicom_df["patient_id"].nunique()
        )

    if "series_uid" in dicom_df.columns:
        print(
            "Unique DICOM Series:",
            dicom_df["series_uid"].nunique()
        )

print("\nREPORT DIRECTORY:")
print(OUT)

print("\nSCRIPT 28 COMPLETED")

