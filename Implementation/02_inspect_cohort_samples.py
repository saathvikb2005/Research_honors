
from pathlib import Path
import pandas as pd
import nibabel as nib

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

df = pd.read_csv(MANIFEST)

for cohort in ["CPTAC-PDA", "MSD", "TCIA-Pancreas-CT"]:

    print("\n" + "=" * 65)
    print("COHORT:", cohort)
    print("=" * 65)

    subset = df[df["cohort"] == cohort]

    print("Patient count:", len(subset))

    row = subset.iloc[0]

    for column in [
        "patient_id",
        "label",
        "ct_path",
        "pancreas_mask_path",
        "dicom_directory",
        "dicom_file_count",
        "ct_format",
        "pancreas_mask_format"
    ]:
        value = row[column]
        print(f"{column}: {value}")

    print("\n--- Path checks ---")

    for column in [
        "ct_path",
        "pancreas_mask_path",
        "dicom_directory"
    ]:
        value = row[column]

        if pd.notna(value) and str(value).strip():
            path = Path(str(value))
            print(column, "exists:", path.exists())

            if path.is_file():
                print("  File size:", round(path.stat().st_size / (1024**2), 2), "MB")

                if path.name.endswith((".nii", ".nii.gz")):
                    image = nib.load(str(path))
                    print("  Shape:", image.shape)
                    print("  Affine:")
                    print(image.affine)

            elif path.is_dir():
                print("  DICOM files:", len(list(path.glob("*.dcm"))))

print("\nCOHORT SAMPLE INSPECTION COMPLETE")
