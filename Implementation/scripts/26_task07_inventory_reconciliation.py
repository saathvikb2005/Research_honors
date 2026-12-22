
from pathlib import Path
import pandas as pd

BASE = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\provenance_leakage_audit"
)
OUT.mkdir(parents=True, exist_ok=True)

FOLDERS = {
    "imagesTr": BASE / "imagesTr",
    "labelsTr": BASE / "labelsTr",
    "imagesTs": BASE / "imagesTs",
}

records = []

for folder_name, folder in FOLDERS.items():

    print(f"\n--- {folder_name} ---")
    print("Path:", folder)

    if not folder.exists():
        print("FOLDER NOT FOUND")
        continue

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file()
    )

    nii_files = [
        p for p in files
        if p.name.lower().endswith((".nii", ".nii.gz"))
    ]

    other_files = [
        p for p in files
        if p not in nii_files
    ]

    stems = [
        p.name.lower().replace(".nii.gz", "").replace(".nii", "")
        for p in nii_files
    ]

    duplicates = sorted({
        stem for stem in stems if stems.count(stem) > 1
    })

    print("Total files:", len(files))
    print("NIfTI files:", len(nii_files))
    print("Other files:", len(other_files))
    print("Duplicate NIfTI stems:", duplicates)

    for p in nii_files:
        records.append({
            "folder": folder_name,
            "filename": p.name,
            "normalized_stem": (
                p.name.lower()
                .replace(".nii.gz", "")
                .replace(".nii", "")
            )
        })

    if other_files:
        print("Other file examples:")
        for p in other_files[:10]:
            print(" ", p.name)

    if folder_name == "imagesTs":
        print("\nTest image filenames:")
        for p in nii_files:
            print(p.name)

df = pd.DataFrame(records)

report = OUT / "task07_inventory_report.csv"
df.to_csv(report, index=False)

print("\n===================================")
print("TASK07 INVENTORY RECONCILIATION")
print("===================================")

if not df.empty:
    print(df.groupby("folder").size())

print("\nSaved:", report)
print("Audit completed.")
