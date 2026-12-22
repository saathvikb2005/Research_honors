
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


def valid_nifti_files(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.name.lower().endswith((".nii", ".nii.gz"))
        and not p.name.startswith("._")
    )


def get_stem(path):
    name = path.name
    if name.lower().endswith(".nii.gz"):
        return name[:-7]
    return name[:-4]


sets = {}
records = []

for name, folder in FOLDERS.items():

    files = valid_nifti_files(folder)
    ids = {get_stem(p) for p in files}
    sets[name] = ids

    hidden = [
        p.name for p in folder.iterdir()
        if p.is_file() and p.name.startswith("._")
    ]

    print(f"\n{name}")
    print("Valid NIfTI files:", len(files))
    print("AppleDouble files:", len(hidden))
    print("Other files:", sum(
        1 for p in folder.iterdir()
        if p.is_file()
        and not p.name.lower().endswith((".nii", ".nii.gz"))
        and not p.name.startswith("._")
    ))

    for case_id in sorted(ids):
        records.append({
            "folder": name,
            "case_id": case_id
        })


# Image-label matching
train_images = sets["imagesTr"]
train_labels = sets["labelsTr"]
test_images = sets["imagesTs"]

missing_labels = sorted(train_images - train_labels)
extra_labels = sorted(train_labels - train_images)

print("\n" + "=" * 55)
print("CLEAN TASK07 AUDIT")
print("=" * 55)

print("Training images:", len(train_images))
print("Training labels:", len(train_labels))
print("Test images:", len(test_images))

print("Training images without labels:", len(missing_labels))
print("Labels without training images:", len(extra_labels))

if missing_labels:
    print("\nMissing label IDs:")
    print(missing_labels)

if extra_labels:
    print("\nExtra label IDs:")
    print(extra_labels)

print("\nTraining image-label matching:",
      "PASS" if train_images == train_labels else "REVIEW")

print("\nSaved case inventory.")

pd.DataFrame(records).to_csv(
    OUT / "task07_clean_case_inventory.csv",
    index=False
)

pd.DataFrame({
    "missing_labels": pd.Series(missing_labels),
    "extra_labels": pd.Series(extra_labels)
}).to_csv(
    OUT / "task07_image_label_mismatches.csv",
    index=False
)

print("\nScript 27 completed.")
