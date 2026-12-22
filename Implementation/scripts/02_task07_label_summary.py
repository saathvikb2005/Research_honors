
import ast
from pathlib import Path

import pandas as pd

report = Path(
    r"D:\RESEARCH HONORS\Implementation\results\dataset_audit"
    r"\task07_volume_audit.csv"
)

df = pd.read_csv(report)

images = df[df["kind"] == "image"].set_index("filename")
labels = df[df["kind"] == "label"].set_index("filename")

print("=" * 60)
print("TASK07 LABEL VALIDATION")
print("=" * 60)

print("\nLabel files:", len(labels))
print("Successfully inspected:", (labels["status"] == "OK").sum())

class_counts = {0: 0, 1: 0, 2: 0}
cancer_cases = 0
empty_masks = 0
invalid_label_files = []

for filename, row in labels.iterrows():
    if row["status"] != "OK":
        invalid_label_files.append(filename)
        continue

    try:
        values = ast.literal_eval(row["unique_labels"])
        counts = ast.literal_eval(row["voxel_counts"])

        for value in values:
            value = int(value)
            class_counts[value] = class_counts.get(value, 0) + 1

        if int(counts.get("2", 0)) > 0:
            cancer_cases += 1

        if all(int(v) == 0 for v in counts.values()):
            empty_masks += 1

    except Exception as exc:
        print("Could not parse:", filename, repr(exc))

print("\nCases containing each label class:")
print("Background (0):", class_counts.get(0, 0))
print("Pancreas (1):", class_counts.get(1, 0))
print("Cancer (2):", class_counts.get(2, 0))

print("\nTraining volumes containing cancer voxels:", cancer_cases)
print("All-background masks:", empty_masks)
print("Invalid label files:", len(invalid_label_files))

shape_mismatches = []
spacing_mismatches = []

for filename in sorted(set(images.index) & set(labels.index)):
    image_row = images.loc[filename]
    label_row = labels.loc[filename]

    if image_row["status"] != "OK" or label_row["status"] != "OK":
        continue

    if image_row["shape"] != label_row["shape"]:
        shape_mismatches.append(filename)

    try:
        image_spacing = ast.literal_eval(
            image_row["voxel_spacing_mm"]
        )
        label_spacing = ast.literal_eval(
            label_row["voxel_spacing_mm"]
        )

        if len(image_spacing) != len(label_spacing) or any(
            abs(float(a) - float(b)) > 0.01
            for a, b in zip(image_spacing, label_spacing)
        ):
            spacing_mismatches.append(filename)
    except Exception:
        spacing_mismatches.append(filename)

print("\nImage-label shape mismatches:", len(shape_mismatches))
print("Image-label spacing mismatches:", len(spacing_mismatches))

print("\nExample shape mismatches:", shape_mismatches[:10])
print("Example spacing mismatches:", spacing_mismatches[:10])
print("\nSummary complete.")
