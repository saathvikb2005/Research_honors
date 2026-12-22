
from pathlib import Path
import csv

import nibabel as nib
import numpy as np

ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

OUTPUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\dataset_audit"
) / "task07_mask_summary.csv"


def main():
    label_dir = ROOT / "labelsTr"
    image_dir = ROOT / "imagesTr"

    label_files = sorted(
        p for p in label_dir.glob("*.nii*")
        if not p.name.startswith("._")
    )

    if not label_files:
        raise FileNotFoundError(
            f"No label volumes found in {label_dir}"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "case",
        "image_exists",
        "shape",
        "spacing_mm",
        "affine_match",
        "background_voxels",
        "pancreas_voxels",
        "class2_voxels",
        "pancreas_slices",
        "class2_slices",
        "class2_to_pancreas_ratio",
        "status",
        "error",
    ]

    rows = []

    for index, label_path in enumerate(label_files, start=1):
        case = label_path.name
        image_path = image_dir / case

        row = {
            "case": case,
            "image_exists": image_path.exists(),
            "shape": "",
            "spacing_mm": "",
            "affine_match": "",
            "background_voxels": "",
            "pancreas_voxels": "",
            "class2_voxels": "",
            "pancreas_slices": "",
            "class2_slices": "",
            "class2_to_pancreas_ratio": "",
            "status": "OK",
            "error": "",
        }

        try:
            label_nii = nib.load(str(label_path))
            label = np.asanyarray(label_nii.dataobj)

            row["shape"] = str(label.shape)
            row["spacing_mm"] = str(
                tuple(
                    round(float(v), 4)
                    for v in label_nii.header.get_zooms()[:3]
                )
            )

            if not image_path.exists():
                row["status"] = "MISSING_IMAGE"
                rows.append(row)
                continue

            image_nii = nib.load(str(image_path))

            row["affine_match"] = bool(
                np.allclose(
                    image_nii.affine,
                    label_nii.affine,
                    atol=1e-4,
                )
            )

            if image_nii.shape != label_nii.shape:
                row["status"] = "SHAPE_MISMATCH"

            values, counts = np.unique(
                label, return_counts=True
            )
            counts_by_label = {
                int(value): int(count)
                for value, count in zip(values, counts)
            }

            row["background_voxels"] = counts_by_label.get(0, 0)
            row["pancreas_voxels"] = counts_by_label.get(1, 0)
            row["class2_voxels"] = counts_by_label.get(2, 0)

            pancreas = label == 1
            class2 = label == 2

            row["pancreas_slices"] = int(
                np.count_nonzero(pancreas.sum(axis=(0, 1)))
            )
            row["class2_slices"] = int(
                np.count_nonzero(class2.sum(axis=(0, 1)))
            )

            pancreas_count = row["pancreas_voxels"]
            class2_count = row["class2_voxels"]

            if pancreas_count:
                row["class2_to_pancreas_ratio"] = round(
                    class2_count / pancreas_count, 4
                )

            if not row["affine_match"]:
                row["status"] = "AFFINE_MISMATCH"

        except Exception as exc:
            row["status"] = "ERROR"
            row["error"] = repr(exc)

        rows.append(row)

        if index % 25 == 0 or index == len(label_files):
            print(f"Audited {index}/{len(label_files)} masks")

    with OUTPUT.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\nAUDIT SUMMARY")
    print("Mask files:", len(rows))
    print("Successful:", sum(r["status"] == "OK" for r in rows))
    print("Errors:", sum(r["status"] == "ERROR" for r in rows))
    print(
        "Shape mismatches:",
        sum(r["status"] == "SHAPE_MISMATCH" for r in rows),
    )
    print(
        "Affine mismatches:",
        sum(r["status"] == "AFFINE_MISMATCH" for r in rows),
    )
    print(
        "Missing images:",
        sum(r["status"] == "MISSING_IMAGE" for r in rows),
    )

    print("\nSaved report:", OUTPUT)


if __name__ == "__main__":
    main()
