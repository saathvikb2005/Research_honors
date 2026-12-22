
import json
import csv
from pathlib import Path

import nibabel as nib
import numpy as np


DATASET_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

OUTPUT_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results\dataset_audit"
)


def get_nifti_files(folder):
    """Return actual NIfTI files, excluding macOS metadata."""
    return sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and not p.name.startswith("._")
        and (p.name.endswith(".nii") or p.name.endswith(".nii.gz"))
    )


def main():
    json_path = DATASET_ROOT / "dataset.json"

    if not json_path.exists():
        raise FileNotFoundError(
            f"dataset.json not found: {json_path}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with json_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    print("=" * 65)
    print("MSD TASK07 PANCREAS — DATASET AUDIT")
    print("=" * 65)
    print("Dataset:", metadata.get("name"))
    print("Modality:", metadata.get("modality"))
    print("Labels:", metadata.get("labels"))
    print("Declared training cases:", metadata.get("numTraining"))
    print("Declared test cases:", metadata.get("numTest"))

    images_dir = DATASET_ROOT / "imagesTr"
    labels_dir = DATASET_ROOT / "labelsTr"
    test_dir = DATASET_ROOT / "imagesTs"

    image_files = get_nifti_files(images_dir)
    label_files = get_nifti_files(labels_dir)
    test_files = get_nifti_files(test_dir)

    image_map = {p.name: p for p in image_files}
    label_map = {p.name: p for p in label_files}

    print("\nFiles found")
    print("Training images:", len(image_files))
    print("Training labels:", len(label_files))
    print("Test images:", len(test_files))

    missing_labels = sorted(set(image_map) - set(label_map))
    orphan_labels = sorted(set(label_map) - set(image_map))

    print("Images without matching labels:", len(missing_labels))
    print("Labels without matching images:", len(orphan_labels))

    report_path = OUTPUT_DIR / "task07_volume_audit.csv"

    fields = [
        "filename", "kind", "shape", "voxel_spacing_mm",
        "orientation_codes", "dtype", "min_value",
        "max_value", "mean_value", "unique_labels",
        "voxel_counts", "status", "error"
    ]

    rows = []

    def inspect(path, kind):
        row = {
            "filename": path.name,
            "kind": kind,
            "shape": "",
            "voxel_spacing_mm": "",
            "orientation_codes": "",
            "dtype": "",
            "min_value": "",
            "max_value": "",
            "mean_value": "",
            "unique_labels": "",
            "voxel_counts": "",
            "status": "OK",
            "error": "",
        }

        try:
            image = nib.load(str(path))

            row["shape"] = str(image.shape)
            row["voxel_spacing_mm"] = str(
                tuple(
                    round(float(x), 4)
                    for x in image.header.get_zooms()[:3]
                )
            )
            row["orientation_codes"] = str(
                nib.aff2axcodes(image.affine)
            )
            row["dtype"] = str(image.get_data_dtype())

            # Inspect headers for test images without loading
            # the complete volume into RAM.
            if kind == "test_image":
                rows.append(row)
                return

            data = np.asanyarray(image.dataobj)

            if kind == "label":
                values, counts = np.unique(
                    data, return_counts=True
                )
                row["unique_labels"] = str(values.tolist())
                row["voxel_counts"] = str({
                    str(v): int(c)
                    for v, c in zip(values, counts)
                })
            else:
                finite = data[np.isfinite(data)]
                if finite.size:
                    row["min_value"] = float(finite.min())
                    row["max_value"] = float(finite.max())
                    row["mean_value"] = float(finite.mean())

        except Exception as exc:
            row["status"] = "ERROR"
            row["error"] = repr(exc)
            print(f"\nERROR: {path.name}: {exc}")

        rows.append(row)

    for index, path in enumerate(image_files, start=1):
        print(
            f"\rInspecting training image {index}/{len(image_files)}",
            end="", flush=True
        )
        inspect(path, "image")

    print()

    for index, path in enumerate(label_files, start=1):
        print(
            f"\rInspecting label {index}/{len(label_files)}",
            end="", flush=True
        )
        inspect(path, "label")

    print()

    for index, path in enumerate(test_files, start=1):
        print(
            f"\rInspecting test image {index}/{len(test_files)}",
            end="", flush=True
        )
        inspect(path, "test_image")

    print()

    with report_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    errors = [r for r in rows if r["status"] != "OK"]

    print("\nAudit complete.")
    print("CSV report:", report_path)
    print("Missing label matches:", missing_labels[:10])
    print("Orphan labels:", orphan_labels[:10])
    print("Files with errors:", len(errors))

    if len(image_files) != metadata.get("numTraining"):
        print("WARNING: Training image count differs from dataset.json.")

    if len(test_files) != metadata.get("numTest"):
        print("WARNING: Test image count differs from dataset.json.")


if __name__ == "__main__":
    main()
