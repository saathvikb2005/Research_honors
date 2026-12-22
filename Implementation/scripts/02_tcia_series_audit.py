
from pathlib import Path
import csv

import numpy as np
import pydicom


ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-1 website\pancreas_ct"
)
OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\dataset_audit"
    r"\tcia_series_audit.csv"
)


def value(ds, tag, default=None):
    return getattr(ds, tag, default)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = []

    patients = sorted(
        p for p in ROOT.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )

    for patient_index, patient in enumerate(patients, start=1):
        files = sorted(
            p for p in patient.rglob("*.dcm")
            if p.is_file() and not p.name.startswith("._")
        )

        records = []
        errors = []

        for path in files:
            try:
                ds = pydicom.dcmread(
                    str(path), stop_before_pixels=True, force=False
                )

                position = value(ds, "ImagePositionPatient")
                orientation = value(ds, "ImageOrientationPatient")

                records.append({
                    "file": path.name,
                    "series_uid": str(value(ds, "SeriesInstanceUID", "")),
                    "sop_class": str(value(ds, "SOPClassUID", "")),
                    "rows": value(ds, "Rows"),
                    "columns": value(ds, "Columns"),
                    "pixel_spacing": tuple(
                        float(x) for x in value(ds, "PixelSpacing", [])
                    ),
                    "orientation": tuple(
                        float(x) for x in orientation
                    ) if orientation is not None else None,
                    "position": tuple(
                        float(x) for x in position
                    ) if position is not None else None,
                    "slope": float(value(ds, "RescaleSlope", 1)),
                    "intercept": float(value(ds, "RescaleIntercept", 0)),
                    "instance": value(ds, "InstanceNumber"),
                })

            except Exception as exc:
                errors.append(f"{path.name}: {exc}")

        positions = [r["position"] for r in records]
        orientations = [r["orientation"] for r in records]

        valid_geometry = (
            len(records) > 0
            and all(p is not None for p in positions)
            and all(o is not None for o in orientations)
        )

        spacing_values = []
        unique_positions = 0

        if valid_geometry:
            # DICOM orientation defines the slice normal.
            orientation0 = np.asarray(orientations[0], dtype=float)
            normal = np.cross(orientation0[:3], orientation0[3:])
            norm = np.linalg.norm(normal)

            if norm > 0:
                normal /= norm
                projections = sorted(
                    float(np.dot(np.asarray(p), normal))
                    for p in positions
                )
                unique_projections = sorted(set(projections))
                unique_positions = len(unique_projections)

                if len(unique_projections) > 1:
                    diffs = np.diff(unique_projections)
                    spacing_values = [
                        float(x) for x in diffs if x > 1e-4
                    ]

        median_spacing = (
            float(np.median(spacing_values))
            if spacing_values else None
        )

        def distinct(field):
            return len({r[field] for r in records})

        results.append({
            "patient": patient.name,
            "files_found": len(files),
            "headers_read": len(records),
            "header_errors": len(errors),
            "series_uid_count": distinct("series_uid") if records else 0,
            "sop_class_count": distinct("sop_class") if records else 0,
            "rows_count": distinct("rows") if records else 0,
            "columns_count": distinct("columns") if records else 0,
            "pixel_spacing_count": distinct("pixel_spacing") if records else 0,
            "orientation_count": distinct("orientation") if records else 0,
            "slope_count": distinct("slope") if records else 0,
            "intercept_count": distinct("intercept") if records else 0,
            "slices_with_positions": sum(p is not None for p in positions),
            "unique_slice_positions": unique_positions,
            "median_slice_spacing_mm": median_spacing,
            "min_slice_spacing_mm": (
                min(spacing_values) if spacing_values else None
            ),
            "max_slice_spacing_mm": (
                max(spacing_values) if spacing_values else None
            ),
            "error_examples": " | ".join(errors[:3]),
        })

        print(
            f"\rPatient {patient_index}/{len(patients)}: "
            f"{patient.name} — {len(records)}/{len(files)} headers",
            end="", flush=True
        )

    print()

    fields = list(results[0].keys()) if results else []
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("Patients audited:", len(results))
    print("Total files:", sum(r["files_found"] for r in results))
    print("Total header errors:", sum(r["header_errors"] for r in results))
    print("Patients with multiple series UIDs:",
          sum(r["series_uid_count"] > 1 for r in results))
    print("Patients with inconsistent rows:",
          sum(r["rows_count"] > 1 for r in results))
    print("Patients with inconsistent columns:",
          sum(r["columns_count"] > 1 for r in results))
    print("Patients with inconsistent intensity slopes:",
          sum(r["slope_count"] > 1 for r in results))
    print("Patients with inconsistent intercepts:",
          sum(r["intercept_count"] > 1 for r in results))
    print("Saved report:", OUT)


if __name__ == "__main__":
    main()
