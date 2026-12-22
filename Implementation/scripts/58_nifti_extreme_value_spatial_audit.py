from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage

BASE = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    BASE / "results" / "cohort_phase" /
    "script53_corrected" / "preprocessing_manifest.csv"
)

OUT = (
    BASE / "results" / "preprocessing" /
    "script58_nifti_extreme_value_spatial_audit"
)
OUT.mkdir(parents=True, exist_ok=True)


def load_mask(path):
    if not path or pd.isna(path) or str(path).strip() == "":
        return None

    p = Path(str(path))
    if not p.exists():
        return None

    img = nib.load(str(p))
    return np.asanyarray(img.dataobj) > 0


def boundary_fraction(mask):
    total = int(mask.sum())
    if total == 0:
        return np.nan

    boundary = np.zeros(mask.shape, dtype=bool)

    for axis in range(mask.ndim):
        first = [slice(None)] * mask.ndim
        last = [slice(None)] * mask.ndim
        first[axis] = 0
        last[axis] = -1

        boundary[tuple(first)] = True
        boundary[tuple(last)] = True

    return float(np.sum(mask & boundary) / total)


def component_summary(mask):
    if not np.any(mask):
        return {
            "component_count": 0,
            "largest_component_voxels": 0,
            "largest_component_fraction": 0.0
        }

    structure = ndimage.generate_binary_structure(3, 1)
    labels, count = ndimage.label(mask, structure=structure)

    sizes = np.bincount(labels.ravel())
    sizes = sizes[1:]

    largest = int(sizes.max()) if len(sizes) else 0
    total = int(mask.sum())

    return {
        "component_count": int(count),
        "largest_component_voxels": largest,
        "largest_component_fraction": (
            float(largest / total) if total else np.nan
        )
    }


def inspect_case(row):
    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])
    ct_path = Path(str(row["ct_path"]))

    result = {
        "patient_id": patient_id,
        "cohort": cohort,
        "ct_path": str(ct_path),
        "status": "ERROR",
        "error": ""
    }

    try:
        image = nib.load(str(ct_path))
        ct = image.get_fdata(dtype=np.float32)

        if ct.ndim != 3:
            raise ValueError(f"Expected 3D CT, got shape {ct.shape}")

        pancreas = load_mask(row.get("pancreas_mask_path"))
        tumour = load_mask(row.get("tumor_mask_path"))

        if pancreas is not None and pancreas.shape != ct.shape:
            raise ValueError("Pancreas mask shape mismatch")

        if tumour is not None and tumour.shape != ct.shape:
            raise ValueError("Tumour mask shape mismatch")

        extreme = ct < -1024.0
        extreme_count = int(extreme.sum())
        total = int(ct.size)

        result["shape"] = str(tuple(ct.shape))
        result["total_voxels"] = total
        result["extreme_voxels_below_minus1024"] = extreme_count
        result["extreme_fraction"] = float(extreme_count / total)
        result["minimum"] = float(np.min(ct))
        result["maximum"] = float(np.max(ct))

        # Count exact extreme values and identify the most frequent values.
        values, counts = np.unique(ct, return_counts=True)
        order = np.argsort(counts)[::-1][:15]

        result["top_values"] = ";".join(
            f"{values[i]}:{counts[i]}" for i in order
        )

        # Spatial boundary analysis.
        result["extreme_boundary_fraction"] = boundary_fraction(extreme)

        # Distribution along the third array axis.
        slice_counts = extreme.sum(axis=(0, 1))
        result["slices_with_extreme_values"] = int(
            np.count_nonzero(slice_counts)
        )
        result["max_extreme_voxels_in_one_slice"] = int(
            slice_counts.max()
        )
        result["median_extreme_voxels_per_slice"] = float(
            np.median(slice_counts)
        )

        nonzero_slices = np.where(slice_counts > 0)[0]
        result["first_extreme_slice"] = (
            int(nonzero_slices[0]) if len(nonzero_slices) else -1
        )
        result["last_extreme_slice"] = (
            int(nonzero_slices[-1]) if len(nonzero_slices) else -1
        )

        # Connected components.
        result.update(component_summary(extreme))

        # Annotation overlap.
        if pancreas is not None:
            pancreas_count = int(pancreas.sum())
            overlap = int(np.sum(extreme & pancreas))

            result["pancreas_voxels"] = pancreas_count
            result["extreme_pancreas_overlap_voxels"] = overlap
            result["extreme_fraction_of_pancreas"] = (
                float(overlap / pancreas_count)
                if pancreas_count else np.nan
            )
        else:
            result["pancreas_voxels"] = np.nan
            result["extreme_pancreas_overlap_voxels"] = np.nan
            result["extreme_fraction_of_pancreas"] = np.nan

        if tumour is not None:
            tumour_count = int(tumour.sum())
            overlap = int(np.sum(extreme & tumour))

            result["tumour_voxels"] = tumour_count
            result["extreme_tumour_overlap_voxels"] = overlap
            result["extreme_fraction_of_tumour"] = (
                float(overlap / tumour_count)
                if tumour_count else np.nan
            )
        else:
            result["tumour_voxels"] = np.nan
            result["extreme_tumour_overlap_voxels"] = np.nan
            result["extreme_fraction_of_tumour"] = np.nan

        result["status"] = "PASS"

        del ct, extreme, values, counts

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def main():
    print("=" * 75)
    print("SCRIPT 58 - NIFTI EXTREME VALUE SPATIAL AUDIT")
    print("=" * 75)

    manifest = pd.read_csv(MANIFEST)

    nifti = manifest[
        manifest["cohort"].isin(["CPTAC-PDA", "MSD"])
    ].copy()

    results = []

    for i, (_, row) in enumerate(nifti.iterrows(), start=1):
        print(
            f"[{i}/{len(nifti)}] "
            f"{row['patient_id']} | {row['cohort']}"
        )
        results.append(inspect_case(row))

    df = pd.DataFrame(results)

    df.to_csv(
        OUT / "script58_extreme_value_case_audit.csv",
        index=False
    )

    successful = df[df["status"] == "PASS"]

    summary = (
        successful.groupby("cohort")
        .agg(
            cases=("patient_id", "count"),
            median_extreme_fraction=("extreme_fraction", "median"),
            min_extreme_fraction=("extreme_fraction", "min"),
            max_extreme_fraction=("extreme_fraction", "max"),
            median_boundary_fraction=("extreme_boundary_fraction", "median"),
            cases_with_extreme_values=(
                "extreme_voxels_below_minus1024",
                lambda x: int((x > 0).sum())
            ),
            total_extreme_voxels=(
                "extreme_voxels_below_minus1024", "sum"
            ),
            total_pancreas_overlap=(
                "extreme_pancreas_overlap_voxels", "sum"
            ),
            total_tumour_overlap=(
                "extreme_tumour_overlap_voxels", "sum"
            )
        )
        .reset_index()
    )

    summary.to_csv(
        OUT / "script58_cohort_summary.csv",
        index=False
    )

    review = successful[
        (successful["extreme_fraction"] > 0)
        | (successful["status"] != "PASS")
    ].copy()

    review.to_csv(
        OUT / "script58_cases_with_extreme_values.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("SCRIPT 58 SUMMARY")
    print("=" * 75)

    print("Total cases:", len(df))
    print("Successful:", int((df["status"] == "PASS").sum()))
    print("Errors:", int((df["status"] != "PASS").sum()))

    print("\nCohort summary:")
    print(summary.to_string(index=False))

    print("\nCases with values below -1024:")
    print(int((successful["extreme_voxels_below_minus1024"] > 0).sum()))

    print("\nOutput directory:")
    print(OUT)

    print("\nNOTE:")
    print("Extreme values are flagged for investigation only.")
    print("No values were clipped, replaced, or modified.")
    print("Connected components are computed in voxel space.")
    print("This audit does not automatically classify padding.")


if __name__ == "__main__":
    main()
