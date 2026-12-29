
from pathlib import Path
import json
import numpy as np
import pandas as pd
from collections import Counter

# ============================================================
# STEP 21A — AAM-MIL PATIENT BAG INPUT AUDIT
# READ ONLY: DOES NOT MODIFY DATA OR EXISTING RESULTS
# ============================================================

ROOT = Path(__file__).resolve().parent

BAG_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step06_primary_cohort_v2"
    / "patient_bags"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step21_aam_mil"
    / "step21a_input_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "step21a_array_inventory.csv"
JSON_PATH = OUTPUT_DIR / "step21a_audit_summary.json"

MASK_TERMS = [
    "mask", "seg", "label", "roi", "organ",
    "pancreas", "liver", "anatom", "region"
]

IMAGE_TERMS = [
    "image", "volume", "ct", "slice", "pixel",
    "voxel", "scan"
]

SPATIAL_TERMS = [
    "spacing", "origin", "direction", "affine",
    "position", "coordinate", "spacing",
    "location", "z_position"
]

FEATURE_TERMS = [
    "feature", "embedding", "descriptor",
    "vector", "representation"
]


def classify_key(key, array):
    key_lower = key.lower()
    ndim = array.ndim

    if any(term in key_lower for term in MASK_TERMS):
        return "POSSIBLE_ANATOMICAL_MASK_OR_ROI"

    if any(term in key_lower for term in SPATIAL_TERMS):
        return "POSSIBLE_SPATIAL_METADATA"

    if any(term in key_lower for term in IMAGE_TERMS):
        return "POSSIBLE_IMAGE_OR_VOLUME"

    if any(term in key_lower for term in FEATURE_TERMS):
        return "POSSIBLE_FEATURE_OR_EMBEDDING"

    if ndim >= 3:
        return "MULTIDIMENSIONAL_ARRAY_REQUIRES_INSPECTION"

    if ndim == 2:
        return "TWO_DIMENSIONAL_ARRAY_REQUIRES_INSPECTION"

    if ndim == 1:
        return "ONE_DIMENSIONAL_ARRAY_OR_METADATA"

    return "SCALAR_OR_METADATA"


def safe_statistics(array):
    result = {}

    if array.size == 0:
        return result

    if np.issubdtype(array.dtype, np.number):
        finite = array[np.isfinite(array)]

        if finite.size:
            result["min"] = float(np.min(finite))
            result["max"] = float(np.max(finite))
            result["mean"] = float(np.mean(finite))

            if finite.size <= 100000:
                result["unique_values_sample"] = [
                    str(x) for x in np.unique(finite)[:20]
                ]

    return result


def main():
    print("=" * 70)
    print("STEP 21A — AAM-MIL PATIENT BAG INPUT AUDIT")
    print("=" * 70)

    print(f"Project root : {ROOT}")
    print(f"Bag directory: {BAG_DIR}")
    print(f"Output       : {OUTPUT_DIR}")

    if not BAG_DIR.exists():
        raise FileNotFoundError(
            f"Patient bag directory not found: {BAG_DIR}"
        )

    files = sorted(BAG_DIR.glob("*.npz"))

    print(f"\nNPZ files discovered: {len(files)}")

    if not files:
        raise RuntimeError("No NPZ patient bags found.")

    inventory = []
    file_summaries = []
    errors = []

    for index, file_path in enumerate(files, start=1):
        print(
            f"\n[{index}/{len(files)}] "
            f"Inspecting {file_path.name}"
        )

        file_info = {
            "file": file_path.name,
            "file_size_mb": round(
                file_path.stat().st_size / (1024 ** 2), 3
            ),
            "keys": [],
            "array_count": 0,
            "error": None
        }

        try:
            with np.load(file_path, allow_pickle=False) as data:

                for key in data.files:
                    array = data[key]

                    category = classify_key(key, array)

                    row = {
                        "file": file_path.name,
                        "key": key,
                        "shape": str(array.shape),
                        "ndim": array.ndim,
                        "dtype": str(array.dtype),
                        "size": int(array.size),
                        "category": category
                    }

                    row.update(safe_statistics(array))

                    inventory.append(row)

                    file_info["keys"].append({
                        "key": key,
                        "shape": list(array.shape),
                        "ndim": array.ndim,
                        "dtype": str(array.dtype),
                        "category": category
                    })

                    print(
                        f"  {key:30s} "
                        f"shape={str(array.shape):20s} "
                        f"dtype={str(array.dtype):12s} "
                        f"{category}"
                    )

                file_info["array_count"] = len(data.files)

        except Exception as exc:
            file_info["error"] = str(exc)

            errors.append({
                "file": file_path.name,
                "error": str(exc)
            })

            print(f"  ERROR: {exc}")

        file_summaries.append(file_info)

    df = pd.DataFrame(inventory)
    df.to_csv(CSV_PATH, index=False)

    category_counts = Counter(
        row["category"] for row in inventory
    )

    key_counts = Counter(
        row["key"] for row in inventory
    )

    summary = {
        "step": "21A",
        "status": "COMPLETED",
        "read_only": True,
        "patient_bag_directory": str(BAG_DIR),
        "npz_files_discovered": len(files),
        "successfully_inspected": (
            len(files) - len(errors)
        ),
        "failed_files": len(errors),
        "total_arrays": len(inventory),
        "category_counts": dict(category_counts),
        "common_keys": dict(key_counts),
        "errors": errors,
        "file_summaries": file_summaries,
        "interpretation_warning": (
            "Array names and dimensions are preliminary clues. "
            "They do not establish that an array is a true CT volume, "
            "anatomical segmentation mask, or clinically meaningful ROI."
        )
    }

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 70)
    print("STEP 21A SUMMARY")
    print("=" * 70)

    print(f"NPZ files       : {len(files)}")
    print(f"Inspected       : {len(files) - len(errors)}")
    print(f"Failed          : {len(errors)}")
    print(f"Arrays inspected: {len(inventory)}")

    print("\nARRAY CATEGORY COUNTS")

    for category, count in category_counts.most_common():
        print(f"{category:45s}: {count}")

    print("\nOUTPUT FILES")
    print(f"CSV : {CSV_PATH}")
    print(f"JSON: {JSON_PATH}")

    if errors:
        print("\nWARNING: Some files could not be inspected.")
        print("Review the error list before proceeding.")

    print("\nSTEP 21A COMPLETED")


if __name__ == "__main__":
    main()
