
from pathlib import Path
import os
import json
import re
import hashlib
import numpy as np
import pandas as pd

# ============================================================
# STEP 21Z - PREPROCESSING PROVENANCE AUDIT
#
# Read-only audit:
# 1. Locate preprocessing configuration.
# 2. Inspect configuration contents.
# 3. Inspect preprocessing source-code references.
# 4. Inspect metadata retained in patient NPZ bags.
# 5. Check whether geometry/intensity provenance is preserved.
#
# No training, normalization, harmonization, or data changes.
# ============================================================

PROJECT_ROOT = Path(r"D:\RESEARCH HONORS")
IMPLEMENTATION_ROOT = PROJECT_ROOT / "Implementation"

BAG_DIR = (
    IMPLEMENTATION_ROOT /
    "results/model_development/"
    "step06_primary_cohort_v2/patient_bags"
)

OUT = (
    IMPLEMENTATION_ROOT /
    "results/model_development/"
    "step21_aam_mil/step21z_preprocessing_provenance_audit"
)

CONFIG_NAME = "preprocessing_configuration_v1.json"

OUT.mkdir(parents=True, exist_ok=True)

KEYWORDS = [
    "rescale_slope",
    "rescale_intercept",
    "rescale slope",
    "rescale intercept",
    "pixelspacing",
    "pixel_spacing",
    "slicethickness",
    "slice_thickness",
    "spacing",
    "orientation",
    "patientposition",
    "patient_position",
    "hu",
    "hounsfield",
    "window",
    "windowcenter",
    "window_center",
    "windowwidth",
    "window_width",
    "clip",
    "normalize",
    "normalise",
    "percentile",
    "minmax",
    "ras",
    "resize",
    "resample",
    "interpolation",
    "dicom",
    "nifti",
    "mask",
    "segmentation",
    "sopinstanceuid",
    "sop_instance_uid"
]

# ============================================================
# 1. HELPERS
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

def safe_json_read(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f), None
    except Exception as exc:
        return None, str(exc)

def flatten_json(obj, prefix=""):
    rows = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            new_key = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(flatten_json(value, new_key))

    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            new_key = f"{prefix}[{i}]"
            rows.extend(flatten_json(value, new_key))

    else:
        rows.append({
            "parameter": prefix,
            "value": repr(obj)
        })

    return rows

def decode_npz_string(value):
    arr = np.asarray(value)

    if arr.size == 1:
        value = arr.reshape(-1)[0]

        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")

        return str(value)

    return str(value)

def print_section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

# ============================================================
# 2. LOCATE PREPROCESSING CONFIGURATION
# ============================================================

print_section("STEP 21Z - PREPROCESSING PROVENANCE AUDIT")

print("Project root:", PROJECT_ROOT)
print("Implementation root:", IMPLEMENTATION_ROOT)
print("Bag directory:", BAG_DIR)
print("Output directory:", OUT)

config_candidates = []

skip_directories = {
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    "node_modules",
    "site-packages",
    "checkpoints",
    "wandb",
    "lightning_logs"
}

print("\nSearching for preprocessing configuration...")

for current_root, dirs, files in os.walk(PROJECT_ROOT):

    dirs[:] = [
        d for d in dirs
        if d.lower() not in skip_directories
    ]

    # Avoid traversing the generated results tree.
    dirs[:] = [
        d for d in dirs
        if not (
            Path(current_root) / d
        ).resolve().is_relative_to(
            (IMPLEMENTATION_ROOT / "results").resolve()
        )
    ]

    if CONFIG_NAME in files:
        config_candidates.append(
            Path(current_root) / CONFIG_NAME
        )

config_data = None
config_path = None

if config_candidates:
    print("\nConfiguration candidates found:")

    for path in config_candidates:
        print("-", path)

    if len(config_candidates) > 1:
        print(
            "\nWARNING: Multiple configuration files found. "
            "All candidates will be recorded."
        )

    config_path = config_candidates[0]
    config_data, config_error = safe_json_read(config_path)

    if config_error:
        print("Configuration read error:", config_error)
    else:
        print("\nSelected configuration:", config_path)
        print("SHA256:", sha256_file(config_path))

        with open(
            OUT / "step21z_preprocessing_configuration.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(config_data, f, indent=4)

        flattened = pd.DataFrame(
            flatten_json(config_data)
        )

        flattened.to_csv(
            OUT / "step21z_configuration_parameters.csv",
            index=False
        )

        print("\n=== CONFIGURATION PARAMETERS ===")

        for _, row in flattened.iterrows():
            print(
                f"{row['parameter']} = {row['value']}"
            )

else:
    config_error = "Configuration file not found."
    print("\nWARNING:", config_error)
    print(
        "The audit will continue, but configuration provenance "
        "cannot be verified."
    )

# ============================================================
# 3. SEARCH PREPROCESSING SOURCE CODE
# ============================================================

print_section("PREPROCESSING SOURCE-CODE INSPECTION")

source_files = []

for base in [IMPLEMENTATION_ROOT]:
    if not base.exists():
        continue

    for current_root, dirs, files in os.walk(base):

        dirs[:] = [
            d for d in dirs
            if d.lower() not in skip_directories
            and d.lower() != "results"
        ]

        for filename in files:
            if filename.endswith(".py"):
                source_files.append(
                    Path(current_root) / filename
                )

source_matches = []
source_inventory = []

for path in source_files:

    try:
        content = path.read_text(
            encoding="utf-8",
            errors="replace"
        )
    except Exception:
        continue

    source_inventory.append({
        "file": str(path),
        "sha256": sha256_file(path)
    })

    for line_number, line in enumerate(
        content.splitlines(),
        start=1
    ):

        lower_line = line.lower()

        matched = [
            keyword for keyword in KEYWORDS
            if keyword in lower_line
        ]

        if matched:
            source_matches.append({
                "file": str(path),
                "line_number": line_number,
                "keywords": ";".join(matched),
                "source_line": line.strip()[:500]
            })

source_inventory_df = pd.DataFrame(source_inventory)
source_matches_df = pd.DataFrame(source_matches)

source_inventory_df.to_csv(
    OUT / "step21z_python_source_inventory.csv",
    index=False
)

source_matches_df.to_csv(
    OUT / "step21z_preprocessing_source_matches.csv",
    index=False
)

print("Python source files inspected:", len(source_files))
print("Matching source lines:", len(source_matches))

print("\n=== MATCHED PREPROCESSING CODE ===")

for item in source_matches[:150]:
    print(
        f"\nFILE: {item['file']}\n"
        f"LINE: {item['line_number']}\n"
        f"KEYWORDS: {item['keywords']}\n"
        f"CODE: {item['source_line']}"
    )

if len(source_matches) > 150:
    print(
        f"\n... {len(source_matches) - 150} additional "
        "matches saved in CSV."
    )

# ============================================================
# 4. INSPECT PATIENT BAG METADATA
# ============================================================

print_section("PATIENT BAG METADATA AUDIT")

bag_files = sorted(BAG_DIR.glob("*.npz"))

if len(bag_files) != 122:
    raise ValueError(
        f"Expected 122 NPZ files, found {len(bag_files)}"
    )

metadata_rows = []
array_key_rows = []
patient_rows = []
errors = []

for path in bag_files:

    try:
        with np.load(path, allow_pickle=True) as data:

            keys = list(data.files)

            for key in keys:
                arr = np.asarray(data[key])

                array_key_rows.append({
                    "file": path.name,
                    "key": key,
                    "shape": str(arr.shape),
                    "dtype": str(arr.dtype),
                    "size": int(arr.size)
                })

            patient_id = decode_npz_string(data["patient_id"])
            cohort = decode_npz_string(data["cohort"])
            label = int(np.asarray(data["label"]).reshape(-1)[0])

            images = np.asarray(
                data["images"],
                dtype=np.float32
            )

            if "slice_indices" in keys:
                slice_indices = np.asarray(
                    data["slice_indices"]
                ).reshape(-1)

                slice_count = len(slice_indices)

                if slice_count:
                    index_min = int(slice_indices.min())
                    index_max = int(slice_indices.max())
                    index_monotonic = bool(
                        np.all(np.diff(slice_indices) > 0)
                    )
                else:
                    index_min = None
                    index_max = None
                    index_monotonic = False

            else:
                slice_count = images.shape[0]
                index_min = None
                index_max = None
                index_monotonic = None

            # Look for geometry and acquisition metadata.
            key_lower = [k.lower() for k in keys]

            geometry_keywords = [
                "affine",
                "spacing",
                "voxel",
                "origin",
                "direction",
                "orientation",
                "pixelspacing",
                "slicethickness",
                "slice_location",
                "position",
                "rescale_slope",
                "rescale_intercept",
                "window_center",
                "window_width",
                "manufacturer",
                "kernel",
                "convolution"
            ]

            present_geometry_keys = []

            for keyword in geometry_keywords:
                if any(keyword in k for k in key_lower):
                    present_geometry_keys.append(keyword)

            metadata_rows.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "label": label,
                "file": path.name,
                "npz_keys": ";".join(keys),
                "image_shape": str(images.shape),
                "image_dtype": str(images.dtype),
                "slice_count": int(slice_count),
                "slice_index_min": index_min,
                "slice_index_max": index_max,
                "slice_indices_strictly_increasing": index_monotonic,
                "geometry_or_acquisition_metadata_detected": (
                    ";".join(present_geometry_keys)
                )
            })

            patient_rows.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "label": label,
                "slice_count": int(slice_count),
                "image_height": int(images.shape[-2]),
                "image_width": int(images.shape[-1]),
                "image_min": float(images.min()),
                "image_max": float(images.max()),
                "image_mean": float(images.mean()),
                "image_std": float(images.std())
            })

    except Exception as exc:
        errors.append({
            "file": path.name,
            "error": str(exc)
        })

metadata_df = pd.DataFrame(metadata_rows)
array_keys_df = pd.DataFrame(array_key_rows)
patient_df = pd.DataFrame(patient_rows)

metadata_df.to_csv(
    OUT / "step21z_patient_bag_metadata_inventory.csv",
    index=False
)

array_keys_df.to_csv(
    OUT / "step21z_npz_array_inventory.csv",
    index=False
)

patient_df.to_csv(
    OUT / "step21z_patient_bag_numeric_summary.csv",
    index=False
)

if errors:
    pd.DataFrame(errors).to_csv(
        OUT / "step21z_npz_errors.csv",
        index=False
    )

# ============================================================
# 5. CHECK PRESERVED METADATA
# ============================================================

print_section("PRESERVED METADATA SUMMARY")

all_keys = sorted(
    set(
        key
        for keys in metadata_df.npz_keys
        for key in keys.split(";")
    )
)

print("Total bags inspected:", len(metadata_df))
print("Unique NPZ keys:", all_keys)

geometry_candidates = [
    "affine",
    "spacing",
    "voxel_spacing",
    "origin",
    "direction",
    "orientation",
    "pixel_spacing",
    "slice_thickness",
    "rescale_slope",
    "rescale_intercept",
    "window_center",
    "window_width",
    "manufacturer",
    "kernel"
]

detected_keys = []

for key in all_keys:
    lower_key = key.lower()

    if any(
        candidate in lower_key
        for candidate in geometry_candidates
    ):
        detected_keys.append(key)

print("\nGeometry/acquisition-related NPZ keys:")
print(detected_keys if detected_keys else "NONE DETECTED")

print("\nImage shape counts:")
print(
    metadata_df.image_shape.value_counts().to_string()
)

print("\nImage dtype counts:")
print(
    metadata_df.image_dtype.value_counts().to_string()
)

print("\nSlice-index monotonicity:")
print(
    metadata_df[
        "slice_indices_strictly_increasing"
    ].value_counts(dropna=False).to_string()
)

# ============================================================
# 6. CHECK SOURCE COHORT BAG STATISTICS
# ============================================================

print_section("COHORT BAG NUMERIC SUMMARY")

cohort_summary = (
    patient_df.groupby(["cohort", "label"])
    .agg({
        "slice_count": ["count", "mean", "std", "median"],
        "image_height": ["min", "max"],
        "image_width": ["min", "max"],
        "image_min": ["min", "max"],
        "image_max": ["min", "max"],
        "image_mean": ["mean", "std"],
        "image_std": ["mean", "std"]
    })
)

cohort_summary.to_csv(
    OUT / "step21z_cohort_numeric_summary.csv"
)

print(cohort_summary.to_string())

# ============================================================
# 7. PROVENANCE READINESS CHECKLIST
# ============================================================

checks = [
    {
        "item": "Preprocessing configuration found",
        "status": bool(config_path is not None and config_data is not None),
        "meaning": "Frozen configuration file was located and parsed."
    },
    {
        "item": "122 patient bags inspected",
        "status": len(metadata_df) == 122,
        "meaning": "All expected patient bags were inspected."
    },
    {
        "item": "All bags have images",
        "status": all(
            "images" in keys.split(";")
            for keys in metadata_df.npz_keys
        ),
        "meaning": "Image array is present in every bag."
    },
    {
        "item": "All bags have patient IDs",
        "status": all(
            "patient_id" in keys.split(";")
            for keys in metadata_df.npz_keys
        ),
        "meaning": "Patient identity is preserved."
    },
    {
        "item": "Geometry metadata retained in NPZ",
        "status": len(detected_keys) > 0,
        "meaning": "At least one geometry/acquisition key was detected."
    },
    {
        "item": "All bags have same image dimensions",
        "status": metadata_df.image_shape.nunique() == 1,
        "meaning": "All patient bags use a consistent array shape."
    },
    {
        "item": "No NPZ read errors",
        "status": len(errors) == 0,
        "meaning": "Every NPZ file was readable."
    }
]

checks_df = pd.DataFrame(checks)

checks_df["status"] = checks_df["status"].map({
    True: "PASS",
    False: "NOT VERIFIED"
})

checks_df.to_csv(
    OUT / "step21z_provenance_readiness_checklist.csv",
    index=False
)

print_section("PROVENANCE READINESS CHECKLIST")

print(checks_df.to_string(index=False))

# ============================================================
# 8. FINAL REPORT
# ============================================================

final_summary = {
    "step": "21Z",
    "configuration_path": (
        str(config_path) if config_path else None
    ),
    "configuration_read_successfully": (
        config_data is not None
    ),
    "configuration_sha256": (
        sha256_file(config_path)
        if config_path and config_path.exists()
        else None
    ),
    "patient_bags_discovered": len(bag_files),
    "patient_bags_inspected": len(metadata_df),
    "npz_errors": len(errors),
    "python_source_files_inspected": len(source_files),
    "preprocessing_source_matches": len(source_matches),
    "npz_keys": all_keys,
    "geometry_acquisition_keys_detected": detected_keys,
    "all_patient_bags_same_image_shape": (
        metadata_df.image_shape.nunique() == 1
    ),
    "main_model_retrained": False,
    "patient_bags_modified": False,
    "interpretation": (
        "This audit inventories existing preprocessing provenance. "
        "It does not establish that cohort differences are caused "
        "by preprocessing, acquisition, reconstruction, or anatomy. "
        "Original DICOM/NIfTI metadata and preprocessing code must "
        "be reviewed before assigning causes."
    )
}

with open(
    OUT / "step21z_final_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(final_summary, f, indent=4)

print_section("STEP 21Z COMPLETED")

print("Configuration found:", config_path)
print("Patient bags inspected:", len(metadata_df))
print("NPZ errors:", len(errors))
print("Source files inspected:", len(source_files))
print("Source matches:", len(source_matches))
print("Geometry keys:", detected_keys)

print("\nOutput directory:")
print(OUT)

print("\nNo original patient bag or model checkpoint was modified.")