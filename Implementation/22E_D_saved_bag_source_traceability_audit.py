
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib

from nibabel.processing import resample_from_to
from scipy.ndimage import zoom

# ============================================================
# STEP 22E-D
# SAVED PATIENT BAG AND SOURCE-IMAGE TRACEABILITY AUDIT
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

PATIENT_ID = "C3L_02109"
TARGET_SIZE = 224

MANIFEST = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

CONFIG_PATH = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step22e_d_saved_bag_traceability_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_TXT = OUTPUT_DIR / "step22e_d_report.txt"
REPORT_JSON = OUTPUT_DIR / "step22e_d_summary.json"
SLICE_CSV = OUTPUT_DIR / "step22e_d_slice_comparison.csv"

report_lines = []

def log(message=""):
    print(message)
    report_lines.append(str(message))

def normalize_ct(volume, lower, upper):
    volume = np.asarray(volume, dtype=np.float32)

    volume = np.nan_to_num(
        volume,
        nan=lower,
        posinf=upper,
        neginf=lower
    )

    volume = np.clip(volume, lower, upper)
    volume = volume - lower
    volume = volume / (upper - lower)

    return volume.astype(np.float32)

def resize_slice(image, target_size):
    image = np.asarray(image, dtype=np.float32)

    factors = (
        target_size / image.shape[0],
        target_size / image.shape[1]
    )

    resized = zoom(
        image,
        factors,
        order=1
    )

    # Match exact target dimensions if scipy rounding differs.
    if resized.shape != (target_size, target_size):
        corrected = np.zeros(
            (target_size, target_size),
            dtype=np.float32
        )

        h = min(target_size, resized.shape[0])
        w = min(target_size, resized.shape[1])

        corrected[:h, :w] = resized[:h, :w]
        resized = corrected

    return resized.astype(np.float32)

def find_bag():
    candidates = list(BAG_DIR.glob("*.npz"))

    matches = []

    for path in candidates:
        try:
            with np.load(path, allow_pickle=True) as data:
                if "patient_id" not in data.files:
                    continue

                value = data["patient_id"]
                value = np.asarray(value).item()
                value = str(value)

                if value == PATIENT_ID:
                    matches.append(path)

        except Exception:
            continue

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one NPZ bag for {PATIENT_ID}; "
            f"found {len(matches)}: {matches}"
        )

    return matches[0]

# ============================================================
# MAIN
# ============================================================

summary = {
    "step": "22E-D",
    "patient_id": PATIENT_ID,
    "status": "STARTED",
    "source_images_modified": False,
    "source_masks_modified": False,
    "patient_bag_modified": False,
    "checkpoints_modified": False,
}

try:
    log("=" * 75)
    log("STEP22E-D: SAVED BAG SOURCE TRACEABILITY AUDIT")
    log("=" * 75)

    # --------------------------------------------------------
    # 1. Load preprocessing configuration
    # --------------------------------------------------------

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    lower = float(config["intensity"]["lower_bound"])
    upper = float(config["intensity"]["upper_bound"])

    target_size_config = config["geometry"]["target_in_plane_size"]

    if not isinstance(target_size_config, (list, tuple)):
        raise ValueError(
            f"Unexpected target size configuration: {target_size_config}"
        )

    if len(target_size_config) != 2:
        raise ValueError(
            f"Expected two target dimensions, got: {target_size_config}"
        )

    if int(target_size_config[0]) != int(target_size_config[1]):
        raise ValueError(
            f"Expected square resize, got: {target_size_config}"
        )

    target_size = int(target_size_config[0])

    log("\n1. FROZEN PREPROCESSING CONFIGURATION")
    log(f"Intensity lower bound: {lower}")
    log(f"Intensity upper bound: {upper}")
    log(f"Target size: {target_size}")

    if target_size != TARGET_SIZE:
        raise ValueError(
            f"Expected target size {TARGET_SIZE}; "
            f"configuration specifies {target_size}"
        )

    # --------------------------------------------------------
    # 2. Find patient manifest record
    # --------------------------------------------------------

    manifest = pd.read_csv(MANIFEST, low_memory=False)

    patient_rows = manifest[
        manifest["patient_id"].astype(str) == PATIENT_ID
    ]

    if len(patient_rows) != 1:
        raise ValueError(
            f"Expected one manifest row; found {len(patient_rows)}"
        )

    row = patient_rows.iloc[0]

    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    log("\n2. SOURCE FILES")
    log(f"CT: {ct_path}")
    log(f"Mask: {mask_path}")

    # --------------------------------------------------------
    # 3. Load original CT and mask
    # --------------------------------------------------------

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    ct_ras = nib.as_closest_canonical(ct_img)

    mask_aligned = resample_from_to(
        mask_img,
        (ct_ras.shape, ct_ras.affine),
        order=0
    )

    ct_xyz = ct_ras.get_fdata(dtype=np.float32)

    mask_xyz = (
        mask_aligned.get_fdata(dtype=np.float32) > 0
    ).astype(np.uint8)

    ct_zyx = np.transpose(ct_xyz, (2, 1, 0))
    mask_zyx = np.transpose(mask_xyz, (2, 1, 0))

    ct_normalized = normalize_ct(
        ct_zyx,
        lower,
        upper
    )

    positive_indices = np.flatnonzero(
        mask_zyx.reshape(mask_zyx.shape[0], -1).sum(axis=1)
    )

    log("\n3. RECONSTRUCTED SOURCE VOLUME")
    log(f"Original CT shape: {ct_img.shape}")
    log(f"Canonical RAS shape: {ct_ras.shape}")
    log(f"Step6 ZYX shape: {ct_zyx.shape}")
    log(f"Mask-positive slice count: {len(positive_indices)}")
    log(f"First positive slice: {positive_indices[0]}")
    log(f"Last positive slice: {positive_indices[-1]}")

    # --------------------------------------------------------
    # 4. Load saved NPZ bag
    # --------------------------------------------------------

    bag_path = find_bag()

    log("\n4. SAVED PATIENT BAG")
    log(f"Bag path: {bag_path}")

    with np.load(bag_path, allow_pickle=True) as data:
        required_keys = [
            "images",
            "slice_indices",
            "patient_id",
            "cohort",
            "label",
        ]

        missing = [
            key for key in required_keys
            if key not in data.files
        ]

        if missing:
            raise ValueError(f"Missing NPZ keys: {missing}")

        bag_images = np.asarray(
            data["images"], dtype=np.float32
        )

        bag_indices = np.asarray(
            data["slice_indices"], dtype=np.int64
        )

        bag_patient = str(
            np.asarray(data["patient_id"]).item()
        )

        bag_cohort = str(
            np.asarray(data["cohort"]).item()
        )

        bag_label = int(
            np.asarray(data["label"]).item()
        )

    log(f"Bag patient ID: {bag_patient}")
    log(f"Bag cohort: {bag_cohort}")
    log(f"Bag label: {bag_label}")
    log(f"Bag image shape: {bag_images.shape}")
    log(f"Bag slice-index shape: {bag_indices.shape}")

    # --------------------------------------------------------
    # 5. Compare slice indices
    # --------------------------------------------------------

    log("\n5. SLICE INDEX TRACEABILITY")

    indices_unique = (
        len(np.unique(bag_indices)) == len(bag_indices)
    )

    indices_increasing = (
        len(bag_indices) < 2
        or np.all(np.diff(bag_indices) > 0)
    )

    indices_in_bounds = (
        len(bag_indices) == 0
        or (
            bag_indices.min() >= 0
            and bag_indices.max() < ct_zyx.shape[0]
        )
    )

    indices_equal = np.array_equal(
        bag_indices,
        positive_indices
    )

    log(f"Bag slices: {len(bag_indices)}")
    log(f"Source mask-positive slices: {len(positive_indices)}")
    log(f"Unique bag indices: {indices_unique}")
    log(f"Strictly increasing: {indices_increasing}")
    log(f"Within source volume bounds: {indices_in_bounds}")
    log(f"Exact equality with mask-positive indices: {indices_equal}")

    missing_indices = sorted(
        set(positive_indices.tolist())
        - set(bag_indices.tolist())
    )

    extra_indices = sorted(
        set(bag_indices.tolist())
        - set(positive_indices.tolist())
    )

    log(f"Missing source mask-positive indices: {missing_indices}")
    log(f"Unexpected bag indices: {extra_indices}")

    # --------------------------------------------------------
    # 6. Reconstruct each saved bag image and compare
    # --------------------------------------------------------

    log("\n6. PIXEL-LEVEL IMAGE COMPARISON")

    if bag_images.ndim != 4:
        raise ValueError(
            f"Unexpected bag image dimensions: {bag_images.shape}"
        )

    if bag_images.shape[1:] != (1, target_size, target_size):
        raise ValueError(
            f"Unexpected bag image shape: {bag_images.shape}"
        )

    if len(bag_indices) != len(bag_images):
        raise ValueError(
            "Number of images and slice indices do not match."
        )

    comparison_rows = []

    for position, slice_index in enumerate(bag_indices):
        source_slice = ct_normalized[int(slice_index)]

        expected_image = resize_slice(
            source_slice,
            target_size
        )

        saved_image = bag_images[position, 0]

        if expected_image.shape != saved_image.shape:
            raise ValueError(
                f"Shape mismatch at bag position {position}"
            )

        difference = (
            saved_image.astype(np.float64)
            - expected_image.astype(np.float64)
        )

        mae = float(np.mean(np.abs(difference)))
        max_abs = float(np.max(np.abs(difference)))
        rmse = float(np.sqrt(np.mean(difference ** 2)))

        comparison_rows.append({
            "patient_id": PATIENT_ID,
            "bag_position": position,
            "source_slice_index": int(slice_index),
            "mae": mae,
            "rmse": rmse,
            "max_absolute_difference": max_abs,
            "saved_min": float(saved_image.min()),
            "saved_max": float(saved_image.max()),
            "reconstructed_min": float(expected_image.min()),
            "reconstructed_max": float(expected_image.max()),
            "exact_pixel_match": bool(
                np.array_equal(saved_image, expected_image)
            ),
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(SLICE_CSV, index=False)

    mae_values = comparison_df["mae"].to_numpy()
    rmse_values = comparison_df["rmse"].to_numpy()
    max_values = comparison_df[
        "max_absolute_difference"
    ].to_numpy()

    exact_count = int(
        comparison_df["exact_pixel_match"].sum()
    )

    log(f"Images compared: {len(comparison_df)}")
    log(f"Exact pixel matches: {exact_count}")
    log(f"Mean MAE: {mae_values.mean():.10f}")
    log(f"Median MAE: {np.median(mae_values):.10f}")
    log(f"Maximum MAE: {mae_values.max():.10f}")
    log(f"Maximum RMSE: {rmse_values.max():.10f}")
    log(f"Maximum absolute difference: {max_values.max():.10f}")

    # --------------------------------------------------------
    # 7. Bag and source integrity checks
    # --------------------------------------------------------

    log("\n7. INTEGRITY CHECKS")

    bag_shape_valid = (
        bag_images.shape[1:] ==
        (1, target_size, target_size)
    )

    bag_finite = bool(np.isfinite(bag_images).all())

    bag_range_valid = bool(
        bag_images.min() >= -1e-6
        and bag_images.max() <= 1.0 + 1e-6
    )

    mask_slice_count_match = (
        len(bag_indices) == len(positive_indices)
    )

    log(f"Bag image shape valid: {bag_shape_valid}")
    log(f"All bag pixels finite: {bag_finite}")
    log(f"Bag values within [0,1]: {bag_range_valid}")
    log(f"Mask-positive slice count match: {mask_slice_count_match}")

    # --------------------------------------------------------
    # 8. Final result
    # --------------------------------------------------------

    # Floating point differences may result from implementation
    # details, so report measured values rather than assuming
    # exact equality.
    pixel_reconstruction_match = bool(
        mae_values.mean() < 1e-5
        and max_values.max() < 1e-4
    )

    summary.update({
        "status": "COMPLETED",
        "bag_path": str(bag_path),
        "source_ct_shape": list(ct_img.shape),
        "canonical_ras_shape": list(ct_ras.shape),
        "step6_zyx_shape": list(ct_zyx.shape),
        "mask_positive_slices": int(len(positive_indices)),
        "bag_slices": int(len(bag_indices)),
        "indices_unique": bool(indices_unique),
        "indices_increasing": bool(indices_increasing),
        "indices_in_bounds": bool(indices_in_bounds),
        "indices_equal_source_mask_positive_indices": bool(indices_equal),
        "missing_indices": missing_indices,
        "extra_indices": extra_indices,
        "bag_shape_valid": bool(bag_shape_valid),
        "bag_finite": bool(bag_finite),
        "bag_range_valid": bool(bag_range_valid),
        "mask_slice_count_match": bool(mask_slice_count_match),
        "pixel_reconstruction_match": pixel_reconstruction_match,
        "exact_pixel_match_count": exact_count,
        "mean_mae": float(mae_values.mean()),
        "median_mae": float(np.median(mae_values)),
        "maximum_mae": float(mae_values.max()),
        "maximum_rmse": float(rmse_values.max()),
        "maximum_absolute_difference": float(max_values.max()),
        "source_images_modified": False,
        "source_masks_modified": False,
        "patient_bag_modified": False,
        "checkpoints_modified": False,
        "slice_comparison_csv": str(SLICE_CSV),
    })

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log("\n" + "=" * 75)
    log("8. FINAL AUDIT SUMMARY")
    log("=" * 75)

    log(f"Slice indices exact match: {indices_equal}")
    log(f"Pixel reconstruction match: {pixel_reconstruction_match}")
    log(f"Mean image MAE: {mae_values.mean():.10f}")
    log(f"Max absolute pixel difference: {max_values.max():.10f}")

    log("\nOutputs:")
    log(f"JSON: {REPORT_JSON}")
    log(f"CSV: {SLICE_CSV}")
    log(f"Report: {REPORT_TXT}")

    log("\nNo source images, masks, bags or checkpoints modified.")

except Exception as exc:
    summary["status"] = "FAILED"
    summary["error"] = str(exc)
    summary["traceback"] = traceback.format_exc()

    log("\nERROR")
    log(str(exc))
    log(traceback.format_exc())

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

finally:
    REPORT_TXT.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

print("\nSTEP22E-D execution finished.")