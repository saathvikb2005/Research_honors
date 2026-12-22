from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt
from scipy import ndimage

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# SCRIPT 41: TCIA SLICE-BY-SLICE MASK CONTINUITY AUDIT
# ============================================================

print("=" * 72)
print("SCRIPT 41: TCIA SLICE-BY-SLICE MASK CONTINUITY AUDIT")
print("=" * 72)

# ---------------------- PATHS -------------------------------

SEG_DIR = Path(
    r"D:\RESEARCH HONORS\DATASETS\TCIA_Pancreas_SEG"
    r"\Extracted\Pancreas-CT-SEG"
)

OUTPUT_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
    r"\3d_mask_integrity_audit\slice_continuity_review"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Five cases selected from Script 39 and Script 40
TARGET_CASES = [
    "PANCREAS_0016.dcm",
    "PANCREAS_0018.dcm",
    "PANCREAS_0066.dcm",
    "PANCREAS_0069.dcm",
    "PANCREAS_0074.dcm",
]

# Screening thresholds, not clinical acceptance criteria
MIN_AREA_FOR_COMPARISON = 100
AREA_CHANGE_RATIO_THRESHOLD = 3.0
CENTROID_SHIFT_THRESHOLD_PIXELS = 30
MIN_COMPONENT_SIZE = 5


# ---------------------- HELPERS -----------------------------

def find_seg_file(filename):
    matches = list(SEG_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename}")
    if len(matches) > 1:
        print(f"WARNING: Multiple matches for {filename}; using first.")
    return matches[0]


def get_frame_position(ds, frame_index):
    """
    Extract frame ImagePositionPatient where available.
    Returns None if the information is unavailable.
    """
    try:
        fg = ds.PerFrameFunctionalGroupsSequence[frame_index]
        position = fg.PlanePositionSequence[0].ImagePositionPatient
        return np.asarray(position, dtype=float)
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def get_frame_orientation(ds, frame_index):
    try:
        fg = ds.PerFrameFunctionalGroupsSequence[frame_index]
        orientation = fg.PlaneOrientationSequence[0].ImageOrientationPatient
        return np.asarray(orientation, dtype=float)
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def prepare_mask_volume(ds):
    """
    Convert DICOM SEG pixel data to a binary frame volume.
    Handles common single-segment and multi-segment array shapes.
    """
    pixel_array = np.asarray(ds.pixel_array)

    if pixel_array.ndim == 2:
        pixel_array = pixel_array[np.newaxis, :, :]

    elif pixel_array.ndim == 4:
        # If the final axis represents segments, combine foreground
        pixel_array = np.any(pixel_array > 0, axis=-1)

    if pixel_array.ndim != 3:
        raise ValueError(
            f"Unsupported pixel array shape: {pixel_array.shape}"
        )

    return (pixel_array > 0).astype(np.uint8)


def order_frames(mask_volume, ds):
    """
    Sort frames by physical position projected onto the slice normal
    when per-frame geometry is available. Otherwise preserve file order.
    """
    positions = [
        get_frame_position(ds, i)
        for i in range(mask_volume.shape[0])
    ]

    orientations = [
        get_frame_orientation(ds, i)
        for i in range(mask_volume.shape[0])
    ]

    if all(p is not None for p in positions):
        if all(o is not None for o in orientations):
            row_direction = orientations[0][:3]
            col_direction = orientations[0][3:]
            normal = np.cross(row_direction, col_direction)

            coordinates = [
                float(np.dot(position, normal))
                for position in positions
            ]
        else:
            coordinates = [float(p[2]) for p in positions]

        order = np.argsort(coordinates)

        mask_volume = mask_volume[order]
        positions = [positions[i] for i in order]
        coordinates = [coordinates[i] for i in order]

        return mask_volume, positions, coordinates, "physical_position"

    return (
        mask_volume,
        positions,
        list(range(mask_volume.shape[0])),
        "stored_frame_order"
    )


def largest_2d_component(mask):
    labels, count = ndimage.label(mask)
    if count == 0:
        return 0, 0

    sizes = np.bincount(labels.ravel())[1:]
    if len(sizes) == 0:
        return count, 0

    return count, int(sizes.max())


def largest_3d_component(mask_volume):
    labels, count = ndimage.label(mask_volume)

    if count == 0:
        return 0, 0, 0.0

    sizes = np.bincount(labels.ravel())[1:]
    sizes = np.sort(sizes)[::-1]

    largest = int(sizes[0])
    second = int(sizes[1]) if len(sizes) > 1 else 0
    percentage = 100.0 * largest / int(mask_volume.sum())

    return int(count), largest, percentage


# ---------------------- MAIN AUDIT --------------------------

slice_records = []
case_records = []

for case_number, filename in enumerate(TARGET_CASES, start=1):

    print(f"\nProcessing {case_number}/{len(TARGET_CASES)}: {filename}")

    try:
        seg_path = find_seg_file(filename)

        ds = pydicom.dcmread(str(seg_path))
        mask_volume = prepare_mask_volume(ds)

        mask_volume, positions, coordinates, order_method = order_frames(
            mask_volume, ds
        )

        frame_count = mask_volume.shape[0]
        areas = mask_volume.reshape(frame_count, -1).sum(axis=1).astype(int)

        centroids = []

        for frame_index in range(frame_count):
            coordinates_yx = np.argwhere(mask_volume[frame_index] > 0)

            if len(coordinates_yx) == 0:
                centroids.append((np.nan, np.nan))
            else:
                centroid = coordinates_yx.mean(axis=0)
                centroids.append((float(centroid[0]), float(centroid[1])))

        # Adjacent-frame measurements
        area_change_percent = [np.nan]
        area_change_ratio = [np.nan]
        centroid_shift = [np.nan]
        empty_between_positive = [False]

        for i in range(1, frame_count):
            previous_area = areas[i - 1]
            current_area = areas[i]

            if previous_area > 0 and current_area > 0:
                area_change_percent.append(
                    100.0 * (current_area - previous_area) / previous_area
                )
                area_change_ratio.append(
                    max(current_area, previous_area) /
                    min(current_area, previous_area)
                )
            else:
                area_change_percent.append(np.nan)
                area_change_ratio.append(np.nan)

            y1, x1 = centroids[i - 1]
            y2, x2 = centroids[i]

            if np.isfinite(y1) and np.isfinite(y2):
                shift = np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
            else:
                shift = np.nan

            centroid_shift.append(float(shift))

            # Is this an empty frame between two non-empty frames?
            is_empty_between = (
                areas[i] == 0
                and i < frame_count - 1
                and areas[i - 1] > 0
                and areas[i + 1] > 0
            )
            empty_between_positive.append(bool(is_empty_between))

        # Per-frame records
        for i in range(frame_count):
            component_count_2d, largest_2d = largest_2d_component(
                mask_volume[i]
            )

            position = positions[i]
            position_text = (
                ",".join(f"{v:.4f}" for v in position)
                if position is not None else ""
            )

            slice_records.append({
                "seg_file": filename,
                "ordered_slice_index": i,
                "original_frame_index": int(i),
                "position_xyz": position_text,
                "position_coordinate": coordinates[i],
                "foreground_pixels": int(areas[i]),
                "area_change_percent": area_change_percent[i],
                "area_change_ratio": area_change_ratio[i],
                "centroid_y": centroids[i][0],
                "centroid_x": centroids[i][1],
                "centroid_shift_pixels": centroid_shift[i],
                "component_count_2d": component_count_2d,
                "largest_2d_component_pixels": largest_2d,
                "empty_between_positive_slices": empty_between_positive[i],
            })

        # 3D connected component measurements
        component_count_3d, largest_3d, largest_percentage = (
            largest_3d_component(mask_volume)
        )

        # Flag area changes only when both slices have sufficient area
        area_flags = [
            i for i in range(1, frame_count)
            if (
                areas[i - 1] >= MIN_AREA_FOR_COMPARISON
                and areas[i] >= MIN_AREA_FOR_COMPARISON
                and np.isfinite(area_change_ratio[i])
                and area_change_ratio[i] >= AREA_CHANGE_RATIO_THRESHOLD
            )
        ]

        centroid_flags = [
            i for i in range(1, frame_count)
            if (
                np.isfinite(centroid_shift[i])
                and centroid_shift[i] >= CENTROID_SHIFT_THRESHOLD_PIXELS
            )
        ]

        empty_flags = [
            i for i, value in enumerate(empty_between_positive)
            if value
        ]

        tiny_slice_indices = [
            i for i, area in enumerate(areas)
            if 0 < area < MIN_AREA_FOR_COMPARISON
        ]

        reasons = []

        if area_flags:
            reasons.append("LARGE_ADJACENT_SLICE_AREA_CHANGE")
        if centroid_flags:
            reasons.append("LARGE_CENTROID_SHIFT")
        if empty_flags:
            reasons.append("EMPTY_SLICE_BETWEEN_POSITIVE_SLICES")
        if tiny_slice_indices:
            reasons.append("VERY_SMALL_FOREGROUND_SLICES")

        status = "REVIEW_REQUIRED" if reasons else "NO_NEW_AUTOMATIC_FLAG"

        case_records.append({
            "seg_file": filename,
            "frame_count": frame_count,
            "frame_order_method": order_method,
            "total_foreground_pixels": int(areas.sum()),
            "empty_slice_count": int(np.sum(areas == 0)),
            "tiny_slice_count": len(tiny_slice_indices),
            "area_change_flag_count": len(area_flags),
            "centroid_shift_flag_count": len(centroid_flags),
            "empty_between_positive_count": len(empty_flags),
            "max_area_change_ratio": (
                float(np.nanmax(area_change_ratio))
                if np.any(np.isfinite(area_change_ratio)) else np.nan
            ),
            "max_centroid_shift_pixels": (
                float(np.nanmax(centroid_shift))
                if np.any(np.isfinite(centroid_shift)) else np.nan
            ),
            "component_count_3d": component_count_3d,
            "largest_3d_component_voxels": largest_3d,
            "largest_3d_component_percentage": largest_percentage,
            "area_flag_frames": ";".join(map(str, area_flags)),
            "centroid_flag_frames": ";".join(map(str, centroid_flags)),
            "empty_between_frames": ";".join(map(str, empty_flags)),
            "review_reasons": ";".join(reasons),
            "status": status,
            "error": "",
        })

        # ---------------- PLOT ----------------

        fig, axes = plt.subplots(3, 1, figsize=(13, 11))

        axes[0].plot(range(frame_count), areas)
        axes[0].set_title(f"{filename} — Foreground area per slice")
        axes[0].set_xlabel("Ordered slice index")
        axes[0].set_ylabel("Foreground pixels")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(range(frame_count), area_change_percent)
        axes[1].axhline(0, linewidth=0.8)
        axes[1].set_title("Adjacent-slice area change")
        axes[1].set_xlabel("Ordered slice index")
        axes[1].set_ylabel("Area change (%)")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(range(frame_count), centroid_shift)
        axes[2].axhline(
            CENTROID_SHIFT_THRESHOLD_PIXELS,
            linestyle="--",
            label=f"Review threshold: {CENTROID_SHIFT_THRESHOLD_PIXELS}px"
        )
        axes[2].set_title("Centroid displacement between adjacent slices")
        axes[2].set_xlabel("Ordered slice index")
        axes[2].set_ylabel("Displacement (pixels)")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        plot_path = OUTPUT_DIR / f"{Path(filename).stem}_continuity.png"
        plt.savefig(plot_path, dpi=160)
        plt.close()

        print(
            f"  Frames: {frame_count} | "
            f"3D components: {component_count_3d} | "
            f"Area flags: {len(area_flags)} | "
            f"Centroid flags: {len(centroid_flags)}"
        )

    except Exception as exc:
        print(f"  ERROR: {exc}")

        case_records.append({
            "seg_file": filename,
            "frame_count": np.nan,
            "frame_order_method": "",
            "total_foreground_pixels": np.nan,
            "empty_slice_count": np.nan,
            "tiny_slice_count": np.nan,
            "area_change_flag_count": np.nan,
            "centroid_shift_flag_count": np.nan,
            "empty_between_positive_count": np.nan,
            "max_area_change_ratio": np.nan,
            "max_centroid_shift_pixels": np.nan,
            "component_count_3d": np.nan,
            "largest_3d_component_voxels": np.nan,
            "largest_3d_component_percentage": np.nan,
            "area_flag_frames": "",
            "centroid_flag_frames": "",
            "empty_between_frames": "",
            "review_reasons": "",
            "status": "AUDIT_ERROR",
            "error": str(exc),
        })


# ---------------------- SAVE REPORTS -------------------------

slice_df = pd.DataFrame(slice_records)
case_df = pd.DataFrame(case_records)

slice_csv = OUTPUT_DIR / "tcia_slice_continuity_per_frame.csv"
case_csv = OUTPUT_DIR / "tcia_slice_continuity_case_summary.csv"

slice_df.to_csv(slice_csv, index=False)
case_df.to_csv(case_csv, index=False)


# ---------------------- SUMMARY -----------------------------

print("\n" + "=" * 72)
print("SCRIPT 41 SUMMARY")
print("=" * 72)

print(f"Selected cases: {len(TARGET_CASES)}")
print(f"Successful audits: {(case_df['status'] != 'AUDIT_ERROR').sum()}")
print(f"Audit errors: {(case_df['status'] == 'AUDIT_ERROR').sum()}")

print("\nCASE SUMMARY:")
print(
    case_df[
        [
            "seg_file",
            "frame_count",
            "area_change_flag_count",
            "centroid_shift_flag_count",
            "empty_between_positive_count",
            "status",
        ]
    ].to_string(index=False)
)

print("\nREPORTS SAVED:")
print(case_csv)
print(slice_csv)
print(f"Plots directory: {OUTPUT_DIR}")

print("\nSCRIPT 41 COMPLETED")
