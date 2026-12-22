
from pathlib import Path
from collections import defaultdict
import warnings

import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt

from scipy import ndimage

# ============================================================
# PATHS
# ============================================================

CT_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-1 website\pancreas_ct"
)

SEG_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\TCIA_Pancreas_SEG"
    r"\Extracted\Pancreas-CT-SEG"
)

MATCH_CSV = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
    r"\tcia_ct_seg_series_matching_report.csv"
)

OUTPUT_DIR = MATCH_CSV.parent / "3d_mask_integrity_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CONFIGURATION
# ============================================================

CONNECTIVITY_2D = 2
CONNECTIVITY_3D = 3

# Gaps larger than 1.5 times median spacing are flagged.
GAP_FACTOR = 1.5

# Large slice-area changes are flagged for review.
AREA_CHANGE_THRESHOLD = 0.75

# ============================================================
# HELPERS
# ============================================================

def get_sequence_item(dataset, name):
    sequence = getattr(dataset, name, None)
    return sequence[0] if sequence else None


def get_frame_reference(frame):
    references = set()

    for derivation in getattr(
        frame, "DerivationImageSequence", []
    ):
        for source in getattr(
            derivation, "SourceImageSequence", []
        ):
            uid = getattr(
                source, "ReferencedSOPInstanceUID", None
            )
            if uid:
                references.add(str(uid))

    if len(references) == 1:
        return next(iter(references))

    return None


def get_frame_position(frame, shared):
    # Prefer per-frame position; fall back to shared metadata.
    item = get_sequence_item(
        frame, "PlanePositionSequence"
    )

    if item is None:
        item = get_sequence_item(
            shared, "PlanePositionSequence"
        )

    if item is None:
        return None

    return np.asarray(
        item.ImagePositionPatient, dtype=float
    )


def get_frame_orientation(frame, shared):
    item = get_sequence_item(
        frame, "PlaneOrientationSequence"
    )

    if item is None:
        item = get_sequence_item(
            shared, "PlaneOrientationSequence"
        )

    if item is None:
        return None

    return np.asarray(
        item.ImageOrientationPatient, dtype=float
    )


def get_pixel_spacing(frame, shared):
    item = get_sequence_item(
        frame, "PixelMeasuresSequence"
    )

    if item is None:
        item = get_sequence_item(
            shared, "PixelMeasuresSequence"
        )

    if item is None:
        return None

    return np.asarray(
        item.PixelSpacing, dtype=float
    )


def largest_component_size(binary_mask, structure):
    labels, count = ndimage.label(
        binary_mask, structure=structure
    )

    if count == 0:
        return 0, 0

    sizes = np.bincount(labels.ravel())[1:]

    return int(count), int(sizes.max())


# ============================================================
# STEP 1: INDEX LOCAL CT SERIES
# ============================================================

print("=" * 72)
print("SCRIPT 39: TCIA 3D PANCREAS MASK INTEGRITY AUDIT")
print("=" * 72)

print("\nIndexing CT DICOM files...")

ct_index = {}

for path in CT_ROOT.rglob("*"):

    if not path.is_file():
        continue

    try:
        ds = pydicom.dcmread(
            str(path),
            stop_before_pixels=True,
            force=True
        )

        if str(getattr(ds, "Modality", "")).upper() != "CT":
            continue

        sop_uid = str(
            getattr(ds, "SOPInstanceUID", "")
        )

        if sop_uid:
            ct_index[sop_uid] = {
                "path": path,
                "series_uid": str(ds.SeriesInstanceUID)
            }

    except Exception:
        continue

print("CT SOP instances indexed:", len(ct_index))


# ============================================================
# STEP 2: LOAD MATCH REPORT
# ============================================================

matches = pd.read_csv(MATCH_CSV)

case_results = []
slice_results = []
component_results = []

# 2D 8-connected neighborhood
structure_2d = ndimage.generate_binary_structure(
    2, CONNECTIVITY_2D
)

# 3D 26-connected neighborhood
structure_3d = ndimage.generate_binary_structure(
    3, CONNECTIVITY_3D
)


# ============================================================
# STEP 3: PROCESS EACH SEG OBJECT
# ============================================================

print("\nProcessing 3D mask integrity...")

for case_index, row in matches.iterrows():

    filename = str(row["seg_file"])
    seg_path = SEG_ROOT / filename
    expected_series = str(row["candidate_ct_series_uid"])

    try:

        ds = pydicom.dcmread(str(seg_path))

        pixel_array = ds.pixel_array

        if pixel_array.ndim == 2:
            pixel_array = pixel_array[np.newaxis, ...]

        frames = getattr(
            ds, "PerFrameFunctionalGroupsSequence", []
        )

        if len(frames) != pixel_array.shape[0]:
            raise ValueError(
                "Pixel array and frame metadata count mismatch"
            )

        shared = get_sequence_item(
            ds, "SharedFunctionalGroupsSequence"
        )

        frame_records = []

        # ----------------------------------------------------
        # Extract mask and spatial position for every frame
        # ----------------------------------------------------

        for frame_index, frame in enumerate(frames):

            mask = pixel_array[frame_index] > 0

            position = get_frame_position(
                frame, shared
            )

            orientation = get_frame_orientation(
                frame, shared
            )

            spacing = get_pixel_spacing(
                frame, shared
            )

            sop_uid = get_frame_reference(frame)

            if position is None or orientation is None:
                raise ValueError(
                    f"Missing spatial metadata at frame "
                    f"{frame_index + 1}"
                )

            if spacing is None:
                raise ValueError(
                    f"Missing pixel spacing at frame "
                    f"{frame_index + 1}"
                )

            ct_info = ct_index.get(sop_uid)

            if ct_info is None:
                raise ValueError(
                    f"Referenced CT image not found at frame "
                    f"{frame_index + 1}"
                )

            if ct_info["series_uid"] != expected_series:
                raise ValueError(
                    f"Wrong CT series at frame {frame_index + 1}"
                )

            # DICOM orientation:
            # first three values = direction of image columns
            # next three values = direction of image rows
            normal = np.cross(
                orientation[:3],
                orientation[3:]
            )

            normal = normal / np.linalg.norm(normal)

            projected_position = float(
                np.dot(position, normal)
            )

            foreground = int(mask.sum())

            component_count_2d, largest_2d = (
                largest_component_size(mask, structure_2d)
            )

            frame_records.append({
                "frame_number": frame_index + 1,
                "mask": mask,
                "position": projected_position,
                "pixel_spacing": spacing,
                "foreground_pixels": foreground,
                "component_count_2d": component_count_2d,
                "largest_component_2d": largest_2d,
                "sop_uid": sop_uid
            })

        # ----------------------------------------------------
        # Sort frames by physical slice position
        # ----------------------------------------------------

        frame_records.sort(
            key=lambda item: item["position"]
        )

        positions = np.array([
            item["position"] for item in frame_records
        ])

        differences = np.diff(positions)

        positive_differences = differences[
            differences > 1e-5
        ]

        if len(positive_differences) == 0:
            raise ValueError(
                "Cannot determine slice spacing"
            )

        median_spacing = float(
            np.median(positive_differences)
        )

        spacing_std = float(
            np.std(positive_differences)
        )

        large_gaps = differences > (
            GAP_FACTOR * median_spacing
        )

        duplicate_positions = int(
            np.sum(differences <= 1e-5)
        )

        # ----------------------------------------------------
        # Slice-level measurements
        # ----------------------------------------------------

        areas = np.array([
            item["foreground_pixels"]
            for item in frame_records
        ], dtype=float)

        nonempty = areas > 0

        area_changes = []

        for i in range(1, len(areas)):

            previous = areas[i - 1]
            current = areas[i]

            if previous == 0 and current == 0:
                change = 0.0

            elif previous == 0 or current == 0:
                change = 1.0

            else:
                change = abs(
                    current - previous
                ) / max(previous, current)

            area_changes.append(change)

            slice_results.append({
                "seg_file": filename,
                "sorted_slice_number": i + 1,
                "original_frame_number": (
                    frame_records[i]["frame_number"]
                ),
                "position_mm": positions[i],
                "spacing_from_previous_mm": differences[i - 1],
                "foreground_pixels": int(current),
                "component_count_2d": (
                    frame_records[i]["component_count_2d"]
                ),
                "largest_component_pixels": (
                    frame_records[i]["largest_component_2d"]
                ),
                "relative_area_change": change,
                "large_area_change": (
                    change >= AREA_CHANGE_THRESHOLD
                ),
                "large_slice_gap": bool(large_gaps[i - 1])
            })

        # ----------------------------------------------------
        # Approximate physical volume
        # ----------------------------------------------------

        pixel_spacing = np.median(
            np.stack([
                item["pixel_spacing"]
                for item in frame_records
            ]),
            axis=0
        )

        pixel_area_mm2 = float(
            pixel_spacing[0] * pixel_spacing[1]
        )

        volume_mm3 = (
            float(areas.sum())
            * pixel_area_mm2
            * median_spacing
        )

        volume_ml = volume_mm3 / 1000.0

        # ----------------------------------------------------
        # 3D connected-component analysis
        # ----------------------------------------------------

        mask_stack = np.stack([
            item["mask"] for item in frame_records
        ], axis=0)

        # Do not allow a 3D component to bridge a large
        # unannotated physical slice gap.
        split_indices = (
            np.where(large_gaps)[0] + 1
        ).tolist()

        boundaries = [0] + split_indices + [
            len(frame_records)
        ]

        total_3d_components = 0
        largest_3d_component = 0
        component_sizes = []

        for run_index in range(len(boundaries) - 1):

            start = boundaries[run_index]
            end = boundaries[run_index + 1]

            run_mask = mask_stack[start:end]

            labels, component_count = ndimage.label(
                run_mask, structure=structure_3d
            )

            if component_count > 0:

                sizes = np.bincount(
                    labels.ravel()
                )[1:]

                total_3d_components += component_count

                largest_3d_component = max(
                    largest_3d_component,
                    int(sizes.max())
                )

                component_sizes.extend(
                    [int(value) for value in sizes]
                )

        # Save component sizes for inspection.
        for component_index, size in enumerate(
            sorted(component_sizes, reverse=True), start=1
        ):
            component_results.append({
                "seg_file": filename,
                "component_rank": component_index,
                "component_voxels": size
            })

        # ----------------------------------------------------
        # Continuity statistics
        # ----------------------------------------------------

        max_area_change = (
            max(area_changes)
            if area_changes else 0.0
        )

        large_area_change_count = sum(
            value >= AREA_CHANGE_THRESHOLD
            for value in area_changes
        )

        # ----------------------------------------------------
        # Case-level status
        # ----------------------------------------------------

        review_reasons = []

        if not np.any(nonempty):
            review_reasons.append("EMPTY_MASK")

        if total_3d_components > 1:
            review_reasons.append("MULTIPLE_3D_COMPONENTS")

        if np.any(large_gaps):
            review_reasons.append("LARGE_SLICE_GAPS")

        if duplicate_positions:
            review_reasons.append("DUPLICATE_SLICE_POSITIONS")

        if large_area_change_count > 0:
            review_reasons.append("LARGE_SLICE_AREA_CHANGES")

        if spacing_std > 0.2 * median_spacing:
            review_reasons.append("VARIABLE_SLICE_SPACING")

        status = (
            "REVIEW_REQUIRED"
            if review_reasons
            else "PASS"
        )

        case_results.append({
            "seg_file": filename,
            "patient_id": str(
                getattr(ds, "PatientID", "")
            ),
            "frame_count": len(frame_records),
            "nonempty_slices": int(nonempty.sum()),
            "empty_slices": int((~nonempty).sum()),
            "total_foreground_pixels": int(areas.sum()),
            "median_slice_spacing_mm": median_spacing,
            "slice_spacing_std_mm": spacing_std,
            "large_gap_count": int(large_gaps.sum()),
            "duplicate_position_count": duplicate_positions,
            "pixel_spacing_row_mm": float(pixel_spacing[0]),
            "pixel_spacing_column_mm": float(pixel_spacing[1]),
            "approximate_mask_volume_ml": volume_ml,
            "component_count_2d_total": int(
                sum(
                    item["component_count_2d"]
                    for item in frame_records
                )
            ),
            "component_count_3d": total_3d_components,
            "largest_3d_component_voxels": (
                largest_3d_component
            ),
            "maximum_relative_area_change": max_area_change,
            "large_area_change_count": (
                large_area_change_count
            ),
            "status": status,
            "review_reasons": ";".join(review_reasons),
            "error": ""
        })

    except Exception as error:

        case_results.append({
            "seg_file": filename,
            "status": "AUDIT_ERROR",
            "error": str(error)
        })

    print(
        f"Processed {case_index + 1}/{len(matches)}: {filename}"
    )


# ============================================================
# STEP 4: SAVE REPORTS
# ============================================================

case_df = pd.DataFrame(case_results)
slice_df = pd.DataFrame(slice_results)
component_df = pd.DataFrame(component_results)

case_path = OUTPUT_DIR / "tcia_3d_mask_case_report.csv"
slice_path = OUTPUT_DIR / "tcia_3d_mask_slice_report.csv"
component_path = OUTPUT_DIR / "tcia_3d_component_report.csv"

case_df.to_csv(case_path, index=False)
slice_df.to_csv(slice_path, index=False)
component_df.to_csv(component_path, index=False)


# ============================================================
# STEP 5: VOLUME DISTRIBUTION PLOT
# ============================================================

valid_volume = case_df[
    case_df["approximate_mask_volume_ml"].notna()
]

if not valid_volume.empty:

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        valid_volume["approximate_mask_volume_ml"],
        bins=15,
        edgecolor="black"
    )

    ax.set_title(
        "TCIA Pancreas Mask Approximate Volume Distribution"
    )

    ax.set_xlabel("Approximate volume (mL)")
    ax.set_ylabel("Number of subjects")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "tcia_pancreas_volume_distribution.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# STEP 6: SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("SCRIPT 39 AUDIT SUMMARY")
print("=" * 72)

print("Cases processed:", len(case_df))

if not case_df.empty:

    print(
        "Successful audits:",
        (case_df["error"].fillna("") == "").sum()
    )

    print(
        "Cases passing all screening checks:",
        (case_df["status"] == "PASS").sum()
    )

    print(
        "Cases requiring review:",
        (case_df["status"] == "REVIEW_REQUIRED").sum()
    )

    print(
        "Audit errors:",
        (case_df["status"] == "AUDIT_ERROR").sum()
    )

    print("\n3D COMPONENT SUMMARY")

    if "component_count_3d" in case_df:
        print(
            case_df["component_count_3d"].describe()
        )

    print("\nAPPROXIMATE MASK VOLUME SUMMARY")

    if "approximate_mask_volume_ml" in case_df:
        print(
            case_df["approximate_mask_volume_ml"].describe()
        )

    print("\nREVIEW CASES")

    review_df = case_df[
        case_df["status"] != "PASS"
    ]

    if review_df.empty:
        print("No review cases.")
    else:
        print(
            review_df[
                [
                    "seg_file",
                    "status",
                    "review_reasons",
                    "error"
                ]
            ].to_string(index=False)
        )

print("\nREPORTS SAVED:")
print(case_path)
print(slice_path)
print(component_path)

print(
    OUTPUT_DIR / "tcia_pancreas_volume_distribution.png"
)

print("\nSCRIPT 39 COMPLETED")
