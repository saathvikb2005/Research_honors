
from pathlib import Path
import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt

# ============================================================
# SCRIPT 42: TARGETED CT-SEG FRAME OVERLAY AUDIT
# ============================================================

print("=" * 72)
print("SCRIPT 42: TARGETED CT-SEG FRAME OVERLAY AUDIT")
print("=" * 72)

# ---------------- PATHS --------------------------------------

CT_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-1 website\pancreas_ct"
)

SEG_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\TCIA_Pancreas_SEG"
    r"\Extracted\Pancreas-CT-SEG"
)

INPUT_CSV = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
    r"\3d_mask_integrity_audit\slice_continuity_review"
    r"\tcia_slice_continuity_per_frame.csv"
)

OUTPUT_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
    r"\3d_mask_integrity_audit\targeted_ct_seg_review"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- CONFIGURATION -----------------------------

TARGET_CASES = [
    "PANCREAS_0016.dcm",
    "PANCREAS_0018.dcm",
    "PANCREAS_0066.dcm",
    "PANCREAS_0069.dcm",
    "PANCREAS_0074.dcm",
]

NEIGHBOR_RADIUS = 2
AREA_THRESHOLD = 100
AREA_RATIO_THRESHOLD = 3.0

# ---------------- HELPER FUNCTIONS ---------------------------

def find_seg_file(filename):
    matches = list(SEG_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(filename)
    return matches[0]


def get_frame_reference(frame):
    """Find original CT SOP Instance UID for a SEG frame."""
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

    if len(references) != 1:
        raise ValueError(
            f"Expected one CT reference, found {len(references)}"
        )

    return next(iter(references))


def decode_ct(ds):
    image = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    return image * slope + intercept


def apply_window(image, ds):
    center = getattr(ds, "WindowCenter", None)
    width = getattr(ds, "WindowWidth", None)

    if center is not None and width is not None:
        if hasattr(center, "__len__"):
            center = float(center[0])
        else:
            center = float(center)

        if hasattr(width, "__len__"):
            width = float(width[0])
        else:
            width = float(width)

        if width > 1:
            return np.clip(
                image,
                center - width / 2,
                center + width / 2
            )

    low, high = np.percentile(image, [1, 99])
    return np.clip(image, low, high)


def frame_position(ds, index):
    try:
        item = ds.PerFrameFunctionalGroupsSequence[index]
        position = item.PlanePositionSequence[0].ImagePositionPatient
        return np.asarray(position, dtype=float)
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def frame_orientation(ds, index):
    try:
        item = ds.PerFrameFunctionalGroupsSequence[index]
        orientation = (
            item.PlaneOrientationSequence[0].ImageOrientationPatient
        )
        return np.asarray(orientation, dtype=float)
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def sort_seg_frames(mask_volume, ds):
    positions = [
        frame_position(ds, i)
        for i in range(len(mask_volume))
    ]

    orientations = [
        frame_orientation(ds, i)
        for i in range(len(mask_volume))
    ]

    if all(p is not None for p in positions):
        if all(o is not None for o in orientations):
            normal = np.cross(
                orientations[0][:3],
                orientations[0][3:]
            )
            coordinates = [
                float(np.dot(p, normal)) for p in positions
            ]
        else:
            coordinates = [float(p[2]) for p in positions]

        order = np.argsort(coordinates)

        return (
            mask_volume[order],
            [positions[i] for i in order],
            order.tolist(),
            "physical_position"
        )

    return (
        mask_volume,
        positions,
        list(range(len(mask_volume))),
        "stored_frame_order"
    )


# ---------------- STEP 1: LOAD SCRIPT 41 REPORT --------------

print("\nLoading Script 41 frame report...")

frame_df = pd.read_csv(INPUT_CSV)

required_columns = {
    "seg_file",
    "ordered_slice_index",
    "foreground_pixels",
    "area_change_ratio",
    "empty_between_positive_slices"
}

missing_columns = required_columns - set(frame_df.columns)

if missing_columns:
    raise ValueError(
        f"Missing Script 41 columns: {missing_columns}"
    )

# ---------------- STEP 2: INDEX CT SOP INSTANCES ------------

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

        uid = str(getattr(ds, "SOPInstanceUID", ""))

        if uid:
            if uid in ct_index:
                raise ValueError(
                    f"Duplicate CT SOP UID detected: {uid}"
                )
            ct_index[uid] = path

    except ValueError:
        raise
    except Exception:
        continue

print("CT SOP instances indexed:", len(ct_index))

# ---------------- STEP 3: IDENTIFY TARGET FRAMES ------------

def select_event_frames(case_rows, frame_count):
    selected = set()

    for _, row in case_rows.iterrows():
        index = int(row["ordered_slice_index"])
        area = int(row["foreground_pixels"])

        ratio = pd.to_numeric(
            row["area_change_ratio"],
            errors="coerce"
        )

        is_empty_gap = (
            str(row["empty_between_positive_slices"]).lower()
            == "true"
        )

        is_tiny = 0 < area < AREA_THRESHOLD

        is_area_change = (
            pd.notna(ratio)
            and ratio >= AREA_RATIO_THRESHOLD
            and area >= AREA_THRESHOLD
        )

        if is_empty_gap or is_tiny or is_area_change:
            for neighbor in range(
                index - NEIGHBOR_RADIUS,
                index + NEIGHBOR_RADIUS + 1
            ):
                if 0 <= neighbor < frame_count:
                    selected.add(neighbor)

    # Include the first and last annotated frames for boundary review.
    if frame_count:
        selected.update(
            range(min(3, frame_count))
        )
        selected.update(
            range(max(0, frame_count - 3), frame_count)
        )

    return sorted(selected)


# ---------------- STEP 4: PROCESS CASES ----------------------

overlay_records = []
case_records = []

for case_number, filename in enumerate(
    TARGET_CASES, start=1
):

    print(
        f"\nProcessing {case_number}/{len(TARGET_CASES)}: "
        f"{filename}"
    )

    try:
        seg_path = find_seg_file(filename)
        ds = pydicom.dcmread(str(seg_path))

        pixels = np.asarray(ds.pixel_array)

        if pixels.ndim == 2:
            pixels = pixels[np.newaxis, ...]

        if pixels.ndim == 4:
            raise ValueError(
                f"Unexpected multi-segment pixel shape: {pixels.shape}"
            )

        if pixels.ndim != 3:
            raise ValueError(
                f"Unexpected SEG pixel shape: {pixels.shape}"
            )

        mask_volume = (pixels > 0).astype(np.uint8)

        if len(ds.PerFrameFunctionalGroupsSequence) != len(mask_volume):
            raise ValueError(
                "Frame count does not match functional groups"
            )

        # Store original frame references before sorting.
        references = [
            get_frame_reference(frame)
            for frame in ds.PerFrameFunctionalGroupsSequence
        ]

        mask_volume, positions, order, order_method = (
            sort_seg_frames(mask_volume, ds)
        )

        references = [references[i] for i in order]

        frame_count = len(mask_volume)

        case_rows = frame_df[
            frame_df["seg_file"] == filename
        ].copy()

        if len(case_rows) != frame_count:
            raise ValueError(
                "Script 41 frame count does not match Script 42"
            )

        # Script 41 indices correspond to the same ordered sequence.
        case_rows = case_rows.sort_values(
            "ordered_slice_index"
        )

        selected_frames = select_event_frames(
            case_rows, frame_count
        )

        case_overlay_dir = OUTPUT_DIR / Path(filename).stem
        case_overlay_dir.mkdir(
            parents=True, exist_ok=True
        )

        case_success = 0

        for ordered_index in selected_frames:

            original_index = order[ordered_index]
            ct_uid = references[ordered_index]

            if ct_uid not in ct_index:
                raise ValueError(
                    f"CT SOP reference not found: {ct_uid}"
                )

            ct_path = ct_index[ct_uid]
            ct_ds = pydicom.dcmread(str(ct_path))

            ct_image = decode_ct(ct_ds)
            mask = mask_volume[ordered_index]

            if mask.shape != ct_image.shape:
                raise ValueError(
                    f"Shape mismatch at ordered frame "
                    f"{ordered_index}: SEG {mask.shape}, "
                    f"CT {ct_image.shape}"
                )

            # Validate referenced CT image geometry.
            if hasattr(ct_ds, "ImagePositionPatient"):
                ct_position = np.asarray(
                    ct_ds.ImagePositionPatient, dtype=float
                )

                seg_position = positions[ordered_index]

                if seg_position is not None:
                    if not np.allclose(
                        ct_position,
                        seg_position,
                        atol=0.1
                    ):
                        raise ValueError(
                            f"Image position mismatch at frame "
                            f"{ordered_index}"
                        )

            windowed = apply_window(ct_image, ct_ds)

            fig, ax = plt.subplots(figsize=(8, 8))

            ax.imshow(windowed, cmap="gray")

            ax.imshow(
                np.ma.masked_where(mask == 0, mask),
                cmap="spring",
                alpha=0.45,
                interpolation="none"
            )

            area = int(mask.sum())

            ax.set_title(
                f"{filename}\n"
                f"Ordered slice: {ordered_index} | "
                f"Original frame: {original_index} | "
                f"Mask pixels: {area}"
            )

            ax.axis("off")

            output_image = (
                case_overlay_dir
                / f"slice_{ordered_index:03d}_frame_{original_index:03d}.png"
            )

            plt.tight_layout()
            plt.savefig(
                output_image,
                dpi=160,
                bbox_inches="tight"
            )
            plt.close()

            overlay_records.append({
                "seg_file": filename,
                "ordered_slice_index": ordered_index,
                "original_frame_index": original_index,
                "ct_sop_instance_uid": ct_uid,
                "ct_path": str(ct_path),
                "foreground_pixels": area,
                "ct_seg_shape_match": True,
                "ct_seg_position_match": True,
                "overlay_path": str(output_image),
                "status": "SUCCESS"
            })

            case_success += 1

        case_records.append({
            "seg_file": filename,
            "frame_count": frame_count,
            "selected_frames": len(selected_frames),
            "successful_overlays": case_success,
            "frame_order_method": order_method,
            "status": "SUCCESS",
            "error": ""
        })

        print(
            f"  Selected frames: {len(selected_frames)} | "
            f"Overlays generated: {case_success}"
        )

    except Exception as exc:

        print("  ERROR:", exc)

        case_records.append({
            "seg_file": filename,
            "frame_count": np.nan,
            "selected_frames": np.nan,
            "successful_overlays": 0,
            "frame_order_method": "",
            "status": "ERROR",
            "error": str(exc)
        })


# ---------------- STEP 5: SAVE REPORTS -----------------------

overlay_df = pd.DataFrame(overlay_records)
case_df = pd.DataFrame(case_records)

overlay_csv = (
    OUTPUT_DIR / "tcia_targeted_overlay_frame_report.csv"
)

case_csv = (
    OUTPUT_DIR / "tcia_targeted_overlay_case_report.csv"
)

overlay_df.to_csv(overlay_csv, index=False)
case_df.to_csv(case_csv, index=False)


# ---------------- STEP 6: SUMMARY ----------------------------

print("\n" + "=" * 72)
print("SCRIPT 42 SUMMARY")
print("=" * 72)

print("Cases selected:", len(TARGET_CASES))
print(
    "Successful cases:",
    (case_df["status"] == "SUCCESS").sum()
)
print(
    "Cases with errors:",
    (case_df["status"] == "ERROR").sum()
)
print("Total overlays generated:", len(overlay_df))

print("\nCASE RESULTS:")
print(
    case_df[
        [
            "seg_file",
            "selected_frames",
            "successful_overlays",
            "status"
        ]
    ].to_string(index=False)
)

print("\nREPORTS:")
print(case_csv)
print(overlay_csv)

print("\nOVERLAY DIRECTORY:")
print(OUTPUT_DIR)

print("\nSCRIPT 42 COMPLETED")
