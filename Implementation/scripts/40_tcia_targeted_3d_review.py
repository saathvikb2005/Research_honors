
from pathlib import Path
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

AUDIT_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\control_cohort_audit"
    r"\3d_mask_integrity_audit"
)

CASE_REPORT = AUDIT_DIR / "tcia_3d_mask_case_report.csv"

OUTPUT_DIR = AUDIT_DIR / "targeted_review"
OVERLAY_DIR = OUTPUT_DIR / "overlays"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CONFIGURATION
# ============================================================

# Include all flagged cases and two large-volume cases.
EXTRA_CASES = [
    "PANCREAS_0061.dcm",
    "PANCREAS_0021.dcm"
]

CONNECTIVITY = 3

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_item(ds, name):
    seq = getattr(ds, name, None)
    return seq[0] if seq else None


def get_reference(frame):
    refs = set()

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
                refs.add(str(uid))

    return next(iter(refs)) if len(refs) == 1 else None


def get_spatial_metadata(frame, shared):

    position_item = get_item(
        frame, "PlanePositionSequence"
    )
    if position_item is None:
        position_item = get_item(
            shared, "PlanePositionSequence"
        )

    orientation_item = get_item(
        frame, "PlaneOrientationSequence"
    )
    if orientation_item is None:
        orientation_item = get_item(
            shared, "PlaneOrientationSequence"
        )

    spacing_item = get_item(
        frame, "PixelMeasuresSequence"
    )
    if spacing_item is None:
        spacing_item = get_item(
            shared, "PixelMeasuresSequence"
        )

    if (
        position_item is None
        or orientation_item is None
        or spacing_item is None
    ):
        raise ValueError("Missing spatial metadata")

    position = np.asarray(
        position_item.ImagePositionPatient,
        dtype=float
    )

    orientation = np.asarray(
        orientation_item.ImageOrientationPatient,
        dtype=float
    )

    spacing = np.asarray(
        spacing_item.PixelSpacing,
        dtype=float
    )

    normal = np.cross(
        orientation[:3],
        orientation[3:]
    )
    normal /= np.linalg.norm(normal)

    projected_position = float(
        np.dot(position, normal)
    )

    return projected_position, spacing


def decode_ct(ds):
    image = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    return image * slope + intercept


def display_window(image, ds):
    center = getattr(ds, "WindowCenter", None)
    width = getattr(ds, "WindowWidth", None)

    if center is not None and width is not None:
        center = float(
            center[0] if hasattr(center, "__len__") else center
        )
        width = float(
            width[0] if hasattr(width, "__len__") else width
        )

        if width > 1:
            return np.clip(
                image,
                center - width / 2,
                center + width / 2
            )

    low, high = np.percentile(image, [1, 99])
    return np.clip(image, low, high)


# ============================================================
# STEP 1: READ SCRIPT 39 RESULTS
# ============================================================

print("=" * 72)
print("SCRIPT 40: TCIA TARGETED 3D MASK REVIEW")
print("=" * 72)

case_df = pd.read_csv(CASE_REPORT)

flagged = case_df[
    case_df["status"] == "REVIEW_REQUIRED"
]["seg_file"].dropna().tolist()

selected_files = sorted(
    set(flagged + EXTRA_CASES)
)

print("\nFlagged cases:", len(flagged))
print("Additional volume cases:", len(EXTRA_CASES))
print("Total cases selected:", len(selected_files))


# ============================================================
# STEP 2: INDEX CT SOP INSTANCES
# ============================================================

print("\nIndexing CT files...")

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

        uid = str(
            getattr(ds, "SOPInstanceUID", "")
        )

        if uid:
            ct_index[uid] = path

    except Exception:
        continue

print("CT SOP instances:", len(ct_index))


# ============================================================
# STEP 3: REVIEW EACH SELECTED SEG OBJECT
# ============================================================

structure = ndimage.generate_binary_structure(
    3, CONNECTIVITY
)

review_results = []
component_results = []

for case_number, filename in enumerate(
    selected_files, start=1
):

    print(
        f"\nReviewing {case_number}/{len(selected_files)}: "
        f"{filename}"
    )

    try:

        seg_path = SEG_ROOT / filename
        ds = pydicom.dcmread(str(seg_path))

        pixels = ds.pixel_array

        if pixels.ndim == 2:
            pixels = pixels[np.newaxis, ...]

        frames = ds.PerFrameFunctionalGroupsSequence
        shared = get_item(
            ds, "SharedFunctionalGroupsSequence"
        )

        records = []

        for i, frame in enumerate(frames):

            uid = get_reference(frame)

            if uid not in ct_index:
                raise ValueError(
                    f"Missing CT reference at frame {i + 1}"
                )

            position, spacing = get_spatial_metadata(
                frame, shared
            )

            records.append({
                "mask": pixels[i] > 0,
                "position": position,
                "spacing": spacing,
                "ct_path": ct_index[uid],
                "original_frame": i + 1
            })

        records.sort(
            key=lambda item: item["position"]
        )

        mask_stack = np.stack([
            record["mask"] for record in records
        ])

        # ----------------------------------------------------
        # 3D connected components
        # ----------------------------------------------------

        labels, component_count = ndimage.label(
            mask_stack,
            structure=structure
        )

        component_sizes = np.bincount(
            labels.ravel()
        )[1:]

        component_sizes = sorted(
            [int(value) for value in component_sizes],
            reverse=True
        )

        total_foreground = int(mask_stack.sum())

        for rank, size in enumerate(
            component_sizes, start=1
        ):
            component_results.append({
                "seg_file": filename,
                "component_rank": rank,
                "component_voxels": size,
                "percentage_of_mask": (
                    100 * size / total_foreground
                    if total_foreground else 0
                )
            })

        # ----------------------------------------------------
        # Select three representative nonempty slices
        # ----------------------------------------------------

        areas = np.array([
            record["mask"].sum()
            for record in records
        ])

        nonempty_indices = np.where(areas > 0)[0]

        if len(nonempty_indices) == 0:
            raise ValueError("Empty 3D mask")

        selected_positions = np.linspace(
            0,
            len(nonempty_indices) - 1,
            min(3, len(nonempty_indices))
        ).round().astype(int)

        selected_indices = [
            int(nonempty_indices[position])
            for position in selected_positions
        ]

        # ----------------------------------------------------
        # Create multi-slice overlay figure
        # ----------------------------------------------------

        fig, axes = plt.subplots(
            1, len(selected_indices),
            figsize=(7 * len(selected_indices), 7)
        )

        if len(selected_indices) == 1:
            axes = [axes]

        for ax, slice_index in zip(
            axes, selected_indices
        ):

            record = records[slice_index]

            ct_ds = pydicom.dcmread(
                str(record["ct_path"])
            )

            ct_image = decode_ct(ct_ds)
            ct_image = display_window(ct_image, ct_ds)

            mask = record["mask"]

            if mask.shape != ct_image.shape:
                raise ValueError(
                    f"CT/SEG shape mismatch in {filename}"
                )

            # Show each 3D component using a different label.
            component_slice = labels[slice_index]

            ax.imshow(
                ct_image,
                cmap="gray"
            )

            ax.imshow(
                np.ma.masked_where(
                    component_slice == 0,
                    component_slice
                ),
                cmap="tab10",
                alpha=0.50,
                interpolation="none",
                vmin=1,
                vmax=max(component_count, 1)
            )

            ax.set_title(
                f"Frame {record['original_frame']}\n"
                f"Foreground: {int(mask.sum())}"
            )

            ax.axis("off")

        fig.suptitle(
            f"{filename} | "
            f"3D components: {component_count}",
            fontsize=15
        )

        fig.tight_layout()

        image_path = (
            OVERLAY_DIR /
            (Path(filename).stem + "_3d_review.png")
        )

        fig.savefig(
            image_path,
            dpi=140,
            bbox_inches="tight"
        )

        plt.close(fig)

        # ----------------------------------------------------
        # Case review summary
        # ----------------------------------------------------

        review_results.append({
            "seg_file": filename,
            "frame_count": len(records),
            "total_foreground_pixels": total_foreground,
            "component_count_3d": component_count,
            "largest_component_voxels": (
                component_sizes[0] if component_sizes else 0
            ),
            "second_component_voxels": (
                component_sizes[1]
                if len(component_sizes) > 1 else 0
            ),
            "largest_component_percentage": (
                100 * component_sizes[0] / total_foreground
                if component_sizes and total_foreground else 0
            ),
            "overlay_file": str(image_path),
            "status": "REVIEW_IMAGE_GENERATED",
            "error": ""
        })

    except Exception as error:

        review_results.append({
            "seg_file": filename,
            "status": "AUDIT_ERROR",
            "error": str(error)
        })


# ============================================================
# STEP 4: SAVE REPORTS
# ============================================================

review_df = pd.DataFrame(review_results)
component_df = pd.DataFrame(component_results)

review_path = (
    OUTPUT_DIR / "tcia_targeted_3d_review_report.csv"
)

component_path = (
    OUTPUT_DIR / "tcia_targeted_component_report.csv"
)

review_df.to_csv(review_path, index=False)
component_df.to_csv(component_path, index=False)


# ============================================================
# STEP 5: SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("SCRIPT 40 SUMMARY")
print("=" * 72)

print("Selected cases:", len(selected_files))
print(
    "Successful image generations:",
    (review_df["status"] == "REVIEW_IMAGE_GENERATED").sum()
)
print(
    "Audit errors:",
    (review_df["status"] == "AUDIT_ERROR").sum()
)

print("\nCOMPONENT REVIEW")

if not component_df.empty:
    print(
        component_df.groupby("seg_file").size().describe()
    )

print("\nCASE REPORT:")
print(review_path)

print("\nCOMPONENT REPORT:")
print(component_path)

print("\nOVERLAY DIRECTORY:")
print(OVERLAY_DIR)

print("\nSCRIPT 40 COMPLETED")

