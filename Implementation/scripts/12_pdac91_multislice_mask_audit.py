
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

from scipy import ndimage

# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

CT_DIR = BASE / "Volumes"
PANCREAS_DIR = BASE / "Pancreas_Masks"
TUMOR_DIR = BASE / "Tumor_Masks"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit\multislice_audit"
)

CONTACT_DIR = OUT / "contact_sheets"
OUT.mkdir(parents=True, exist_ok=True)
CONTACT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUT / "pdac91_multislice_integrity_report.csv"

# Five positions across the tumor extent
SLICE_POSITIONS = [0.0, 0.25, 0.50, 0.75, 1.0]

# Four cases per contact sheet
CASES_PER_PAGE = 4

# ============================================================
# IDENTIFIER NORMALIZATION
# ============================================================

def normalize_id(filename):
    name = filename

    if name.endswith(".nii.gz"):
        name = name[:-7]

    for suffix in ("_pancreas", "_tumor"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]

    return name.replace("-", "_")


def inventory(folder):
    result = {}

    for path in folder.glob("*.nii.gz"):
        case_id = normalize_id(path.name)
        result.setdefault(case_id, []).append(path)

    return result


ct_files = inventory(CT_DIR)
pancreas_files = inventory(PANCREAS_DIR)
tumor_files = inventory(TUMOR_DIR)

case_ids = sorted(
    set(ct_files) & set(pancreas_files) & set(tumor_files)
)

print("Cases available for audit:", len(case_ids))


# ============================================================
# HELPERS
# ============================================================

def get_axial_axis(image):
    """
    Find the array axis corresponding to superior/inferior.
    """

    orientation = nib.aff2axcodes(image.affine)

    axes = [
        i for i, code in enumerate(orientation)
        if code in ("S", "I")
    ]

    if not axes:
        raise ValueError(
            f"Cannot identify axial axis: {orientation}"
        )

    return axes[0], "".join(orientation)


def choose_slices(tumor, axis):
    """
    Select five unique slices across the tumor extent.
    """

    other_axes = tuple(
        i for i in range(3) if i != axis
    )

    counts = tumor.sum(axis=other_axes)

    occupied = np.flatnonzero(counts > 0)

    if len(occupied) == 0:
        return []

    first = int(occupied[0])
    last = int(occupied[-1])

    selected = []

    for position in SLICE_POSITIONS:
        index = round(first + position * (last - first))
        selected.append(int(index))

    return list(dict.fromkeys(selected))


def component_statistics(mask):
    """
    Count connected components and largest component size.
    Uses 26-connectivity in 3D.
    """

    structure = np.ones((3, 3, 3), dtype=np.uint8)

    labels, count = ndimage.label(
        mask,
        structure=structure
    )

    if count == 0:
        return 0, 0, 0.0

    sizes = np.bincount(labels.ravel())[1:]

    largest = int(sizes.max())
    total = int(mask.sum())

    largest_fraction = (
        largest / total if total else 0.0
    )

    return int(count), largest, float(largest_fraction)


# ============================================================
# PROCESS CASES
# ============================================================

records = []
case_visuals = []

for number, case_id in enumerate(case_ids, start=1):

    print(
        f"[{number}/{len(case_ids)}] Auditing {case_id}"
    )

    row = {"case_id": case_id}
    errors = []
    warnings = []

    try:
        ct_img = nib.load(str(ct_files[case_id][0]))
        pancreas_img = nib.load(
            str(pancreas_files[case_id][0])
        )
        tumor_img = nib.load(str(tumor_files[case_id][0]))

        ct = np.asarray(ct_img.dataobj)
        pancreas_raw = np.asarray(
            pancreas_img.dataobj
        )
        tumor_raw = np.asarray(
            tumor_img.dataobj
        )

        pancreas = pancreas_raw > 0
        tumor = tumor_raw > 0

        # Geometry
        axis, orientation = get_axial_axis(ct_img)

        row["ct_shape"] = str(ct.shape)
        row["orientation"] = orientation
        row["voxel_spacing_mm"] = str(
            np.round(ct_img.header.get_zooms()[:3], 4).tolist()
        )

        row["pancreas_voxels"] = int(pancreas.sum())
        row["tumor_voxels"] = int(tumor.sum())

        row["tumor_slices"] = int(
            np.count_nonzero(
                tumor.sum(
                    axis=tuple(
                        i for i in range(3) if i != axis
                    )
                )
            )
        )

        # Connected components
        p_count, p_largest, p_fraction = (
            component_statistics(pancreas)
        )

        t_count, t_largest, t_fraction = (
            component_statistics(tumor)
        )

        row["pancreas_components"] = p_count
        row["pancreas_largest_component_voxels"] = p_largest
        row["pancreas_largest_component_fraction"] = p_fraction

        row["tumor_components"] = t_count
        row["tumor_largest_component_voxels"] = t_largest
        row["tumor_largest_component_fraction"] = t_fraction

        # Tumor/pancreas overlap
        overlap = int(np.count_nonzero(tumor & pancreas))

        row["tumor_inside_pancreas_voxels"] = overlap

        row["tumor_inside_pancreas_fraction"] = (
            overlap / tumor.sum() if tumor.sum() else 0.0
        )

        row["tumor_outside_pancreas_fraction"] = (
            1.0 - row["tumor_inside_pancreas_fraction"]
            if tumor.sum() else np.nan
        )

        # Empty mask checks
        if not pancreas.any():
            errors.append("Empty pancreas mask")

        if not tumor.any():
            errors.append("Empty tumor mask")

        # Geometry checks
        if (
            ct.shape != pancreas.shape
            or ct.shape != tumor.shape
        ):
            errors.append("Shape mismatch")

        if not np.allclose(
            ct_img.affine,
            pancreas_img.affine,
            atol=1e-3,
            rtol=0
        ):
            errors.append("Pancreas affine mismatch")

        if not np.allclose(
            ct_img.affine,
            tumor_img.affine,
            atol=1e-3,
            rtol=0
        ):
            errors.append("Tumor affine mismatch")

        # Review flags: these are not automatic exclusions.
        if p_count > 1:
            warnings.append("Multiple pancreas components")

        if t_count > 1:
            warnings.append("Multiple tumor components")

        if (
            row["tumor_inside_pancreas_fraction"] < 0.50
            and tumor.any()
        ):
            warnings.append(
                "More than half of tumor mask outside pancreas mask"
            )

        if (
            row["tumor_largest_component_fraction"] < 0.80
            and tumor.any()
        ):
            warnings.append(
                "Tumor mask has multiple substantial components"
            )

        if row["tumor_slices"] < 3:
            warnings.append("Tumor occupies fewer than 3 slices")

        # Select five representative slices
        slices = choose_slices(tumor, axis)

        row["selected_slices"] = str(slices)

        # Generate visual panels
        panels = []

        for slice_index in slices:

            ct_slice = np.take(
                ct, slice_index, axis=axis
            ).T

            pancreas_slice = np.take(
                pancreas, slice_index, axis=axis
            ).T

            tumor_slice = np.take(
                tumor, slice_index, axis=axis
            ).T

            ct_slice = np.clip(
                ct_slice, -160, 240
            )

            panels.append(
                (
                    slice_index,
                    ct_slice,
                    pancreas_slice,
                    tumor_slice
                )
            )

        case_visuals.append((case_id, panels))

        if errors:
            row["status"] = "ERROR"
        elif warnings:
            row["status"] = "REVIEW_REQUIRED"
        else:
            row["status"] = "PASS"

        row["warnings"] = "; ".join(warnings)
        row["errors"] = "; ".join(errors)

    except Exception as exc:
        row["status"] = "LOAD_ERROR"
        row["warnings"] = ""
        row["errors"] = str(exc)

    records.append(row)


# ============================================================
# SAVE CSV
# ============================================================

df = pd.DataFrame(records)

df.to_csv(CSV_PATH, index=False)

print("\n========== MASK AUDIT SUMMARY ==========")
print("Total cases:", len(df))
print(df["status"].value_counts().to_string())

print("\nAudit CSV:")
print(CSV_PATH)


# ============================================================
# GENERATE CONTACT SHEETS
# ============================================================

for start in range(0, len(case_visuals), CASES_PER_PAGE):

    batch = case_visuals[
        start:start + CASES_PER_PAGE
    ]

    fig, axes = plt.subplots(
        len(batch),
        5,
        figsize=(20, 4 * len(batch)),
        squeeze=False
    )

    for row_index, (case_id, panels) in enumerate(batch):

        for col_index in range(5):

            ax = axes[row_index, col_index]
            ax.axis("off")

            if col_index >= len(panels):
                continue

            slice_index, ct_slice, p_slice, t_slice = (
                panels[col_index]
            )

            ax.imshow(
                ct_slice,
                cmap="gray",
                origin="lower",
                vmin=-160,
                vmax=240
            )

            if p_slice.any():
                ax.contour(
                    p_slice,
                    levels=[0.5],
                    colors=["lime"],
                    linewidths=0.7
                )

            if t_slice.any():
                ax.contour(
                    t_slice,
                    levels=[0.5],
                    colors=["red"],
                    linewidths=1.0
                )

            ax.set_title(
                f"Slice {slice_index}",
                fontsize=9
            )

        axes[row_index, 0].set_ylabel(
            case_id,
            fontsize=10
        )

    fig.suptitle(
        "PDAC-91 Multi-slice Visual Audit\n"
        "Green: Pancreas | Red: Tumor",
        fontsize=15
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    page_number = start // CASES_PER_PAGE + 1

    output_file = (
        CONTACT_DIR /
        f"contact_sheet_{page_number:02d}.png"
    )

    fig.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_file)


print("\n========== AUDIT COMPLETED ==========")
print("Cases processed:", len(records))
print("Contact sheets:", len(list(CONTACT_DIR.glob("*.png"))))
print("Output directory:", OUT)
