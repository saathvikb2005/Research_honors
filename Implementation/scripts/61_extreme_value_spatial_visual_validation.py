
"""
SCRIPT 61 - EXTREME-VALUE SPATIAL VISUAL VALIDATION

Purpose
-------
Generate targeted visual QC panels for six NIfTI cases identified during
Script 60A. The panels show:
  1. Original CT slice
  2. Extreme-value distribution (< -1024)
  3. Estimated body envelope
  4. Extreme values overlaid on CT
  5. Body envelope overlaid on CT
  6. Pancreas/tumour mask contours and extreme-value locations

This script:
  - Does NOT modify source CT images or masks.
  - Does NOT exclude any cases.
  - Does NOT perform clipping or normalization.
  - Uses a heuristic body envelope, NOT a validated body segmentation.
  - Checks mask shape and affine compatibility before displaying contours.

Run from:
D:\\RESEARCH HONORS\\Implementation

Command:
python .\\scripts\\61_extreme_value_spatial_visual_validation.py
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

from scipy import ndimage
from matplotlib.colors import ListedColormap


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR
    / "results"
    / "cohort_phase"
    / "script53_corrected"
    / "preprocessing_manifest.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "preprocessing"
    / "script61_extreme_value_spatial_visual_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTREME_THRESHOLD = -1024.0
BODY_THRESHOLD = -700.0
BODY_CLOSING_RADIUS = 5

TARGET_CASES = [
    "C3L_00395",
    "C3L_04848",
    "C3N_01382",
    "C3L_03123",
    "pancreas_053",
    "pancreas_136",
]

# Maximum number of slices to display per case.
MAX_SLICES_PER_CASE = 5

# Affine tolerance for mask-to-CT geometry comparison.
AFFINE_ATOL = 1e-4


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def normalize_column_name(value):
    """Normalize column names for flexible manifest lookup."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df, aliases, required=True):
    """Find a manifest column using possible column-name aliases."""

    normalized = {
        normalize_column_name(col): col
        for col in df.columns
    }

    for alias in aliases:
        key = normalize_column_name(alias)
        if key in normalized:
            return normalized[key]

    if required:
        raise ValueError(
            f"Could not find a required manifest column.\n"
            f"Accepted names: {aliases}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def safe_path(value):
    """Convert a manifest path to Path, handling missing values."""

    if value is None or pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() in {"nan", "none", "null"}:
        return None

    return Path(value)


def is_nifti(path):
    if path is None:
        return False

    name = path.name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def load_nifti(path):
    """Load a NIfTI volume as float32 using nibabel scaling."""

    image = nib.load(str(path))
    array = np.asarray(image.dataobj, dtype=np.float32)

    return image, array


def affine_matches(image_a, image_b):
    return np.allclose(
        image_a.affine,
        image_b.affine,
        atol=AFFINE_ATOL,
        rtol=0
    )


# ============================================================
# 3. BODY ENVELOPE ESTIMATION
# ============================================================

def create_body_envelope(ct_volume):
    """
    Estimate the body region independently on each axial slice.

    This is an operational heuristic:
      - CT > -700
      - largest 2D connected component
      - morphological closing
      - hole filling

    It is NOT a validated clinical body segmentation.
    """

    if ct_volume.ndim != 3:
        raise ValueError(
            f"Expected 3D CT volume, got shape {ct_volume.shape}"
        )

    structure_8 = np.ones((3, 3), dtype=bool)

    y, x = np.ogrid[
        -BODY_CLOSING_RADIUS:BODY_CLOSING_RADIUS + 1,
        -BODY_CLOSING_RADIUS:BODY_CLOSING_RADIUS + 1
    ]

    disk = (
        x * x + y * y
        <= BODY_CLOSING_RADIUS * BODY_CLOSING_RADIUS
    )

    envelope = np.zeros(ct_volume.shape, dtype=bool)
    slice_quality = []

    for z in range(ct_volume.shape[2]):

        slice_ct = ct_volume[:, :, z]

        candidate = (
            np.isfinite(slice_ct)
            & (slice_ct > BODY_THRESHOLD)
        )

        labels, component_count = ndimage.label(
            candidate,
            structure=structure_8
        )

        if component_count == 0:
            slice_quality.append({
                "slice_index": z,
                "candidate_pixels": int(candidate.sum()),
                "component_count": 0,
                "envelope_pixels": 0,
                "status": "NO_BODY_COMPONENT",
            })
            continue

        component_sizes = np.bincount(labels.ravel())
        component_sizes[0] = 0

        largest_label = int(np.argmax(component_sizes))

        largest_component = labels == largest_label

        closed = ndimage.binary_closing(
            largest_component,
            structure=disk
        )

        filled = ndimage.binary_fill_holes(closed)

        envelope[:, :, z] = filled

        slice_quality.append({
            "slice_index": z,
            "candidate_pixels": int(candidate.sum()),
            "component_count": int(component_count),
            "envelope_pixels": int(filled.sum()),
            "status": "OK" if filled.any() else "EMPTY_AFTER_PROCESSING",
        })

    return envelope, pd.DataFrame(slice_quality)


# ============================================================
# 4. SLICE SELECTION
# ============================================================

def select_slices(ct, extreme_mask, body_envelope):
    """
    Select slices from:
      - first axial slice
      - middle axial slice
      - last axial slice
      - slice with maximum extreme-value count
      - slice with maximum extreme/body-envelope overlap

    Duplicate slice indices are removed.
    """

    depth = ct.shape[2]

    extreme_counts = extreme_mask.sum(axis=(0, 1))
    body_overlap_counts = (
        extreme_mask & body_envelope
    ).sum(axis=(0, 1))

    candidates = [
        (0, "first_slice"),
        (depth // 2, "middle_slice"),
        (depth - 1, "last_slice"),
    ]

    if extreme_counts.max() > 0:
        candidates.append((
            int(np.argmax(extreme_counts)),
            "maximum_extreme_count"
        ))

    if body_overlap_counts.max() > 0:
        candidates.append((
            int(np.argmax(body_overlap_counts)),
            "maximum_body_overlap"
        ))

    # Preserve the first reason recorded for a duplicate slice.
    selected = {}

    for index, reason in candidates:
        selected.setdefault(index, reason)

    results = [
        {
            "slice_index": index,
            "selection_reason": reason,
            "extreme_voxels": int(extreme_counts[index]),
            "body_overlap_voxels": int(body_overlap_counts[index]),
        }
        for index, reason in selected.items()
    ]

    # Keep the most informative slices if there are more than allowed.
    if len(results) > MAX_SLICES_PER_CASE:

        priority = {
            "maximum_body_overlap": 0,
            "maximum_extreme_count": 1,
            "middle_slice": 2,
            "first_slice": 3,
            "last_slice": 4,
        }

        results.sort(
            key=lambda item: (
                priority.get(item["selection_reason"], 10),
                -item["extreme_voxels"]
            )
        )

        results = results[:MAX_SLICES_PER_CASE]

    return results


# ============================================================
# 5. INTENSITY DISPLAY
# ============================================================

def calculate_display_limits(ct, extreme_mask):
    """
    Calculate display limits from finite non-extreme voxels.
    This is only for visualization; it does not modify the data.
    """

    valid = ct[
        np.isfinite(ct)
        & (~extreme_mask)
    ]

    if valid.size == 0:
        valid = ct[np.isfinite(ct)]

    if valid.size == 0:
        return -1000.0, 1000.0

    low, high = np.percentile(valid, [1, 99])

    if not np.isfinite(low) or not np.isfinite(high) or low >= high:
        return -1000.0, 1000.0

    return float(low), float(high)


# ============================================================
# 6. VISUAL PANEL GENERATION
# ============================================================

def generate_case_figure(
    case_id,
    cohort,
    ct,
    extreme_mask,
    body_envelope,
    selected_slices,
    pancreas_mask=None,
    tumour_mask=None,
    mask_notes=None,
):

    low, high = calculate_display_limits(ct, extreme_mask)

    number_of_slices = len(selected_slices)

    figure, axes = plt.subplots(
        number_of_slices,
        6,
        figsize=(24, 4.5 * number_of_slices),
        squeeze=False
    )

    figure.suptitle(
        f"Script 61 - {case_id} | Cohort: {cohort}\n"
        f"Extreme threshold: CT < {EXTREME_THRESHOLD}",
        fontsize=16,
        fontweight="bold"
    )

    titles = [
        "Original CT",
        "Extreme-value mask",
        "Estimated body envelope",
        "Extreme values over CT",
        "Body envelope over CT",
        "Anatomical masks + extreme values",
    ]

    for row, slice_info in enumerate(selected_slices):

        z = slice_info["slice_index"]

        ct_slice = ct[:, :, z].T
        extreme_slice = extreme_mask[:, :, z].T
        body_slice = body_envelope[:, :, z].T

        # CT is transposed consistently for display.
        axes[row, 0].imshow(
            ct_slice,
            cmap="gray",
            vmin=low,
            vmax=high,
            origin="lower"
        )

        axes[row, 1].imshow(
            extreme_slice,
            cmap=ListedColormap(["black", "red"]),
            vmin=0,
            vmax=1,
            origin="lower"
        )

        axes[row, 2].imshow(
            body_slice,
            cmap=ListedColormap(["black", "cyan"]),
            vmin=0,
            vmax=1,
            origin="lower"
        )

        axes[row, 3].imshow(
            ct_slice,
            cmap="gray",
            vmin=low,
            vmax=high,
            origin="lower"
        )

        if extreme_slice.any():
            axes[row, 3].imshow(
                np.ma.masked_where(
                    ~extreme_slice,
                    extreme_slice
                ),
                cmap=ListedColormap(["red"]),
                alpha=0.65,
                origin="lower"
            )

        axes[row, 4].imshow(
            ct_slice,
            cmap="gray",
            vmin=low,
            vmax=high,
            origin="lower"
        )

        if body_slice.any():
            axes[row, 4].contour(
                body_slice.astype(float),
                levels=[0.5],
                colors=["cyan"],
                linewidths=0.8,
                origin="lower"
            )

        axes[row, 5].imshow(
            ct_slice,
            cmap="gray",
            vmin=low,
            vmax=high,
            origin="lower"
        )

        if extreme_slice.any():
            axes[row, 5].imshow(
                np.ma.masked_where(
                    ~extreme_slice,
                    extreme_slice
                ),
                cmap=ListedColormap(["red"]),
                alpha=0.55,
                origin="lower"
            )

        if pancreas_mask is not None:
            pancreas_slice = pancreas_mask[:, :, z].T

            if pancreas_slice.any():
                axes[row, 5].contour(
                    pancreas_slice.astype(float),
                    levels=[0.5],
                    colors=["lime"],
                    linewidths=0.9,
                    origin="lower"
                )

        if tumour_mask is not None:
            tumour_slice = tumour_mask[:, :, z].T

            if tumour_slice.any():
                axes[row, 5].contour(
                    tumour_slice.astype(float),
                    levels=[0.5],
                    colors=["yellow"],
                    linewidths=1.0,
                    origin="lower"
                )

        for col in range(6):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

            if row == 0:
                axes[row, col].set_title(
                    titles[col],
                    fontsize=10
                )

        axes[row, 0].set_ylabel(
            f"Slice {z}\n"
            f"{slice_info['selection_reason']}\n"
            f"Extreme: {slice_info['extreme_voxels']}\n"
            f"Body overlap: {slice_info['body_overlap_voxels']}",
            fontsize=8
        )

    legend_text = (
        "Overlay legend: Red = extreme values (< -1024); "
        "Cyan = estimated body envelope; "
        "Green = pancreas mask; "
        "Yellow = tumour mask."
    )

    if mask_notes:
        legend_text += "\nMask notes: " + "; ".join(mask_notes)

    figure.text(
        0.5,
        0.012,
        legend_text,
        ha="center",
        fontsize=9
    )

    figure.tight_layout(
        rect=[0, 0.04, 1, 0.94]
    )

    output_path = OUTPUT_DIR / f"{case_id}_spatial_validation.png"

    figure.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(figure)

    return output_path


# ============================================================
# 7. PROCESS ONE CASE
# ============================================================

def process_case(row, columns):

    case_id = str(row[columns["case_id"]])
    cohort = str(row[columns["cohort"]])

    ct_path = safe_path(row[columns["ct_path"]])

    pancreas_path = (
        safe_path(row[columns["pancreas_path"]])
        if columns["pancreas_path"]
        else None
    )

    tumour_path = (
        safe_path(row[columns["tumour_path"]])
        if columns["tumour_path"]
        else None
    )

    result = {
        "case_id": case_id,
        "cohort": cohort,
        "status": "ERROR",
        "ct_path": str(ct_path) if ct_path else None,
        "ct_shape": None,
        "extreme_voxels": None,
        "extreme_fraction": None,
        "body_overlap_voxels": None,
        "pancreas_overlap_voxels": None,
        "tumour_overlap_voxels": None,
        "pancreas_mask_status": "NOT_AVAILABLE",
        "tumour_mask_status": "NOT_AVAILABLE",
        "figure_path": None,
        "notes": "",
    }

    if ct_path is None or not ct_path.exists():
        result["notes"] = "CT path missing or file not found."
        return result, []

    if not is_nifti(ct_path):
        result["notes"] = "CT input is not a NIfTI file."
        return result, []

    print(f"\nProcessing: {case_id} ({cohort})")

    try:
        ct_image, ct = load_nifti(ct_path)

        if ct.ndim != 3:
            raise ValueError(
                f"CT is not 3D. Shape: {ct.shape}"
            )

        finite_mask = np.isfinite(ct)

        extreme_mask = (
            finite_mask
            & (ct < EXTREME_THRESHOLD)
        )

        envelope, slice_quality = create_body_envelope(ct)

        extreme_count = int(extreme_mask.sum())
        finite_count = int(finite_mask.sum())

        extreme_fraction = (
            extreme_count / finite_count
            if finite_count else np.nan
        )

        body_overlap = int(
            (extreme_mask & envelope).sum()
        )

        # ----------------------------------------------------
        # Load and validate pancreas mask
        # ----------------------------------------------------

        pancreas_mask = None

        if pancreas_path is not None and pancreas_path.exists():

            try:
                pancreas_image, pancreas_data = load_nifti(
                    pancreas_path
                )

                if pancreas_data.shape != ct.shape:
                    result["pancreas_mask_status"] = (
                        f"SHAPE_MISMATCH: {pancreas_data.shape}"
                    )

                elif not affine_matches(ct_image, pancreas_image):
                    result["pancreas_mask_status"] = (
                        "AFFINE_MISMATCH"
                    )

                else:
                    pancreas_mask = (
                        np.isfinite(pancreas_data)
                        & (pancreas_data > 0)
                    )

                    result["pancreas_mask_status"] = "PASS"

            except Exception as exc:
                result["pancreas_mask_status"] = (
                    f"LOAD_ERROR: {exc}"
                )

        elif pancreas_path is not None:
            result["pancreas_mask_status"] = "FILE_NOT_FOUND"

        if pancreas_mask is not None:
            pancreas_overlap = int(
                (extreme_mask & pancreas_mask).sum()
            )
        else:
            pancreas_overlap = None

        # ----------------------------------------------------
        # Load and validate tumour mask
        # ----------------------------------------------------

        tumour_mask = None

        if tumour_path is not None and tumour_path.exists():

            try:
                tumour_image, tumour_data = load_nifti(
                    tumour_path
                )

                if tumour_data.shape != ct.shape:
                    result["tumour_mask_status"] = (
                        f"SHAPE_MISMATCH: {tumour_data.shape}"
                    )

                elif not affine_matches(ct_image, tumour_image):
                    result["tumour_mask_status"] = (
                        "AFFINE_MISMATCH"
                    )

                else:
                    tumour_mask = (
                        np.isfinite(tumour_data)
                        & (tumour_data > 0)
                    )

                    result["tumour_mask_status"] = "PASS"

            except Exception as exc:
                result["tumour_mask_status"] = (
                    f"LOAD_ERROR: {exc}"
                )

        elif tumour_path is not None:
            result["tumour_mask_status"] = "FILE_NOT_FOUND"

        if tumour_mask is not None:
            tumour_overlap = int(
                (extreme_mask & tumour_mask).sum()
            )
        else:
            tumour_overlap = None

        # ----------------------------------------------------
        # Select slices
        # ----------------------------------------------------

        selected_slices = select_slices(
            ct,
            extreme_mask,
            envelope
        )

        slice_records = []

        for item in selected_slices:
            slice_records.append({
                "case_id": case_id,
                "cohort": cohort,
                **item,
            })

        # ----------------------------------------------------
        # Generate figure
        # ----------------------------------------------------

        mask_notes = [
            f"Pancreas: {result['pancreas_mask_status']}",
            f"Tumour: {result['tumour_mask_status']}",
        ]

        figure_path = generate_case_figure(
            case_id=case_id,
            cohort=cohort,
            ct=ct,
            extreme_mask=extreme_mask,
            body_envelope=envelope,
            selected_slices=selected_slices,
            pancreas_mask=pancreas_mask,
            tumour_mask=tumour_mask,
            mask_notes=mask_notes,
        )

        # ----------------------------------------------------
        # Save per-case body-envelope slice quality
        # ----------------------------------------------------

        slice_quality.insert(0, "case_id", case_id)
        slice_quality.insert(1, "cohort", cohort)

        quality_path = (
            OUTPUT_DIR
            / f"{case_id}_body_envelope_slice_quality.csv"
        )

        slice_quality.to_csv(
            quality_path,
            index=False
        )

        # ----------------------------------------------------
        # Populate results
        # ----------------------------------------------------

        result.update({
            "status": "PASS",
            "ct_shape": str(ct.shape),
            "extreme_voxels": extreme_count,
            "extreme_fraction": extreme_fraction,
            "body_overlap_voxels": body_overlap,
            "pancreas_overlap_voxels": pancreas_overlap,
            "tumour_overlap_voxels": tumour_overlap,
            "figure_path": str(figure_path),
            "notes": (
                "Visual review required. Body envelope is heuristic."
            ),
        })

        print(f"  CT shape: {ct.shape}")
        print(f"  Extreme voxels: {extreme_count:,}")
        print(f"  Extreme fraction: {extreme_fraction:.6%}")
        print(f"  Body-envelope overlap: {body_overlap:,}")
        print(f"  Pancreas overlap: {pancreas_overlap}")
        print(f"  Tumour overlap: {tumour_overlap}")
        print(f"  Figure: {figure_path}")

        return result, slice_records

    except Exception as exc:

        result["notes"] = (
            f"{type(exc).__name__}: {exc}"
        )

        print(f"  ERROR: {result['notes']}")

        return result, []


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("=" * 72)
    print("SCRIPT 61 - EXTREME-VALUE SPATIAL VISUAL VALIDATION")
    print("=" * 72)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    print(f"\nManifest rows: {len(manifest)}")
    print(f"Manifest columns: {list(manifest.columns)}")

    # --------------------------------------------------------
    # Resolve manifest columns
    # --------------------------------------------------------

    columns = {
        "case_id": find_column(
            manifest,
            ["patient_id", "case_id", "subject_id", "PatientID"]
        ),
        "cohort": find_column(
            manifest,
            ["cohort", "dataset", "source"]
        ),
        "ct_path": find_column(
            manifest,
            ["ct_path", "image_path", "ct_nifti_path", "volume_path"]
        ),
        "pancreas_path": find_column(
            manifest,
            [
                "pancreas_mask_path",
                "pancreas_path",
                "pancreas_nifti_path",
            ],
            required=False
        ),
        "tumour_path": find_column(
            manifest,
            [
                "tumour_mask_path",
                "tumor_mask_path",
                "tumour_path",
                "tumor_path",
                "tumour_nifti_path",
                "tumor_nifti_path",
            ],
            required=False
        ),
    }

    print("\nResolved manifest columns:")

    for key, value in columns.items():
        print(f"  {key}: {value}")

    # --------------------------------------------------------
    # Select target cases
    # --------------------------------------------------------

    manifest["_case_id_string"] = (
        manifest[columns["case_id"]].astype(str).str.strip()
    )

    selected = manifest[
        manifest["_case_id_string"].isin(TARGET_CASES)
    ].copy()

    found_cases = selected["_case_id_string"].tolist()

    missing_cases = sorted(
        set(TARGET_CASES) - set(found_cases)
    )

    print(f"\nRequested cases: {len(TARGET_CASES)}")
    print(f"Cases found: {len(found_cases)}")

    if missing_cases:
        print("\nWARNING - Cases not found in manifest:")

        for case_id in missing_cases:
            print(f"  {case_id}")

    if selected.empty:
        raise RuntimeError(
            "None of the requested cases were found. "
            "Check the manifest case-ID column."
        )

    # --------------------------------------------------------
    # Process cases
    # --------------------------------------------------------

    case_results = []
    all_slice_records = []

    for _, row in selected.iterrows():

        case_result, slice_records = process_case(
            row,
            columns
        )

        case_results.append(case_result)
        all_slice_records.extend(slice_records)

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    case_summary = pd.DataFrame(case_results)

    case_summary.to_csv(
        OUTPUT_DIR / "script61_case_summary.csv",
        index=False
    )

    slice_summary = pd.DataFrame(all_slice_records)

    slice_summary.to_csv(
        OUTPUT_DIR / "script61_selected_slice_summary.csv",
        index=False
    )

    pd.DataFrame({
        "requested_case_id": TARGET_CASES,
        "found_in_manifest": [
            case_id in found_cases
            for case_id in TARGET_CASES
        ],
    }).to_csv(
        OUTPUT_DIR / "script61_case_selection_audit.csv",
        index=False
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    successful = int(
        (case_summary["status"] == "PASS").sum()
    )

    failed = int(
        (case_summary["status"] == "ERROR").sum()
    )

    report_path = OUTPUT_DIR / "script61_audit_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write(
            "SCRIPT 61 - EXTREME-VALUE SPATIAL VISUAL VALIDATION\n"
        )

        file.write("=" * 72 + "\n\n")

        file.write(f"Manifest: {MANIFEST_PATH}\n")
        file.write(f"Output directory: {OUTPUT_DIR}\n\n")

        file.write(
            f"Requested cases: {len(TARGET_CASES)}\n"
        )

        file.write(
            f"Cases found: {len(found_cases)}\n"
        )

        file.write(
            f"Cases processed successfully: {successful}\n"
        )

        file.write(
            f"Processing errors: {failed}\n"
        )

        file.write(
            f"Cases missing from manifest: {len(missing_cases)}\n\n"
        )

        file.write("MISSING CASES\n")
        file.write("-" * 72 + "\n")

        for case_id in missing_cases:
            file.write(f"{case_id}\n")

        file.write("\nMETHOD AND LIMITATIONS\n")
        file.write("-" * 72 + "\n")

        file.write(
            "1. Extreme values are defined as finite CT values below -1024.\n"
        )

        file.write(
            "2. The body envelope is estimated independently per axial "
            "slice using CT > -700, largest connected component, "
            "morphological closing and hole filling.\n"
        )

        file.write(
            "3. The body envelope is a heuristic, not a validated "
            "clinical segmentation.\n"
        )

        file.write(
            "4. Mask contours are displayed only when shape and affine "
            "checks pass.\n"
        )

        file.write(
            "5. Selected slices are visual QC samples, not a complete "
            "manual review of every voxel.\n"
        )

        file.write(
            "6. No source CT volumes or masks were modified.\n"
        )

        file.write(
            "7. No cases were automatically excluded.\n"
        )

        file.write(
            "8. No clipping, normalization or intensity replacement "
            "was performed.\n"
        )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("SCRIPT 61 COMPLETED")
    print("=" * 72)

    print(f"Cases found: {len(found_cases)}")
    print(f"Successfully processed: {successful}")
    print(f"Processing errors: {failed}")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nGenerated summary files:")
    print("  script61_case_summary.csv")
    print("  script61_selected_slice_summary.csv")
    print("  script61_case_selection_audit.csv")
    print("  script61_audit_report.txt")

    print("\nGenerated visual files:")
    print("  *_spatial_validation.png")
    print("  *_body_envelope_slice_quality.csv")

    print("\nIMPORTANT:")
    print(
        "Open and inspect the generated PNG files. "
        "The script does not automatically determine whether "
        "extreme values are padding or image artefacts."
    )


if __name__ == "__main__":
    main()
