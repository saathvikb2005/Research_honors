from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

# ============================================================
# SCRIPT 46: TARGETED CT-TUMOUR-PANCREAS VISUAL AUDIT
#
# Input: Script 45 case-level geometry report
# Cohorts: CPTAC-PDA and MSD
#
# Selects cases with tumour-pancreas overlap < 80%.
# Generates representative axial CT/mask montages.
#
# Original files are never modified.
# ============================================================

print("=" * 76)
print("SCRIPT 46: TARGETED TUMOUR MASK VISUAL AUDIT")
print("=" * 76)

PROJECT = Path(r"D:\RESEARCH HONORS\Implementation")

INPUT_REPORT = (
    PROJECT / "results" / "cohort_phase" / "script45"
    / "nifti_ct_mask_geometry_case_report.csv"
)

OUTPUT_DIR = (
    PROJECT / "results" / "cohort_phase" / "script46"
)

OVERLAP_THRESHOLD = 0.80

# Three priority cases identified during Script 45 analysis.
PRIORITY_CASES = [
    "pancreas_306",
    "pancreas_053",
    "pancreas_185"
]

# ------------------------------------------------------------
# 1. LOAD SCRIPT 45 REPORT
# ------------------------------------------------------------

if not INPUT_REPORT.exists():
    raise FileNotFoundError(INPUT_REPORT)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_REPORT)

required_columns = [
    "patient_id",
    "cohort",
    "ct_path",
    "pancreas_mask_path",
    "tumor_mask_path",
    "tumor_voxels_inside_pancreas_fraction"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns in Script 45 report: {missing}")

df["tumor_voxels_inside_pancreas_fraction"] = pd.to_numeric(
    df["tumor_voxels_inside_pancreas_fraction"],
    errors="coerce"
)

# Select all cases below threshold and force inclusion
# of the three priority cases.
selected = df[
    (df["tumor_voxels_inside_pancreas_fraction"] < OVERLAP_THRESHOLD)
    | (df["patient_id"].isin(PRIORITY_CASES))
].copy()

selected = selected.sort_values(
    "tumor_voxels_inside_pancreas_fraction"
)

print(f"Total NIfTI cases: {len(df)}")
print(f"Selected for visual review: {len(selected)}")
print(f"Overlap threshold: {OVERLAP_THRESHOLD:.0%}")

print("\nSELECTED CASES:")
print(
    selected[
        [
            "patient_id",
            "cohort",
            "tumor_voxels_inside_pancreas_fraction"
        ]
    ].to_string(index=False)
)

# ------------------------------------------------------------
# 2. SELECT REPRESENTATIVE TUMOUR-POSITIVE SLICES
# ------------------------------------------------------------

def select_slices(tumor_mask):

    # Count tumour voxels along axial axis 2.
    area_per_slice = np.count_nonzero(
        tumor_mask,
        axis=(0, 1)
    )

    positive_slices = np.where(area_per_slice > 0)[0]

    if len(positive_slices) == 0:
        return [], area_per_slice

    # First, quartiles and last tumour-positive slices.
    quantiles = [0, 0.25, 0.50, 0.75, 1.0]

    chosen = []

    for q in quantiles:
        index = int(
            round(
                np.quantile(positive_slices, q)
            )
        )
        chosen.append(index)

    # Always include the slice with the largest tumour area.
    max_area_slice = int(np.argmax(area_per_slice))
    chosen.append(max_area_slice)

    chosen = sorted(set(chosen))

    return chosen, area_per_slice


# ------------------------------------------------------------
# 3. GENERATE CASE MONTAGE
# ------------------------------------------------------------

case_results = []
slice_results = []
error_results = []

for case_number, row in enumerate(
    selected.itertuples(index=False),
    start=1
):

    patient_id = row.patient_id
    cohort = row.cohort

    print(
        f"\n[{case_number}/{len(selected)}] "
        f"{cohort} | {patient_id}"
    )

    try:

        ct_path = Path(row.ct_path)
        pancreas_path = Path(row.pancreas_mask_path)
        tumor_path = Path(row.tumor_mask_path)

        for path in [ct_path, pancreas_path, tumor_path]:
            if not path.is_file():
                raise FileNotFoundError(path)

        # Load NIfTI images.
        ct_img = nib.load(str(ct_path))
        pancreas_img = nib.load(str(pancreas_path))
        tumor_img = nib.load(str(tumor_path))

        # Load masks.
        pancreas_mask = np.asarray(
            pancreas_img.dataobj
        ) > 0

        tumor_mask = np.asarray(
            tumor_img.dataobj
        ) > 0

        # Validate dimensions before plotting.
        if not (
            ct_img.shape[:3]
            == pancreas_mask.shape
            == tumor_mask.shape
        ):
            raise ValueError(
                "CT and mask dimensions do not match."
            )

        # Select tumour-positive slices.
        slices, area_per_slice = select_slices(
            tumor_mask
        )

        if not slices:
            raise ValueError("Tumour mask contains no positive slices.")

        # Prepare figure.
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(17, 11)
        )

        axes = axes.flatten()

        overlap_fraction = (
            row.tumor_voxels_inside_pancreas_fraction
        )

        for plot_index, ax in enumerate(axes):

            if plot_index >= len(slices):
                ax.axis("off")
                continue

            z = slices[plot_index]

            # Read only the required CT slice.
            ct_slice = np.asarray(
                ct_img.dataobj[:, :, z],
                dtype=np.float32
            )

            pancreas_slice = pancreas_mask[:, :, z]
            tumor_slice = tumor_mask[:, :, z]

            # Robust per-slice display window.
            finite = ct_slice[np.isfinite(ct_slice)]

            if finite.size:
                vmin, vmax = np.percentile(
                    finite,
                    [1, 99]
                )
            else:
                vmin, vmax = -150, 250

            if vmax <= vmin:
                vmin = float(np.min(finite))
                vmax = float(np.max(finite)) + 1e-5

            # CT background.
            ax.imshow(
                ct_slice.T,
                cmap="gray",
                origin="lower",
                vmin=vmin,
                vmax=vmax
            )

            # Pancreas boundary.
            if np.any(pancreas_slice):
                ax.contour(
                    pancreas_slice.T.astype(float),
                    levels=[0.5],
                    colors=["cyan"],
                    linewidths=0.9
                )

            # Tumour overlay.
            if np.any(tumor_slice):
                tumor_display = np.ma.masked_where(
                    ~tumor_slice.T,
                    tumor_slice.T
                )

                ax.imshow(
                    tumor_display,
                    cmap="autumn",
                    alpha=0.55,
                    origin="lower",
                    vmin=0,
                    vmax=1
                )

                ax.contour(
                    tumor_slice.T.astype(float),
                    levels=[0.5],
                    colors=["red"],
                    linewidths=0.8
                )

            # Slice-level measurements.
            tumor_voxels = int(
                np.count_nonzero(tumor_slice)
            )

            pancreas_voxels = int(
                np.count_nonzero(pancreas_slice)
            )

            overlap_voxels = int(
                np.count_nonzero(
                    tumor_slice & pancreas_slice
                )
            )

            outside_voxels = (
                tumor_voxels - overlap_voxels
            )

            slice_overlap = (
                overlap_voxels / tumor_voxels
                if tumor_voxels > 0
                else np.nan
            )

            ax.set_title(
                f"Slice {z}\n"
                f"Tumour: {tumor_voxels} | "
                f"Pancreas: {pancreas_voxels}\n"
                f"Tumour inside pancreas: "
                f"{slice_overlap:.1%}"
            )

            ax.axis("off")

            slice_results.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "slice_index": z,
                "tumor_voxels": tumor_voxels,
                "pancreas_voxels": pancreas_voxels,
                "overlap_voxels": overlap_voxels,
                "tumor_outside_pancreas_voxels": outside_voxels,
                "slice_overlap_fraction": slice_overlap
            })

        fig.suptitle(
            f"{patient_id} | {cohort}\n"
            f"Overall tumour-pancreas overlap: "
            f"{overlap_fraction:.2%}",
            fontsize=15
        )

        fig.text(
            0.5,
            0.015,
            "Cyan = pancreas boundary | "
            "Red/yellow = tumour mask",
            ha="center",
            fontsize=11
        )

        plt.tight_layout(
            rect=[0, 0.04, 1, 0.92]
        )

        output_image = (
            OUTPUT_DIR / f"{patient_id}_visual_audit.png"
        )

        fig.savefig(
            output_image,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

        case_results.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "overall_overlap_fraction": overlap_fraction,
            "selected_slice_count": len(slices),
            "selected_slice_indices": ";".join(
                map(str, slices)
            ),
            "maximum_tumor_area_slice": int(
                np.argmax(area_per_slice)
            ),
            "visual_report": str(output_image),
            "status": "GENERATED"
        })

        print(f"  Slices selected: {slices}")
        print(f"  Montage saved: {output_image.name}")

    except Exception as exc:

        print(f"  ERROR: {exc}")

        error_results.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc)
        })


# ------------------------------------------------------------
# 4. SAVE REPORTS
# ------------------------------------------------------------

case_report = pd.DataFrame(case_results)
slice_report = pd.DataFrame(slice_results)

case_report.to_csv(
    OUTPUT_DIR / "script46_case_visual_report.csv",
    index=False
)

slice_report.to_csv(
    OUTPUT_DIR / "script46_slice_visual_report.csv",
    index=False
)

if error_results:

    pd.DataFrame(error_results).to_csv(
        OUTPUT_DIR / "script46_errors.csv",
        index=False
    )


# ------------------------------------------------------------
# 5. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 76)
print("SCRIPT 46 SUMMARY")
print("=" * 76)

print(f"Cases selected: {len(selected)}")
print(f"Montages generated: {len(case_results)}")
print(f"Cases with errors: {len(error_results)}")
print(f"Total slices visualized: {len(slice_results)}")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nREPORTS:")
print("script46_case_visual_report.csv")
print("script46_slice_visual_report.csv")

if error_results:
    print("script46_errors.csv")

print("\nSCRIPT 46 COMPLETED")
print(
    "No original CT images or masks were modified or excluded."
)