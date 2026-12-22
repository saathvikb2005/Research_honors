"""
SCRIPT 49: TARGETED FULL-VOLUME TUMOUR–PANCREAS REVIEW

Purpose
-------
Create slice-by-slice CT overlays for the five cases prioritized by Script 48.
This is a visual quality-control aid, not an automatic clinical annotation validator.
No source images or masks are modified.

Expected project paths
----------------------
Manifest:
D:\RESEARCH HONORS\Implementation\results\cohort_phase\script43\integrated_cohort_manifest_v2.csv

Script 48 report:
D:\RESEARCH HONORS\Implementation\results\cohort_phase\script48\script48_full_cohort_case_report.csv

Outputs:
D:\RESEARCH HONORS\Implementation\results\cohort_phase\script49

Run:
python "D:\\RESEARCH HONORS\\Implementation\\scripts\\49_targeted_full_volume_anatomical_review.py"
"""

from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(r"D:\RESEARCH HONORS\Implementation")
MANIFEST_PATH = BASE / "results" / "cohort_phase" / "script43" / "integrated_cohort_manifest_v2.csv"
SCRIPT48_PATH = BASE / "results" / "cohort_phase" / "script48" / "script48_full_cohort_case_report.csv"
OUTPUT_DIR = BASE / "results" / "cohort_phase" / "script49"

# Highest-priority cases from Script 48, plus the low-containment CPTAC case.
TARGET_CASES = [
    "pancreas_053",
    "pancreas_306",
    "pancreas_185",
    "Pancreas_272",
    "C3N_02998",
]

# Display settings only; voxel values and source data remain unchanged.
CT_WINDOW_CENTER = 50.0
CT_WINDOW_WIDTH = 400.0
PNG_DPI = 120
MAX_COLUMNS = 4


def normalize_id(value):
    return str(value).strip().lower()


def resolve_column(df, candidates, required=True):
    lookup = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    if required:
        raise KeyError(f"Required column not found. Tried {candidates}; available: {list(df.columns)}")
    return None


def resolve_existing_path(value, base_dir):
    if pd.isna(value) or not str(value).strip():
        return None
    p = Path(str(value).strip())
    if p.exists():
        return p
    # Handle Windows absolute paths if the script is inspected/run in a different environment.
    candidate = base_dir / str(value).replace("\\", "/")
    if candidate.exists():
        return candidate
    return p


def load_nifti(path, description):
    if path is None or not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    img = nib.as_closest_canonical(nib.load(str(path)))
    data = np.asanyarray(img.dataobj)
    if data.ndim > 3:
        data = np.squeeze(data)
    if data.ndim != 3:
        raise ValueError(f"{description} must be 3D; got shape {data.shape}")
    return img, data


def window_ct(ct):
    low = CT_WINDOW_CENTER - CT_WINDOW_WIDTH / 2.0
    high = CT_WINDOW_CENTER + CT_WINDOW_WIDTH / 2.0
    return np.clip(ct, low, high)


def canonical_slice_to_world(affine, axis, slice_index, shape):
    # Centre of the selected slice, with the other two voxel coordinates at image centre.
    ijk = np.array([(shape[0]-1)/2, (shape[1]-1)/2, (shape[2]-1)/2, 1.0], dtype=float)
    ijk[axis] = slice_index
    xyz = affine @ ijk
    return xyz[:3]


def save_case_overlays(case_id, cohort, ct_img, ct, pancreas, tumour, case_dir):
    # Use the same voxel index axes for all three arrays; mismatched grids are rejected.
    if ct.shape != pancreas.shape or ct.shape != tumour.shape:
        raise ValueError(
            f"Shape mismatch for {case_id}: CT={ct.shape}, pancreas={pancreas.shape}, tumour={tumour.shape}. "
            "Do not resample silently; resolve geometry first."
        )

    # Script 48 reports canonical slice indices along the third array axis.
    # We generate all tumour-positive slices on that same axis.
    positive_slices = np.where(np.any(tumour > 0, axis=(0, 1)))[0]
    rows = []
    overlay_dir = case_dir / "slice_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    if len(positive_slices) == 0:
        raise ValueError(f"No tumour-positive slices found for {case_id}")

    for n, z in enumerate(positive_slices, start=1):
        ct_slice = window_ct(ct[:, :, z])
        p_mask = pancreas[:, :, z] > 0
        t_mask = tumour[:, :, z] > 0
        intersection = p_mask & t_mask
        outside = t_mask & (~p_mask)

        tumour_voxels = int(t_mask.sum())
        pancreas_voxels = int(p_mask.sum())
        inside_voxels = int(intersection.sum())
        containment = inside_voxels / tumour_voxels if tumour_voxels else np.nan

        # Physical coordinate of the slice centre. NIfTI affine uses RAS+.
        xyz = canonical_slice_to_world(ct_img.affine, 2, int(z), ct.shape)

        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(ct_slice.T, cmap="gray", origin="lower")
        ax[0].contour(p_mask.T.astype(np.uint8), levels=[0.5], colors=["cyan"], linewidths=0.9)
        ax[0].contour(t_mask.T.astype(np.uint8), levels=[0.5], colors=["red"], linewidths=0.9)
        ax[0].set_title(f"CT + masks | slice {z}\nPancreas=cyan, tumour=red")
        ax[0].axis("off")

        ax[1].imshow(ct_slice.T, cmap="gray", origin="lower")
        ax[1].imshow(np.ma.masked_where(~p_mask.T, p_mask.T), cmap="winter", alpha=0.35, origin="lower")
        ax[1].contour(p_mask.T.astype(np.uint8), levels=[0.5], colors=["cyan"], linewidths=0.9)
        ax[1].contour(t_mask.T.astype(np.uint8), levels=[0.5], colors=["red"], linewidths=0.9)
        ax[1].set_title(f"Overlay detail\nContainment={containment:.1%}")
        ax[1].axis("off")

        # Mask-only panel makes separation easy to inspect.
        ax[2].imshow(np.zeros_like(p_mask.T), cmap="gray", vmin=0, vmax=1, origin="lower")
        ax[2].contour(p_mask.T.astype(np.uint8), levels=[0.5], colors=["cyan"], linewidths=1.2)
        ax[2].contour(t_mask.T.astype(np.uint8), levels=[0.5], colors=["red"], linewidths=1.2)
        ax[2].set_title(f"Mask relationship\nOutside tumour voxels={int(outside.sum())}")
        ax[2].axis("off")

        fig.suptitle(
            f"{case_id} | {cohort} | slice {z} | "
            f"RAS slice-centre (mm): {xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}",
            fontsize=12
        )
        fig.tight_layout()
        out_png = overlay_dir / f"{case_id}_slice_{int(z):04d}.png"
        fig.savefig(out_png, dpi=PNG_DPI, bbox_inches="tight")
        plt.close(fig)

        rows.append({
            "patient_id": case_id,
            "cohort": cohort,
            "slice_index_axis2": int(z),
            "slice_centre_R_mm": float(xyz[0]),
            "slice_centre_A_mm": float(xyz[1]),
            "slice_centre_S_mm": float(xyz[2]),
            "pancreas_voxels": pancreas_voxels,
            "tumour_voxels": tumour_voxels,
            "intersection_voxels": inside_voxels,
            "tumour_containment": containment,
            "outside_tumour_voxels": int(outside.sum()),
            "overlay_path": str(out_png),
        })

        if n % 25 == 0 or n == len(positive_slices):
            print(f"    Saved {n}/{len(positive_slices)} tumour-positive slice overlays")

    return rows


def main():
    print("=" * 78)
    print("SCRIPT 49: TARGETED FULL-VOLUME TUMOUR-PANCREAS REVIEW")
    print("=" * 78)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    if not SCRIPT48_PATH.exists():
        raise FileNotFoundError(f"Script 48 report not found: {SCRIPT48_PATH}")

    manifest = pd.read_csv(MANIFEST_PATH)
    report48 = pd.read_csv(SCRIPT48_PATH)

    id_col = resolve_column(manifest, ["patient_id", "case_uid"])
    cohort_col = resolve_column(manifest, ["cohort"])
    ct_col = resolve_column(manifest, ["ct_path", "volume_path", "image_path"])
    pancreas_col = resolve_column(manifest, ["pancreas_mask_path", "pancreas_path"])
    tumour_col = resolve_column(manifest, ["tumor_mask_path", "tumour_mask_path", "tumor_path"])

    report_id_col = resolve_column(report48, ["patient_id"])
    report_containment_col = resolve_column(report48, ["tumor_containment", "tumour_containment"])

    # Filter to the 91 positive NIfTI cohort records and normalize identifiers for matching.
    manifest["_match_id"] = manifest[id_col].map(normalize_id)
    report48["_match_id"] = report48[report_id_col].map(normalize_id)
    target_keys = {normalize_id(x) for x in TARGET_CASES}

    selected_report = report48[report48["_match_id"].isin(target_keys)].copy()
    missing_report = target_keys - set(selected_report["_match_id"])
    if missing_report:
        raise ValueError(f"Target IDs absent from Script 48 report: {sorted(missing_report)}")

    selected_manifest = manifest[manifest["_match_id"].isin(target_keys)].copy()
    if selected_manifest["_match_id"].duplicated().any():
        dupes = selected_manifest.loc[selected_manifest["_match_id"].duplicated(), id_col].tolist()
        raise ValueError(f"Duplicate target IDs in manifest: {dupes}")

    missing_manifest = target_keys - set(selected_manifest["_match_id"])
    if missing_manifest:
        raise ValueError(f"Target IDs absent from integrated manifest: {sorted(missing_manifest)}")

    # Keep the intended order from the target list.
    order = {normalize_id(v): i for i, v in enumerate(TARGET_CASES)}
    selected_manifest["_order"] = selected_manifest["_match_id"].map(order)
    selected_manifest = selected_manifest.sort_values("_order")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_slice_rows = []
    case_rows = []

    print(f"Manifest records: {len(manifest)}")
    print(f"Target cases: {len(selected_manifest)}")
    print(f"Output: {OUTPUT_DIR}")

    for i, row in enumerate(selected_manifest.to_dict("records"), start=1):
        case_id = str(row[id_col])
        cohort = str(row[cohort_col])
        print(f"\n[{i}/{len(selected_manifest)}] {cohort} | {case_id}")

        ct_path = resolve_existing_path(row[ct_col], BASE)
        pancreas_path = resolve_existing_path(row[pancreas_col], BASE)
        tumour_path = resolve_existing_path(row[tumour_col], BASE)

        case_dir = OUTPUT_DIR / re.sub(r"[^A-Za-z0-9_.-]+", "_", case_id)
        case_dir.mkdir(parents=True, exist_ok=True)

        ct_img, ct = load_nifti(ct_path, "CT volume")
        pancreas_img, pancreas = load_nifti(
            pancreas_path, "Pancreas mask"
        )
        tumour_img, tumour = load_nifti(
            tumour_path, "Tumour mask"
        )

        # Compare canonical RAS geometry consistently.
        if ct.shape != pancreas.shape or not np.allclose(
            ct_img.affine, pancreas_img.affine, atol=1e-3
        ):
            raise ValueError(
                f"{case_id}: CT and pancreas-mask geometry mismatch."
            )

        if ct.shape != tumour.shape or not np.allclose(
            ct_img.affine, tumour_img.affine, atol=1e-3
        ):
            raise ValueError(
                f"{case_id}: CT and tumour-mask geometry mismatch."
            )

        if pancreas.shape != tumour.shape or not np.allclose(
            pancreas_img.affine, tumour_img.affine, atol=1e-3
        ):
            raise ValueError(
                f"{case_id}: Pancreas and tumour-mask geometry mismatch."
            )

        print("  Geometry validation: PASS")

        slice_rows = save_case_overlays(case_id, cohort, ct_img, ct, pancreas, tumour, case_dir)
        all_slice_rows.extend(slice_rows)

        case_report = selected_report[selected_report["_match_id"] == normalize_id(case_id)].iloc[0]
        case_rows.append({
            "patient_id": case_id,
            "cohort": cohort,
            "script48_tumour_containment": float(case_report[report_containment_col]),
            "ct_shape": "x".join(map(str, ct.shape)),
            "tumour_positive_slices": len(slice_rows),
            "slice_overlays_created": len(slice_rows),
            "ct_path": str(ct_path),
            "pancreas_mask_path": str(pancreas_path),
            "tumour_mask_path": str(tumour_path),
            "status": "PASS",
        })
        print(f"  CT shape: {ct.shape}")
        print(f"  Tumour-positive slices reviewed: {len(slice_rows)}")
        print(f"  Script 48 containment: {float(case_report[report_containment_col]):.2%}")

    slice_df = pd.DataFrame(all_slice_rows)
    case_df = pd.DataFrame(case_rows)
    slice_df.to_csv(OUTPUT_DIR / "script49_all_tumour_positive_slice_review.csv", index=False)
    case_df.to_csv(OUTPUT_DIR / "script49_case_review_summary.csv", index=False)

    # A concise review-priority table; these are flags for human inspection, not exclusions.
    priority = (
        slice_df.groupby(["patient_id", "cohort"], as_index=False)
        .agg(
            tumour_positive_slices=("slice_index_axis2", "count"),
            mean_slice_containment=("tumour_containment", "mean"),
            min_slice_containment=("tumour_containment", "min"),
            slices_with_zero_containment=("tumour_containment", lambda s: int((s == 0).sum())),
            total_outside_tumour_voxels=("outside_tumour_voxels", "sum"),
        )
    )
    priority = priority.merge(
        case_df[["patient_id", "script48_tumour_containment"]],
        on="patient_id",
        how="left"
    )
    priority.to_csv(OUTPUT_DIR / "script49_visual_review_priority.csv", index=False)

    print("\n" + "=" * 78)
    print("SCRIPT 49 SUMMARY")
    print("=" * 78)
    print(f"Cases processed: {len(case_df)}")
    print(f"Tumour-positive slices overlaid: {len(slice_df)}")
    print(f"Errors: 0")
    print("\nCASE SUMMARY")
    print(case_df[["patient_id", "cohort", "script48_tumour_containment",
                   "tumour_positive_slices", "status"]].to_string(index=False))
    print("\nOUTPUT FILES")
    print(OUTPUT_DIR / "script49_case_review_summary.csv")
    print(OUTPUT_DIR / "script49_all_tumour_positive_slice_review.csv")
    print(OUTPUT_DIR / "script49_visual_review_priority.csv")
    print("\nPer-case PNG overlays are saved in each case's slice_overlays folder.")
    print("No original CT images or masks were modified or excluded.")
    print("SCRIPT 49 COMPLETED")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSCRIPT 49 FAILED: {type(exc).__name__}: {exc}")
        sys.exit(1)
