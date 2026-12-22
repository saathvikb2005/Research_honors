from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

# ============================================================
# SCRIPT 45: NIFTI CT-MASK GEOMETRY & LABEL-INTEGRITY AUDIT
# Audits 42 CPTAC-PDA + 49 MSD cases.
# TCIA DICOM/SEG geometry was audited separately in Scripts 34-42.
# No resampling, rewriting, or modification of source files.
# ============================================================

print("=" * 78)
print("SCRIPT 45: CT-MASK GEOMETRY & LABEL-INTEGRITY AUDIT")
print("=" * 78)

PROJECT = Path(r"D:\RESEARCH HONORS\Implementation")
MANIFEST_PATH = (
    PROJECT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)
OUTPUT_DIR = PROJECT / "results" / "cohort_phase" / "script45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CASE_REPORT = OUTPUT_DIR / "nifti_ct_mask_geometry_case_report.csv"
LABEL_REPORT = OUTPUT_DIR / "nifti_mask_label_integrity_report.csv"
SUMMARY_REPORT = OUTPUT_DIR / "script45_summary.csv"
ERROR_REPORT = OUTPUT_DIR / "script45_errors.csv"
TEXT_SUMMARY = OUTPUT_DIR / "script45_summary.txt"

# Tolerance is for floating-point header representation only.
AFFINE_ATOL = 1e-4
SPACING_ATOL = 1e-4

manifest = pd.read_csv(MANIFEST_PATH, dtype=str).fillna("")
required = {
    "patient_id", "cohort", "label", "ct_path",
    "pancreas_mask_path", "tumor_mask_path"
}
missing = required - set(manifest.columns)
if missing:
    raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

nifti_rows = manifest[
    manifest["cohort"].isin(["CPTAC-PDA", "MSD"])
].copy()

if len(nifti_rows) != 91:
    raise ValueError(
        f"Expected 91 NIfTI cases (42 CPTAC + 49 MSD); found {len(nifti_rows)}"
    )

print(f"NIfTI cases to audit: {len(nifti_rows)}")
print(nifti_rows.groupby(["cohort", "label"]).size().to_string())

def load_header(path):
    img = nib.load(str(path))
    shape = tuple(int(v) for v in img.shape[:3])
    zooms = tuple(float(v) for v in img.header.get_zooms()[:3])
    affine = np.asarray(img.affine, dtype=np.float64)
    orientation = "".join(nib.aff2axcodes(affine))
    return img, shape, zooms, affine, orientation

def compare_geometry(reference, candidate):
    ref_img, ref_shape, ref_zooms, ref_affine, ref_orientation = reference
    img, shape, zooms, affine, orientation = candidate

    shape_match = shape == ref_shape
    spacing_match = (
        len(zooms) == len(ref_zooms)
        and np.allclose(zooms, ref_zooms, atol=SPACING_ATOL, rtol=0)
    )
    affine_max_abs_diff = float(np.max(np.abs(affine - ref_affine)))
    affine_match = bool(
        affine.shape == ref_affine.shape
        and np.allclose(affine, ref_affine, atol=AFFINE_ATOL, rtol=0)
    )
    orientation_match = orientation == ref_orientation

    return {
        "shape": "x".join(map(str, shape)),
        "spacing_mm": ";".join(f"{x:.6g}" for x in zooms),
        "orientation": orientation,
        "shape_match_ct": shape_match,
        "spacing_match_ct": spacing_match,
        "affine_match_ct": affine_match,
        "orientation_match_ct": orientation_match,
        "affine_max_abs_difference": affine_max_abs_diff,
    }

def inspect_mask(path):
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)

    if data.ndim > 3:
        # This project expects 3D masks. Do not silently squeeze 4D labels.
        raise ValueError(f"Mask is not 3D: shape={data.shape}")
    if data.ndim != 3:
        raise ValueError(f"Mask is not 3D: shape={data.shape}")

    finite = np.isfinite(data)
    if not finite.all():
        raise ValueError("Mask contains NaN or infinite values")

    values, counts = np.unique(data, return_counts=True)
    foreground = data != 0
    foreground_voxels = int(np.count_nonzero(foreground))
    total_voxels = int(data.size)

    label_counts = {
        str(v.item() if hasattr(v, "item") else v): int(c)
        for v, c in zip(values, counts)
    }

    return {
        "image": img,
        "shape": tuple(int(v) for v in img.shape),
        "zooms": tuple(float(v) for v in img.header.get_zooms()[:3]),
        "affine": np.asarray(img.affine, dtype=np.float64),
        "orientation": "".join(nib.aff2axcodes(img.affine)),
        "unique_values": ";".join(str(v) for v in values.tolist()),
        "unique_value_count": int(len(values)),
        "foreground_voxels": foreground_voxels,
        "foreground_fraction": (
            foreground_voxels / total_voxels if total_voxels else np.nan
        ),
        "empty": foreground_voxels == 0,
        "label_counts": label_counts,
        "foreground_array": foreground
    }

case_rows = []
label_rows = []
error_rows = []

for i, row in enumerate(nifti_rows.itertuples(index=False), start=1):
    patient_id = getattr(row, "patient_id")
    cohort = getattr(row, "cohort")
    ct_path = Path(getattr(row, "ct_path"))
    pancreas_path = Path(getattr(row, "pancreas_mask_path"))
    tumor_path = Path(getattr(row, "tumor_mask_path"))

    print(f"[{i}/{len(nifti_rows)}] {cohort} | {patient_id}")

    result = {
        "patient_id": patient_id,
        "cohort": cohort,
        "label": getattr(row, "label"),
        "ct_path": str(ct_path),
        "pancreas_mask_path": str(pancreas_path),
        "tumor_mask_path": str(tumor_path),
        "status": "PENDING",
        "review_reasons": "",
        "error": ""
    }

    reasons = []

    try:
        for path, field_name in [
            (ct_path, "CT"),
            (pancreas_path, "pancreas mask"),
            (tumor_path, "tumour mask")
        ]:
            if not path.is_file():
                raise FileNotFoundError(f"{field_name} file not found: {path}")

        ct = load_header(ct_path)
        pancreas = inspect_mask(pancreas_path)
        tumor = inspect_mask(tumor_path)

        # Geometry comparison against CT.
        pancreas_geom = compare_geometry(ct, (
            pancreas["image"], pancreas["shape"], pancreas["zooms"],
            pancreas["affine"], pancreas["orientation"]
        ))
        tumor_geom = compare_geometry(ct, (
            tumor["image"], tumor["shape"], tumor["zooms"],
            tumor["affine"], tumor["orientation"]
        ))

        # Preserve detailed geometry results.
        for prefix, geom in [
            ("pancreas", pancreas_geom),
            ("tumor", tumor_geom)
        ]:
            for key, value in geom.items():
                result[f"{prefix}_{key}"] = value

        result["ct_shape"] = "x".join(map(str, ct[1]))
        result["ct_spacing_mm"] = ";".join(f"{x:.6g}" for x in ct[2])
        result["ct_orientation"] = ct[4]
        result["pancreas_mask_empty"] = pancreas["empty"]
        result["tumor_mask_empty"] = tumor["empty"]
        result["pancreas_foreground_voxels"] = pancreas["foreground_voxels"]
        result["tumor_foreground_voxels"] = tumor["foreground_voxels"]
        result["pancreas_foreground_fraction"] = pancreas["foreground_fraction"]
        result["tumor_foreground_fraction"] = tumor["foreground_fraction"]
        result["pancreas_unique_values"] = pancreas["unique_values"]
        result["tumor_unique_values"] = tumor["unique_values"]
        result["pancreas_unique_value_count"] = pancreas["unique_value_count"]
        result["tumor_unique_value_count"] = tumor["unique_value_count"]

        # Geometry mismatch is REVIEW, not automatic resampling or exclusion.
        for prefix, geom in [
            ("pancreas", pancreas_geom),
            ("tumor", tumor_geom)
        ]:
            if not geom["shape_match_ct"]:
                reasons.append(f"{prefix}_shape_mismatch")
            if not geom["spacing_match_ct"]:
                reasons.append(f"{prefix}_spacing_mismatch")
            if not geom["orientation_match_ct"]:
                reasons.append(f"{prefix}_orientation_mismatch")
            if not geom["affine_match_ct"]:
                reasons.append(f"{prefix}_affine_mismatch")

        # Empty masks are a hard data-integrity failure.
        if pancreas["empty"]:
            reasons.append("empty_pancreas_mask")
        if tumor["empty"]:
            reasons.append("empty_tumor_mask")

        # Record tumour/pancreas overlap only when both arrays share a voxel grid.
        same_grid = (
            pancreas["shape"] == tumor["shape"]
            and np.allclose(pancreas["affine"], tumor["affine"],
                            atol=AFFINE_ATOL, rtol=0)
        )
        if same_grid:
            overlap = int(np.count_nonzero(
                pancreas["foreground_array"] & tumor["foreground_array"]
            ))
            tumor_voxels = tumor["foreground_voxels"]
            containment = (
                overlap / tumor_voxels if tumor_voxels > 0 else np.nan
            )
            result["tumor_pancreas_overlap_voxels"] = overlap
            result["tumor_voxels_inside_pancreas_fraction"] = containment
            result["tumor_pancreas_same_grid"] = True
            if tumor_voxels > 0 and overlap == 0:
                reasons.append("no_tumor_pancreas_overlap_review")
        else:
            result["tumor_pancreas_overlap_voxels"] = np.nan
            result["tumor_voxels_inside_pancreas_fraction"] = np.nan
            result["tumor_pancreas_same_grid"] = False
            reasons.append("tumor_pancreas_overlap_not_computed_different_grid")

        # Per-mask label inventory.
        for mask_name, mask_info in [
            ("pancreas", pancreas),
            ("tumor", tumor)
        ]:
            for label_value, voxel_count in mask_info["label_counts"].items():
                label_rows.append({
                    "patient_id": patient_id,
                    "cohort": cohort,
                    "mask_type": mask_name,
                    "label_value": label_value,
                    "voxel_count": voxel_count
                })

        result["status"] = "REVIEW" if reasons else "PASS"
        result["review_reasons"] = ";".join(reasons)

    except Exception as exc:
        result["status"] = "FAIL"
        result["error"] = str(exc)
        error_rows.append({
            "patient_id": patient_id,
            "cohort": cohort,
            "error": str(exc)
        })
        print(f"  FAIL: {exc}")

    case_rows.append(result)

case_df = pd.DataFrame(case_rows)
label_df = pd.DataFrame(label_rows)
case_df.to_csv(CASE_REPORT, index=False)
label_df.to_csv(LABEL_REPORT, index=False)

if error_rows:
    pd.DataFrame(error_rows).to_csv(ERROR_REPORT, index=False)
elif ERROR_REPORT.exists():
    ERROR_REPORT.unlink()

summary_rows = []
for cohort, group in case_df.groupby("cohort"):
    summary_rows.append({
        "cohort": cohort,
        "cases": len(group),
        "pass": int((group["status"] == "PASS").sum()),
        "review": int((group["status"] == "REVIEW").sum()),
        "fail": int((group["status"] == "FAIL").sum()),
        "pancreas_shape_mismatch": int((~group["pancreas_shape_match_ct"].fillna(False)).sum()),
        "pancreas_affine_mismatch": int((~group["pancreas_affine_match_ct"].fillna(False)).sum()),
        "tumor_shape_mismatch": int((~group["tumor_shape_match_ct"].fillna(False)).sum()),
        "tumor_affine_mismatch": int((~group["tumor_affine_match_ct"].fillna(False)).sum()),
        "empty_pancreas_masks": int(group["pancreas_mask_empty"].fillna(True).sum()),
        "empty_tumor_masks": int(group["tumor_mask_empty"].fillna(True).sum())
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(SUMMARY_REPORT, index=False)

lines = [
    "SCRIPT 45: NIFTI CT-MASK GEOMETRY & LABEL-INTEGRITY AUDIT",
    f"Cases audited: {len(case_df)}",
    f"PASS: {(case_df['status'] == 'PASS').sum()}",
    f"REVIEW: {(case_df['status'] == 'REVIEW').sum()}",
    f"FAIL: {(case_df['status'] == 'FAIL').sum()}",
    "",
    "COHORT SUMMARY:",
    summary_df.to_string(index=False),
    "",
    "IMPORTANT INTERPRETATION:",
    "- PASS means header geometry matched within the configured tolerance and masks were nonempty.",
    "- REVIEW means a geometry/overlap condition needs inspection; no automatic resampling was performed.",
    "- FAIL means a required file could not be read or a hard integrity check failed.",
    "- Tumour-in-pancreas overlap is reported, not judged using an arbitrary percentage threshold.",
    "- This script does not certify clinical contour correctness.",
    "- TCIA DICOM/SEG was audited separately in Scripts 34-42."
]
TEXT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")

print("\n" + "=" * 78)
print("SCRIPT 45 SUMMARY")
print("=" * 78)
print(f"Cases audited: {len(case_df)}")
print(f"PASS: {(case_df['status'] == 'PASS').sum()}")
print(f"REVIEW: {(case_df['status'] == 'REVIEW').sum()}")
print(f"FAIL: {(case_df['status'] == 'FAIL').sum()}")
print("\nCOHORT SUMMARY:")
print(summary_df.to_string(index=False))
print("\nOUTPUTS:")
print(CASE_REPORT)
print(LABEL_REPORT)
print(SUMMARY_REPORT)
print(TEXT_SUMMARY)
if error_rows:
    print(ERROR_REPORT)

print("\nSCRIPT 45 COMPLETED")
