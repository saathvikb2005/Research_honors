
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

VOLUME_DIR = BASE / "Volumes"
PANCREAS_DIR = BASE / "Pancreas_Masks"
TUMOR_DIR = BASE / "Tumor_Masks"

OUTPUT_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# FILE INVENTORY
# --------------------------------------------------

def get_nifti_files(folder):
    return {
        p.name[:-7]: p
        for p in folder.glob("*.nii.gz")
    }


volumes = get_nifti_files(VOLUME_DIR)
pancreas_masks = get_nifti_files(PANCREAS_DIR)
tumor_masks = get_nifti_files(TUMOR_DIR)

print("\n========== FILE INVENTORY ==========")
print("CT volumes:", len(volumes))
print("Pancreas masks:", len(pancreas_masks))
print("Tumor masks:", len(tumor_masks))

all_ids = sorted(
    set(volumes) | set(pancreas_masks) | set(tumor_masks)
)

# --------------------------------------------------
# NIFTI AUDIT
# --------------------------------------------------

results = []

for case_id in all_ids:

    row = {
        "case_id": case_id,
        "ct_file": volumes.get(case_id, None),
        "pancreas_file": pancreas_masks.get(case_id, None),
        "tumor_file": tumor_masks.get(case_id, None),
        "status": "PASS",
        "errors": ""
    }

    errors = []

    # Check file availability
    if case_id not in volumes:
        errors.append("Missing CT")

    if case_id not in pancreas_masks:
        errors.append("Missing pancreas mask")

    if case_id not in tumor_masks:
        errors.append("Missing tumor mask")

    if errors:
        row["status"] = "MISSING_FILE"
        row["errors"] = "; ".join(errors)
        results.append(row)
        continue

    try:
        ct = nib.load(str(volumes[case_id]))
        pancreas = nib.load(str(pancreas_masks[case_id]))
        tumor = nib.load(str(tumor_masks[case_id]))

        # Geometry
        ct_shape = ct.shape
        pancreas_shape = pancreas.shape
        tumor_shape = tumor.shape

        ct_spacing = ct.header.get_zooms()[:3]
        pancreas_spacing = pancreas.header.get_zooms()[:3]
        tumor_spacing = tumor.header.get_zooms()[:3]

        pancreas_affine_match = np.allclose(
            ct.affine, pancreas.affine, atol=1e-3
        )

        tumor_affine_match = np.allclose(
            ct.affine, tumor.affine, atol=1e-3
        )

        pancreas_shape_match = ct_shape == pancreas_shape
        tumor_shape_match = ct_shape == tumor_shape

        # Mask content
        pancreas_data = np.asanyarray(pancreas.dataobj)
        tumor_data = np.asanyarray(tumor.dataobj)

        pancreas_values = np.unique(pancreas_data)
        tumor_values = np.unique(tumor_data)

        pancreas_voxels = int(np.count_nonzero(pancreas_data))
        tumor_voxels = int(np.count_nonzero(tumor_data))

        # Record errors
        if not pancreas_shape_match:
            errors.append("Pancreas shape mismatch")

        if not tumor_shape_match:
            errors.append("Tumor shape mismatch")

        if not pancreas_affine_match:
            errors.append("Pancreas affine mismatch")

        if not tumor_affine_match:
            errors.append("Tumor affine mismatch")

        if pancreas_voxels == 0:
            errors.append("Empty pancreas mask")

        if tumor_voxels == 0:
            errors.append("Empty tumor mask")

        row.update({
            "ct_shape": str(ct_shape),
            "pancreas_shape": str(pancreas_shape),
            "tumor_shape": str(tumor_shape),

            "ct_spacing": str(ct_spacing),
            "pancreas_spacing": str(pancreas_spacing),
            "tumor_spacing": str(tumor_spacing),

            "pancreas_affine_match": pancreas_affine_match,
            "tumor_affine_match": tumor_affine_match,

            "pancreas_shape_match": pancreas_shape_match,
            "tumor_shape_match": tumor_shape_match,

            "pancreas_unique_values": str(pancreas_values.tolist()),
            "tumor_unique_values": str(tumor_values.tolist()),

            "pancreas_voxels": pancreas_voxels,
            "tumor_voxels": tumor_voxels
        })

        if errors:
            row["status"] = "REVIEW_REQUIRED"

    except Exception as e:
        errors.append(f"Loading error: {str(e)}")
        row["status"] = "LOAD_ERROR"

    row["errors"] = "; ".join(errors)
    results.append(row)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "pdac91_dataset_audit.csv"
df.to_csv(csv_path, index=False)

print("\n========== AUDIT SUMMARY ==========")
print("Total cases:", len(df))
print("PASS:", (df["status"] == "PASS").sum())
print("REVIEW REQUIRED:", (df["status"] == "REVIEW_REQUIRED").sum())
print("MISSING FILE:", (df["status"] == "MISSING_FILE").sum())
print("LOAD ERROR:", (df["status"] == "LOAD_ERROR").sum())

print("\nAudit saved to:")
print(csv_path)

print("\n========== CASES REQUIRING REVIEW ==========")
print(
    df[df["status"] != "PASS"][
        ["case_id", "status", "errors"]
    ].to_string(index=False)
)

print("\n========== AUDIT COMPLETED ==========")
