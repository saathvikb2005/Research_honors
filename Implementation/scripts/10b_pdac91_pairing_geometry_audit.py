
from pathlib import Path
import re
import numpy as np
import pandas as pd
import nibabel as nib

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

CT_DIR = BASE_DIR / "Volumes"
PANCREAS_DIR = BASE_DIR / "Pancreas_Masks"
TUMOR_DIR = BASE_DIR / "Tumor_Masks"

OUTPUT_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "pdac91_pairing_geometry_audit.csv"

# Tolerances for numerical geometry comparisons
SPACING_TOL = 1e-4
AFFINE_TOL = 1e-3


# ============================================================
# CASE IDENTIFIER NORMALIZATION
# ============================================================

def normalize_case_id(filename):
    """
    Examples:
    C3L_00395.nii.gz          -> C3L_00395
    C3L-00395_pancreas.nii.gz -> C3L_00395
    C3L-00395_tumor.nii.gz    -> C3L_00395
    pancreas_009.nii.gz       -> pancreas_009
    """

    name = filename

    if name.endswith(".nii.gz"):
        name = name[:-7]

    for suffix in ("_pancreas", "_tumor"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]

    name = name.replace("-", "_")

    return name


# ============================================================
# INVENTORY
# ============================================================

def build_inventory(folder):
    files = list(folder.glob("*.nii.gz"))
    inventory = {}

    for file in files:
        case_id = normalize_case_id(file.name)
        inventory.setdefault(case_id, []).append(file)

    return inventory


ct_inventory = build_inventory(CT_DIR)
pancreas_inventory = build_inventory(PANCREAS_DIR)
tumor_inventory = build_inventory(TUMOR_DIR)

print("\n========== FILE INVENTORY ==========")
print("CT volumes:", sum(map(len, ct_inventory.values())))
print("Pancreas masks:", sum(map(len, pancreas_inventory.values())))
print("Tumor masks:", sum(map(len, tumor_inventory.values())))

all_ids = sorted(
    set(ct_inventory) |
    set(pancreas_inventory) |
    set(tumor_inventory)
)

print("Unique normalized case IDs:", len(all_ids))


# ============================================================
# NIFTI GEOMETRY INSPECTION
# ============================================================

def inspect_nifti(path):
    image = nib.load(str(path))

    shape = image.shape
    spacing = image.header.get_zooms()[:3]
    affine = image.affine
    orientation = nib.aff2axcodes(affine)

    return {
        "shape": shape,
        "spacing": np.asarray(spacing, dtype=float),
        "affine": affine,
        "orientation": "".join(orientation)
    }


def compare_geometry(reference, candidate):
    results = {}

    results["shape_match"] = (
        reference["shape"] == candidate["shape"]
    )

    spacing_diff = np.abs(
        reference["spacing"] - candidate["spacing"]
    )

    affine_diff = np.abs(
        reference["affine"] - candidate["affine"]
    )

    results["spacing_match"] = bool(
        np.allclose(
            reference["spacing"],
            candidate["spacing"],
            atol=SPACING_TOL,
            rtol=0
        )
    )

    results["affine_match"] = bool(
        np.allclose(
            reference["affine"],
            candidate["affine"],
            atol=AFFINE_TOL,
            rtol=0
        )
    )

    results["max_spacing_difference"] = float(
        np.max(spacing_diff)
    )

    results["max_affine_difference"] = float(
        np.max(affine_diff)
    )

    return results


# ============================================================
# AUDIT ALL CASES
# ============================================================

records = []

for case_id in all_ids:

    row = {
        "case_id": case_id,
        "ct_file": "",
        "pancreas_file": "",
        "tumor_file": "",
        "status": "",
        "errors": ""
    }

    errors = []
    review_reasons = []

    # Check duplicate normalized identifiers
    duplicate_found = False

    for inventory, label in [
        (ct_inventory, "CT"),
        (pancreas_inventory, "Pancreas"),
        (tumor_inventory, "Tumor")
    ]:
        if len(inventory.get(case_id, [])) > 1:
            errors.append(f"Duplicate {label} identifier")
            duplicate_found = True

    ct_files = ct_inventory.get(case_id, [])
    pancreas_files = pancreas_inventory.get(case_id, [])
    tumor_files = tumor_inventory.get(case_id, [])

    if not ct_files:
        errors.append("Missing CT")

    if not pancreas_files:
        errors.append("Missing pancreas mask")

    if not tumor_files:
        errors.append("Missing tumor mask")

    if errors:
        row["status"] = "MISSING_OR_DUPLICATE"
        row["errors"] = "; ".join(errors)
        records.append(row)
        continue

    ct_path = ct_files[0]
    pancreas_path = pancreas_files[0]
    tumor_path = tumor_files[0]

    row["ct_file"] = ct_path.name
    row["pancreas_file"] = pancreas_path.name
    row["tumor_file"] = tumor_path.name

    try:
        ct = inspect_nifti(ct_path)
        pancreas = inspect_nifti(pancreas_path)
        tumor = inspect_nifti(tumor_path)

        # Record CT geometry
        row["ct_shape"] = str(ct["shape"])
        row["ct_spacing"] = str(
            np.round(ct["spacing"], 5).tolist()
        )
        row["ct_orientation"] = ct["orientation"]

        # Record pancreas geometry
        row["pancreas_shape"] = str(pancreas["shape"])
        row["pancreas_spacing"] = str(
            np.round(pancreas["spacing"], 5).tolist()
        )
        row["pancreas_orientation"] = pancreas["orientation"]

        # Record tumor geometry
        row["tumor_shape"] = str(tumor["shape"])
        row["tumor_spacing"] = str(
            np.round(tumor["spacing"], 5).tolist()
        )
        row["tumor_orientation"] = tumor["orientation"]

        # Compare CT against both masks
        pancreas_check = compare_geometry(ct, pancreas)
        tumor_check = compare_geometry(ct, tumor)

        row["pancreas_shape_match"] = pancreas_check["shape_match"]
        row["pancreas_spacing_match"] = pancreas_check["spacing_match"]
        row["pancreas_affine_match"] = pancreas_check["affine_match"]

        row["tumor_shape_match"] = tumor_check["shape_match"]
        row["tumor_spacing_match"] = tumor_check["spacing_match"]
        row["tumor_affine_match"] = tumor_check["affine_match"]

        row["pancreas_max_affine_diff"] = (
            pancreas_check["max_affine_difference"]
        )
        row["tumor_max_affine_diff"] = (
            tumor_check["max_affine_difference"]
        )

        # Check mask values
        pancreas_data = np.asanyarray(
            nib.load(str(pancreas_path)).dataobj
        )

        tumor_data = np.asanyarray(
            nib.load(str(tumor_path)).dataobj
        )

        row["pancreas_nonzero_voxels"] = int(
            np.count_nonzero(pancreas_data)
        )

        row["tumor_nonzero_voxels"] = int(
            np.count_nonzero(tumor_data)
        )

        row["pancreas_unique_labels"] = str(
            np.unique(pancreas_data).tolist()
        )

        row["tumor_unique_labels"] = str(
            np.unique(tumor_data).tolist()
        )

        # Geometry review conditions
        for name, result in [
            ("Pancreas", pancreas_check),
            ("Tumor", tumor_check)
        ]:
            if not result["shape_match"]:
                review_reasons.append(
                    f"{name} shape mismatch"
                )

            if not result["spacing_match"]:
                review_reasons.append(
                    f"{name} spacing mismatch"
                )

            if not result["affine_match"]:
                review_reasons.append(
                    f"{name} affine mismatch"
                )

        if row["pancreas_nonzero_voxels"] == 0:
            review_reasons.append("Empty pancreas mask")

        if row["tumor_nonzero_voxels"] == 0:
            review_reasons.append("Empty tumor mask")

        if review_reasons:
            row["status"] = "REVIEW_REQUIRED"
            row["errors"] = "; ".join(review_reasons)
        else:
            row["status"] = "PASS"
            row["errors"] = ""

    except Exception as exc:
        row["status"] = "LOAD_ERROR"
        row["errors"] = str(exc)

    records.append(row)


# ============================================================
# SAVE REPORT
# ============================================================

df = pd.DataFrame(records)

df.to_csv(OUTPUT_CSV, index=False)

print("\n========== AUDIT SUMMARY ==========")
print("Total unique cases:", len(df))

print("\nStatus counts:")
print(df["status"].value_counts().to_string())

print("\n========== CASES REQUIRING REVIEW ==========")

review_df = df[df["status"] != "PASS"]

if review_df.empty:
    print("No cases require review.")
else:
    print(
        review_df[
            ["case_id", "status", "errors"]
        ].to_string(index=False)
    )

print("\nAudit saved to:")
print(OUTPUT_CSV)

print("\n========== AUDIT COMPLETED ==========")
