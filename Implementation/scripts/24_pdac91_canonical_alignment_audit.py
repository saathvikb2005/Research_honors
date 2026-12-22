from pathlib import Path
import re
import numpy as np
import pandas as pd
import nibabel as nib

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

CT_DIR = BASE / "Volumes"
PANCREAS_DIR = BASE / "Pancreas_Masks"
TUMOR_DIR = BASE / "Tumor_Masks"

OUT_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\canonical_alignment_audit"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOL = 1e-4


# --------------------------------------------------
# FILE IDENTIFIER NORMALIZATION
# --------------------------------------------------

def clean_name(path):
    name = path.name.lower()

    if name.endswith(".nii.gz"):
        name = name[:-7]
    elif name.endswith(".nii"):
        name = name[:-4]

    name = re.sub(r"_(pancreas|tumor)$", "", name)
    name = name.replace("-", "_")

    return name


def get_files(folder):
    return sorted(
        list(folder.glob("*.nii.gz")) +
        list(folder.glob("*.nii"))
    )


def build_index(folder):
    index = {}

    for path in get_files(folder):
        key = clean_name(path)

        if key in index:
            raise ValueError(
                f"Duplicate normalized identifier: {key}"
            )

        index[key] = path

    return index


# --------------------------------------------------
# IMAGE GEOMETRY FUNCTIONS
# --------------------------------------------------

def affine_match(a, b):
    return np.allclose(a, b, atol=TOL, rtol=0)


def image_orientation(img):
    return "".join(nib.aff2axcodes(img.affine))


def mask_values_valid(img):
    values = np.unique(np.asanyarray(img.dataobj))
    valid = np.all(np.isin(values, [0, 1]))

    return valid, ",".join(map(str, values[:10]))


def compare_images(ct, mask):
    return {
        "shape_match": ct.shape == mask.shape,
        "affine_match": affine_match(
            ct.affine, mask.affine
        ),
        "spacing_match": np.allclose(
            nib.affines.voxel_sizes(ct.affine),
            nib.affines.voxel_sizes(mask.affine),
            atol=TOL,
            rtol=0
        )
    }


# --------------------------------------------------
# MAIN AUDIT
# --------------------------------------------------

ct_index = build_index(CT_DIR)
pancreas_index = build_index(PANCREAS_DIR)
tumor_index = build_index(TUMOR_DIR)

all_ids = sorted(
    set(ct_index) |
    set(pancreas_index) |
    set(tumor_index)
)

records = []

print("Starting Script 24")
print("CT files:", len(ct_index))
print("Pancreas masks:", len(pancreas_index))
print("Tumor masks:", len(tumor_index))
print("-" * 60)

for i, case_id in enumerate(all_ids, 1):

    record = {
        "case_id": case_id,
        "status": "REVIEW_REQUIRED"
    }

    try:
        if (
            case_id not in ct_index
            or case_id not in pancreas_index
            or case_id not in tumor_index
        ):
            record["error"] = "Missing CT or segmentation mask"
            records.append(record)
            continue

        ct = nib.load(str(ct_index[case_id]))
        pancreas = nib.load(
            str(pancreas_index[case_id])
        )
        tumor = nib.load(str(tumor_index[case_id]))

        # Original geometry
        record["ct_shape"] = str(ct.shape)
        record["pancreas_shape"] = str(pancreas.shape)
        record["tumor_shape"] = str(tumor.shape)

        record["ct_orientation"] = image_orientation(ct)
        record["pancreas_orientation"] = image_orientation(
            pancreas
        )
        record["tumor_orientation"] = image_orientation(
            tumor
        )

        record["ct_spacing"] = str(
            np.round(nib.affines.voxel_sizes(ct.affine), 4)
        )

        # Original alignment checks
        p_original = compare_images(ct, pancreas)
        t_original = compare_images(ct, tumor)

        record["original_pancreas_shape_match"] = (
            p_original["shape_match"]
        )
        record["original_pancreas_affine_match"] = (
            p_original["affine_match"]
        )
        record["original_tumor_shape_match"] = (
            t_original["shape_match"]
        )
        record["original_tumor_affine_match"] = (
            t_original["affine_match"]
        )

        # Validate binary masks
        p_valid, p_values = mask_values_valid(pancreas)
        t_valid, t_values = mask_values_valid(tumor)

        record["pancreas_binary_valid"] = p_valid
        record["tumor_binary_valid"] = t_valid
        record["pancreas_values"] = p_values
        record["tumor_values"] = t_values

        # Canonical orientation, in memory only
        ct_ras = nib.as_closest_canonical(ct)
        pancreas_ras = nib.as_closest_canonical(pancreas)
        tumor_ras = nib.as_closest_canonical(tumor)

        # Post-canonical alignment
        p_canonical = compare_images(
            ct_ras, pancreas_ras
        )
        t_canonical = compare_images(
            ct_ras, tumor_ras
        )

        record["canonical_ct_orientation"] = (
            image_orientation(ct_ras)
        )
        record["canonical_pancreas_orientation"] = (
            image_orientation(pancreas_ras)
        )
        record["canonical_tumor_orientation"] = (
            image_orientation(tumor_ras)
        )

        record["canonical_pancreas_shape_match"] = (
            p_canonical["shape_match"]
        )
        record["canonical_pancreas_affine_match"] = (
            p_canonical["affine_match"]
        )
        record["canonical_tumor_shape_match"] = (
            t_canonical["shape_match"]
        )
        record["canonical_tumor_affine_match"] = (
            t_canonical["affine_match"]
        )

        # Overall case decision
        checks = [
            p_original["shape_match"],
            p_original["affine_match"],
            t_original["shape_match"],
            t_original["affine_match"],
            p_canonical["shape_match"],
            p_canonical["affine_match"],
            t_canonical["shape_match"],
            t_canonical["affine_match"],
            p_valid,
            t_valid,
            image_orientation(ct_ras) == "RAS",
            image_orientation(pancreas_ras) == "RAS",
            image_orientation(tumor_ras) == "RAS"
        ]

        record["status"] = (
            "PASS" if all(checks) else "REVIEW_REQUIRED"
        )

    except Exception as e:
        record["status"] = "ERROR"
        record["error"] = str(e)

    records.append(record)

    print(
        f"[{i}/{len(all_ids)}] "
        f"{case_id}: {record['status']}"
    )


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

df = pd.DataFrame(records)

csv_path = OUT_DIR / (
    "pdac91_canonical_alignment_report.csv"
)

df.to_csv(csv_path, index=False)

print("\n" + "=" * 60)
print("SCRIPT 24 SUMMARY")
print("=" * 60)

print("Total cases:", len(df))
print("\nStatus counts:")
print(df["status"].value_counts(dropna=False))

print("\nCSV saved to:")
print(csv_path)

print("\nScript 24 completed.")