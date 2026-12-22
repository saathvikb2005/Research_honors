
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

# ============================================================
# SCRIPT 49A: AFFINE DIAGNOSTIC
# Case: C3N_02998 (CPTAC-PDA)
# Purpose: Investigate CT and mask geometry mismatch
# ============================================================

BASE = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE / "results" / "cohort_phase" /
    "script43" / "integrated_cohort_manifest_v2.csv"
)

CASE_ID = "C3N_02998"


def print_geometry(name, path):
    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    path = Path(str(path))

    print("File:", path)

    if not path.exists():
        print("ERROR: File does not exist!")
        return None

    img = nib.load(str(path))
    canonical = nib.as_closest_canonical(img)

    print("\nORIGINAL GEOMETRY")
    print("Shape:", img.shape)
    print("Affine:")
    print(img.affine)

    print("\nCANONICAL RAS GEOMETRY")
    print("Shape:", canonical.shape)
    print("Affine:")
    print(canonical.affine)

    print("\nVOXEL INFORMATION")
    print("Voxel spacing:",
          nib.affines.voxel_sizes(canonical.affine))

    print("Orientation:",
          nib.aff2axcodes(canonical.affine))

    qform, qcode = img.get_qform(coded=True)
    sform, scode = img.get_sform(coded=True)

    print("\nQFORM")
    print("Code:", qcode)
    print(qform)

    print("\nSFORM")
    print("Code:", scode)
    print(sform)

    return canonical


def compare_geometry(name_a, img_a, name_b, img_b):

    print("\n" + "-" * 75)
    print(f"COMPARISON: {name_a} vs {name_b}")
    print("-" * 75)

    print("Same shape:",
          img_a.shape == img_b.shape)

    print("Same affine (atol=1e-3):",
          np.allclose(
              img_a.affine,
              img_b.affine,
              atol=1e-3
          ))

    print("Maximum absolute affine difference:",
          np.max(np.abs(
              img_a.affine - img_b.affine
          )))

    print("\nAffine difference matrix:")
    print(img_a.affine - img_b.affine)

    if img_a.shape == img_b.shape:
        print("\nShapes match.")
    else:
        print("\nWARNING: Shapes differ.")

    if np.allclose(img_a.affine, img_b.affine, atol=1e-3):
        print("Geometry appears compatible.")
    else:
        print("GEOMETRY MISMATCH: Further investigation required.")


def main():

    print("=" * 75)
    print("SCRIPT 49A: AFFINE DIAGNOSTIC")
    print("=" * 75)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    df = pd.read_csv(MANIFEST_PATH)

    required_columns = [
        "patient_id",
        "ct_path",
        "pancreas_mask_path",
        "tumor_mask_path"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise KeyError(
                f"Missing column in manifest: {col}"
            )

    selected = df[
        df["patient_id"].astype(str).str.strip().str.lower()
        == CASE_ID.lower()
    ]

    if len(selected) != 1:
        raise ValueError(
            f"Expected one record for {CASE_ID}; "
            f"found {len(selected)}"
        )

    row = selected.iloc[0]

    ct_img = print_geometry(
        "CT VOLUME",
        row["ct_path"]
    )

    pancreas_img = print_geometry(
        "PANCREAS MASK",
        row["pancreas_mask_path"]
    )

    tumour_img = print_geometry(
        "TUMOUR MASK",
        row["tumor_mask_path"]
    )

    if any(x is None for x in [
        ct_img, pancreas_img, tumour_img
    ]):
        raise RuntimeError(
            "One or more NIfTI files could not be loaded."
        )

    print("\n" + "=" * 75)
    print("PAIRWISE CANONICAL GEOMETRY COMPARISON")
    print("=" * 75)

    compare_geometry(
        "CT",
        ct_img,
        "PANCREAS MASK",
        pancreas_img
    )

    compare_geometry(
        "CT",
        ct_img,
        "TUMOUR MASK",
        tumour_img
    )

    compare_geometry(
        "PANCREAS MASK",
        pancreas_img,
        "TUMOUR MASK",
        tumour_img
    )

    print("\n" + "=" * 75)
    print("SCRIPT 49A COMPLETED")
    print("No images or masks were modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
