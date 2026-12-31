
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to

# ============================================================
# STEP 22E-B: PATIENT GEOMETRY AND AXIS-ORDER INVESTIGATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    ROOT
    / "results"
    / "cohort_phase"
    / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

PATIENT_ID = "C3L_02109"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step22e_b_patient_geometry_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_TXT = OUTPUT_DIR / "step22e_b_report.txt"
REPORT_JSON = OUTPUT_DIR / "step22e_b_summary.json"
REPORT_CSV = OUTPUT_DIR / "step22e_b_geometry_details.csv"

# ============================================================
# HELPERS
# ============================================================

def find_column(columns, exact_candidates, keyword_groups):
    lower_map = {str(c).lower(): c for c in columns}

    for candidate in exact_candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    for column in columns:
        name = str(column).lower()
        if all(any(k in name for k in group)
               for group in keyword_groups):
            return column

    return None

def affine_list(affine):
    return np.asarray(affine, dtype=float).tolist()

def spacing_from_affine(affine):
    return nib.affines.voxel_sizes(affine).astype(float).tolist()

def describe_nifti(path, label):
    path = Path(str(path))

    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")

    img = nib.load(str(path))

    result = {
        "label": label,
        "path": str(path),
        "shape": list(img.shape),
        "ndim": int(len(img.shape)),
        "axis_codes": list(nib.aff2axcodes(img.affine)),
        "spacing_mm": spacing_from_affine(img.affine),
        "affine": affine_list(img.affine),
        "qform_code": int(img.header["qform_code"]),
        "sform_code": int(img.header["sform_code"]),
        "dtype": str(img.get_data_dtype()),
    }

    return img, result

def format_vector(values):
    return "[" + ", ".join(
        f"{float(v):.6f}" for v in values
    ) + "]"

# ============================================================
# MAIN
# ============================================================

lines = []

def log(message=""):
    print(message)
    lines.append(str(message))

summary = {
    "step": "22E-B",
    "patient_id": PATIENT_ID,
    "status": "STARTED",
    "source_files_modified": False,
    "patient_bags_modified": False,
    "checkpoints_modified": False,
}

try:
    log("=" * 75)
    log("STEP 22E-B: PATIENT GEOMETRY AND AXIS-ORDER INVESTIGATION")
    log("=" * 75)

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    df = pd.read_csv(MANIFEST, low_memory=False)

    log(f"Manifest: {MANIFEST}")
    log(f"Manifest rows: {len(df)}")
    log(f"Manifest columns: {list(df.columns)}")

    # --------------------------------------------------------
    # Identify patient ID column
    # --------------------------------------------------------

    id_col = find_column(
        df.columns,
        ["patient_id", "PatientID", "case_id", "subject_id"],
        [["patient"]]
    )

    if id_col is None:
        raise ValueError(
            "Could not identify patient ID column. "
            f"Available columns: {list(df.columns)}"
        )

    patient_rows = df[
        df[id_col].astype(str).str.strip() == PATIENT_ID
    ]

    if len(patient_rows) != 1:
        raise ValueError(
            f"Expected exactly one manifest row for {PATIENT_ID}; "
            f"found {len(patient_rows)}."
        )

    row = patient_rows.iloc[0]

    log(f"\nPatient ID column: {id_col}")
    log(f"Patient records found: {len(patient_rows)}")

    # --------------------------------------------------------
    # Identify CT and pancreas-mask paths
    # --------------------------------------------------------

    ct_col = find_column(
        df.columns,
        [
            "ct_path",
            "ct_nifti_path",
            "image_path",
            "image_nifti_path",
            "nifti_path",
            "ct_file",
        ],
        [["ct", "image"], ["path"]]
    )

    mask_col = find_column(
        df.columns,
        [
            "pancreas_mask_path",
            "mask_path",
            "pancreas_nifti_path",
            "segmentation_path",
        ],
        [["mask"], ["path"]]
    )

    if ct_col is None or mask_col is None:
        raise ValueError(
            "Could not identify CT/mask path columns.\n"
            f"Detected CT column: {ct_col}\n"
            f"Detected mask column: {mask_col}\n"
            f"Available columns: {list(df.columns)}"
        )

    ct_path = Path(str(row[ct_col])).expanduser()
    mask_path = Path(str(row[mask_col])).expanduser()

    log(f"\nCT path column: {ct_col}")
    log(f"Mask path column: {mask_col}")
    log(f"CT path: {ct_path}")
    log(f"Mask path: {mask_path}")

    # --------------------------------------------------------
    # Load original source images
    # --------------------------------------------------------

    ct_img, ct_original = describe_nifti(
        ct_path, "Original CT"
    )

    mask_img, mask_original = describe_nifti(
        mask_path, "Original pancreas mask"
    )

    log("\n" + "=" * 75)
    log("1. ORIGINAL SOURCE GEOMETRY")
    log("=" * 75)

    for item in [ct_original, mask_original]:
        log(f"\n{item['label']}")
        log(f"Shape: {item['shape']}")
        log(f"Axis codes: {item['axis_codes']}")
        log(f"Spacing (mm): {format_vector(item['spacing_mm'])}")
        log(f"qform code: {item['qform_code']}")
        log(f"sform code: {item['sform_code']}")
        log("Affine:")
        for affine_row in item["affine"]:
            log("  " + format_vector(affine_row))

    original_shape_match = (
        tuple(ct_img.shape) == tuple(mask_img.shape)
    )

    original_affine_match = np.allclose(
        ct_img.affine,
        mask_img.affine,
        atol=1e-5
    )

    log("\nOriginal CT/mask shape match: "
        f"{original_shape_match}")
    log("Original CT/mask affine match: "
        f"{original_affine_match}")

    # --------------------------------------------------------
    # Reproduce Step 6 NIfTI transformation
    # --------------------------------------------------------

    log("\n" + "=" * 75)
    log("2. REPRODUCE STEP 6 NIFTI TRANSFORMATION")
    log("=" * 75)

    ct_ras = nib.as_closest_canonical(ct_img)

    mask_aligned = resample_from_to(
        mask_img,
        (ct_ras.shape, ct_ras.affine),
        order=0
    )

    ct_xyz = ct_ras.get_fdata(dtype=np.float32)
    mask_xyz = (
        mask_aligned.get_fdata(dtype=np.float32) > 0
    ).astype(np.uint8)

    ct_zyx = np.transpose(ct_xyz, (2, 1, 0))
    mask_zyx = np.transpose(mask_xyz, (2, 1, 0))

    canonical_info = {
        "canonical_ras_shape": list(ct_ras.shape),
        "canonical_ras_axis_codes": list(
            nib.aff2axcodes(ct_ras.affine)
        ),
        "canonical_ras_spacing_mm": spacing_from_affine(
            ct_ras.affine
        ),
        "canonical_ras_affine": affine_list(ct_ras.affine),
        "step6_transpose": [2, 1, 0],
        "step6_ct_zyx_shape": list(ct_zyx.shape),
        "step6_mask_zyx_shape": list(mask_zyx.shape),
        "step6_mask_positive_voxels": int(mask_zyx.sum()),
        "step6_mask_positive_slices": int(
            np.count_nonzero(mask_zyx.reshape(mask_zyx.shape[0], -1).sum(axis=1))
        ),
    }

    log(f"Canonical RAS shape: {ct_ras.shape}")
    log(
        "Canonical RAS axis codes: "
        f"{canonical_info['canonical_ras_axis_codes']}"
    )
    log(
        "Canonical RAS spacing (mm): "
        f"{format_vector(canonical_info['canonical_ras_spacing_mm'])}"
    )

    log(f"\nAfter Step 6 transpose (2,1,0):")
    log(f"CT ZYX shape: {ct_zyx.shape}")
    log(f"Mask ZYX shape: {mask_zyx.shape}")
    log(f"Mask-positive voxels: {int(mask_zyx.sum())}")
    log(
        "Mask-positive slices on axis 0: "
        f"{canonical_info['step6_mask_positive_slices']}"
    )

    # --------------------------------------------------------
    # Determine which canonical axis becomes Step 6 slice axis
    # --------------------------------------------------------

    log("\n" + "=" * 75)
    log("3. AXIS MAPPING")
    log("=" * 75)

    canonical_shape = tuple(ct_ras.shape)
    transposed_shape = tuple(ct_zyx.shape)

    axis_mapping = {
        "step6_axis_0": "canonical_axis_2",
        "step6_axis_1": "canonical_axis_1",
        "step6_axis_2": "canonical_axis_0",
        "step6_slice_axis": 0,
        "canonical_axis_used_as_slice_axis": 2,
        "canonical_axis_codes": list(
            nib.aff2axcodes(ct_ras.affine)
        ),
        "canonical_axis_spacing_mm": spacing_from_affine(
            ct_ras.affine
        ),
        "step6_slice_axis_spacing_mm": float(
            spacing_from_affine(ct_ras.affine)[2]
        ),
    }

    for key, value in axis_mapping.items():
        log(f"{key}: {value}")

    log("\nExpected relationship:")
    log(
        "Step6 ZYX shape must equal "
        "(canonical RAS shape[2], shape[1], shape[0])."
    )

    expected_transposed_shape = (
        canonical_shape[2],
        canonical_shape[1],
        canonical_shape[0],
    )

    transpose_check = (
        transposed_shape == expected_transposed_shape
    )

    log(f"Expected transposed shape: {expected_transposed_shape}")
    log(f"Actual transposed shape: {transposed_shape}")
    log(f"Transpose relationship correct: {transpose_check}")

    # --------------------------------------------------------
    # Mask and CT checks after alignment
    # --------------------------------------------------------

    log("\n" + "=" * 75)
    log("4. POST-ALIGNMENT CT/MASK CHECKS")
    log("=" * 75)

    aligned_shape_match = (
        ct_xyz.shape == mask_xyz.shape
    )

    aligned_affine_match = np.allclose(
        ct_ras.affine,
        mask_aligned.affine,
        atol=1e-5
    )

    mask_slice_counts = mask_zyx.reshape(
        mask_zyx.shape[0], -1
    ).sum(axis=1)

    positive_indices = np.flatnonzero(mask_slice_counts)

    log(f"CT/mask aligned shape match: {aligned_shape_match}")
    log(f"CT/mask aligned affine match: {aligned_affine_match}")
    log(f"Positive mask slices: {len(positive_indices)}")

    if len(positive_indices):
        log(f"First positive slice: {int(positive_indices[0])}")
        log(f"Last positive slice: {int(positive_indices[-1])}")
        log(
            "Middle positive slice: "
            f"{int(positive_indices[len(positive_indices)//2])}"
        )

    # --------------------------------------------------------
    # Compare reported dimensions
    # --------------------------------------------------------

    log("\n" + "=" * 75)
    log("5. COMPARISON WITH PREVIOUS AUDIT")
    log("=" * 75)

    log("Step22E-A console shape: (512, 94, 512)")
    log("Earlier Step22D reported shape: (94, 512, 512)")
    log(f"Reproduced Step6 shape: {transposed_shape}")

    if transposed_shape == (512, 94, 512):
        comparison = (
            "Reproduced Step6 shape matches Step22E-A. "
            "The Step22D shape likely refers to a different "
            "axis convention or an earlier representation. "
            "Inspect the Step22D CSV field definition."
        )
    elif transposed_shape == (94, 512, 512):
        comparison = (
            "Reproduced Step6 shape matches the Step22D shape, "
            "not the Step22E-A console shape. Investigate the "
            "Step22E-A loading/transposition path."
        )
    else:
        comparison = (
            "Reproduced shape matches neither reported shape. "
            "Inspect manifest paths and the earlier audit implementations."
        )

    log(comparison)

    # --------------------------------------------------------
    # Save structured results
    # --------------------------------------------------------

    summary.update({
        "status": "COMPLETED",
        "ct_original": ct_original,
        "mask_original": mask_original,
        "original_shape_match": bool(original_shape_match),
        "original_affine_match": bool(original_affine_match),
        "canonical_and_step6": canonical_info,
        "axis_mapping": axis_mapping,
        "transpose_check": bool(transpose_check),
        "aligned_shape_match": bool(aligned_shape_match),
        "aligned_affine_match": bool(aligned_affine_match),
        "positive_mask_slice_indices": [
            int(x) for x in positive_indices
        ],
        "previous_audit_comparison": comparison,
        "source_files_modified": False,
        "patient_bags_modified": False,
        "checkpoints_modified": False,
    })

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rows = []

    for item in [ct_original, mask_original]:
        rows.append({
            "patient_id": PATIENT_ID,
            "image": item["label"],
            "shape": str(item["shape"]),
            "axis_codes": str(item["axis_codes"]),
            "spacing_mm": str(item["spacing_mm"]),
            "path": item["path"],
        })

    rows.append({
        "patient_id": PATIENT_ID,
        "image": "Canonical CT RAS",
        "shape": str(canonical_info["canonical_ras_shape"]),
        "axis_codes": str(canonical_info["canonical_ras_axis_codes"]),
        "spacing_mm": str(canonical_info["canonical_ras_spacing_mm"]),
        "path": str(ct_path),
    })

    rows.append({
        "patient_id": PATIENT_ID,
        "image": "Step6 CT ZYX",
        "shape": str(canonical_info["step6_ct_zyx_shape"]),
        "axis_codes": "ZYX after transpose",
        "spacing_mm": "See canonical axis mapping",
        "path": str(ct_path),
    })

    pd.DataFrame(rows).to_csv(REPORT_CSV, index=False)

    log("\n" + "=" * 75)
    log("OUTPUTS")
    log("=" * 75)
    log(f"JSON: {REPORT_JSON}")
    log(f"CSV: {REPORT_CSV}")
    log(f"Report: {REPORT_TXT}")

    log("\nFINAL STATUS: STEP22E-B COMPLETED")
    log("No source images, masks, bags or checkpoints were modified.")

except Exception as exc:
    summary["status"] = "FAILED"
    summary["error"] = str(exc)
    summary["traceback"] = traceback.format_exc()

    log("\nERROR:")
    log(str(exc))
    log(traceback.format_exc())

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

finally:
    REPORT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

print("\nSTEP22E-B execution finished.")