
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

# ============================================================
# STEP 22R - VISUAL ANATOMICAL AND ORIENTATION AUDIT
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

SOURCE_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step22p_full_cohort_physical_space_harmonization"
)

INPUT_CSV = SOURCE_DIR / "step22p_patient_harmonization_results.csv"

OUT = (
    ROOT
    / "results"
    / "model_development"
    / "step22r_visual_anatomical_orientation_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

# Three patients per cohort, selected by mask-volume distribution.
# This is a reproducible selection, not a clinical sampling strategy.
QUANTILES = [0.10, 0.50, 0.90]

print("=" * 75)
print("STEP 22R - VISUAL ANATOMICAL AND ORIENTATION AUDIT")
print("=" * 75)

# ============================================================
# LOAD PATIENT INDEX
# ============================================================

if not INPUT_CSV.exists():
    raise FileNotFoundError(INPUT_CSV)

df = pd.read_csv(INPUT_CSV)

required = [
    "patient_id",
    "cohort",
    "ct_output",
    "mask_output",
    "metadata_output",
    "status",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise KeyError(f"Missing columns: {missing}")

df = df[df["status"].astype(str).str.upper() == "PASS"].copy()

print(f"\nPASS patient records: {len(df)}")

def resolve_path(value):
    path = Path(str(value))
    if not path.is_absolute():
        path = ROOT / path
    return path

# ============================================================
# SELECT REPRESENTATIVE PATIENTS
# ============================================================

selected_rows = []

for cohort, group in df.groupby("cohort"):

    group = group.copy()

    if "target_mask_voxels" in group.columns:
        sort_column = "target_mask_voxels"
    elif "mask_voxels" in group.columns:
        sort_column = "mask_voxels"
    else:
        # Read mask voxel counts directly when unavailable in CSV.
        counts = []
        for _, row in group.iterrows():
            mask_img = nib.load(str(resolve_path(row["mask_output"])))
            mask = np.asarray(mask_img.dataobj)
            counts.append(int(np.count_nonzero(mask)))
        group["visual_mask_voxels"] = counts
        sort_column = "visual_mask_voxels"

    group = group.sort_values(sort_column).reset_index(drop=True)

    indices = [
        int(round(q * (len(group) - 1)))
        for q in QUANTILES
    ]

    # Avoid selecting the same patient twice.
    indices = list(dict.fromkeys(indices))

    for index in indices:
        selected_rows.append(group.iloc[index].to_dict())

selected = pd.DataFrame(selected_rows)

selected.to_csv(
    OUT / "step22r_selected_patients.csv",
    index=False
)

print("\nSELECTED PATIENTS")
print(selected[["patient_id", "cohort"]].to_string(index=False))

# ============================================================
# VISUALIZATION HELPERS
# ============================================================

def get_mask_centroid(mask):
    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        raise ValueError("Mask is empty.")

    return np.mean(coords, axis=0)

def extract_planes(ct, mask, centroid):

    x = int(round(centroid[0]))
    y = int(round(centroid[1]))
    z = int(round(centroid[2]))

    x = np.clip(x, 0, ct.shape[0] - 1)
    y = np.clip(y, 0, ct.shape[1] - 1)
    z = np.clip(z, 0, ct.shape[2] - 1)

    # Arrays are stored in XYZ order.
    # Each displayed plane is transposed for plotting.
    planes = [
        {
            "name": "Axial",
            "ct": ct[:, :, z].T,
            "mask": mask[:, :, z].T,
            "description": f"Superior index Z={z}",
            "axes": "R-L / A-P",
        },
        {
            "name": "Coronal",
            "ct": ct[:, y, :].T,
            "mask": mask[:, y, :].T,
            "description": f"Anterior index Y={y}",
            "axes": "R-L / I-S",
        },
        {
            "name": "Sagittal",
            "ct": ct[x, :, :].T,
            "mask": mask[x, :, :].T,
            "description": f"Right index X={x}",
            "axes": "A-P / I-S",
        },
    ]

    return planes

def save_patient_visual(row):

    patient_id = str(row["patient_id"])
    cohort = str(row["cohort"])

    ct_path = resolve_path(row["ct_output"])
    mask_path = resolve_path(row["mask_output"])
    metadata_path = resolve_path(row["metadata_output"])

    if not ct_path.exists():
        raise FileNotFoundError(f"CT missing: {ct_path}")

    if not mask_path.exists():
        raise FileNotFoundError(f"Mask missing: {mask_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata missing: {metadata_path}")

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    ct = np.asarray(ct_img.dataobj, dtype=np.float32)
    mask = np.asarray(mask_img.dataobj)

    if ct.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch: CT={ct.shape}, mask={mask.shape}"
        )

    if not np.allclose(
        ct_img.affine,
        mask_img.affine,
        atol=1e-3
    ):
        raise ValueError("CT and mask affine mismatch.")

    if nib.aff2axcodes(ct_img.affine) != ("R", "A", "S"):
        raise ValueError(
            f"Unexpected orientation: {nib.aff2axcodes(ct_img.affine)}"
        )

    mask_binary = mask > 0.5

    centroid = get_mask_centroid(mask_binary)

    planes = extract_planes(ct, mask_binary, centroid)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 7),
        constrained_layout=True
    )

    for ax, plane in zip(axes, planes):

        ax.imshow(
            plane["ct"],
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            origin="lower"
        )

        overlay = np.ma.masked_where(
            plane["mask"] == 0,
            plane["mask"]
        )

        ax.imshow(
            overlay,
            cmap="Reds",
            alpha=0.45,
            vmin=0,
            vmax=1,
            origin="lower"
        )

        ax.set_title(
            f"{plane['name']}\n"
            f"{plane['description']}",
            fontsize=12
        )

        ax.set_xlabel(plane["axes"])
        ax.set_ylabel("Image index")
        ax.grid(False)

    fig.suptitle(
        f"{patient_id} | {cohort}\n"
        f"RAS orientation | 1.8 mm isotropic | "
        f"Mask centroid XYZ={np.round(centroid, 1)}",
        fontsize=14
    )

    output_path = OUT / f"{patient_id}_orthogonal_overlay.png"

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Save numerical details for reproducibility.
    metadata = np.load(str(metadata_path), allow_pickle=False)

    details = {
        "patient_id": patient_id,
        "cohort": cohort,
        "ct_shape": list(ct.shape),
        "mask_shape": list(mask.shape),
        "axis_codes": list(nib.aff2axcodes(ct_img.affine)),
        "spacing_mm": nib.affines.voxel_sizes(
            ct_img.affine
        ).tolist(),
        "mask_voxels": int(np.count_nonzero(mask_binary)),
        "mask_centroid_xyz_voxels": centroid.tolist(),
        "mask_centroid_ras_mm": nib.affines.apply_affine(
            ct_img.affine,
            centroid
        ).tolist(),
        "ct_intensity_min": float(np.min(ct)),
        "ct_intensity_max": float(np.max(ct)),
        "ct_intensity_mean": float(np.mean(ct)),
        "overlay_file": str(output_path),
    }

    metadata.close()

    return details

# ============================================================
# GENERATE VISUALS
# ============================================================

audit_records = []
errors = []

for index, row in selected.iterrows():

    patient_id = str(row["patient_id"])

    print(
        f"\n[{index + 1}/{len(selected)}] "
        f"Generating views for {patient_id}"
    )

    try:
        details = save_patient_visual(row)
        details["status"] = "PASS"
        audit_records.append(details)

        print("PASS:", details["overlay_file"])

    except Exception as exc:

        errors.append({
            "patient_id": patient_id,
            "cohort": str(row["cohort"]),
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })

        print("FAIL:", exc)

# ============================================================
# SAVE AUDIT RECORDS
# ============================================================

audit_df = pd.DataFrame(audit_records)

audit_df.to_csv(
    OUT / "step22r_visual_audit_records.csv",
    index=False
)

error_df = pd.DataFrame(
    errors,
    columns=["patient_id", "cohort", "error", "traceback"]
)

error_df.to_csv(
    OUT / "step22r_errors.csv",
    index=False
)

summary = {
    "step": "22R",
    "audit": "Visual anatomical and orientation review preparation",
    "patients_selected": int(len(selected)),
    "visuals_generated": int(len(audit_records)),
    "generation_failures": int(len(errors)),
    "cohort_selection": {
        str(k): int(v)
        for k, v in selected["cohort"].value_counts().items()
    },
    "views_per_patient": [
        "Axial",
        "Coronal",
        "Sagittal"
    ],
    "selection_method": (
        "Three mask-volume quantiles per cohort: "
        "10th, 50th and 90th percentile."
    ),
    "important_limitations": [
        "This script generates views; it does not establish anatomical correctness.",
        "Visual review by a qualified reviewer is still required.",
        "Original source volumes are not included in STEP 22P outputs.",
        "The mask is a pancreas ROI mask, not a tumour segmentation.",
        "Displayed axis labels do not independently validate clinical left-right interpretation."
    ],
}

with open(
    OUT / "step22r_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("STEP 22R VISUAL GENERATION SUMMARY")
print("=" * 75)

print("Selected patients :", len(selected))
print("Visuals generated :", len(audit_records))
print("Generation errors :", len(errors))

print("\nSELECTED PATIENTS")
print(selected[["patient_id", "cohort"]].to_string(index=False))

print("\nOUTPUT DIRECTORY")
print(OUT)

print("\nIMPORTANT:")
print("Generated images require human anatomical review.")
print("Do not interpret successful image generation as anatomical validation.")

print("\nSTEP 22R VISUAL GENERATION FINISHED")