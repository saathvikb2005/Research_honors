
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST = (
    ROOT / "results" / "cohort_phase" / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

OUTPUT = (
    ROOT / "results" / "model_development"
    / "step17h_nifti_mask_geometry_audit"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST)

df = df[df["cohort"].isin(["CPTAC-PDA", "MSD"])].copy()

results = []

print("=" * 75)
print("STEP 17H: NIFTI ANATOMICAL MASK GEOMETRY AUDIT")
print("=" * 75)

for _, row in df.iterrows():

    patient = row["patient_id"]
    cohort = row["cohort"]

    ct_path = Path(str(row["ct_path"]))
    mask_path = Path(str(row["pancreas_mask_path"]))

    record = {
        "patient_id": patient,
        "cohort": cohort,
        "ct_exists": ct_path.is_file(),
        "mask_exists": mask_path.is_file(),
        "ct_shape": None,
        "mask_shape": None,
        "ct_orientation": None,
        "mask_orientation": None,
        "shape_match": False,
        "affine_match": False,
        "orientation_match": False,
        "mask_unique_values": None,
        "mask_foreground_voxels": None,
        "status": "FAIL"
    }

    try:

        if not ct_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError("CT or mask file missing")

        ct = nib.load(str(ct_path))
        mask = nib.load(str(mask_path))

        ct_shape = tuple(ct.shape[:3])
        mask_shape = tuple(mask.shape[:3])

        ct_orientation = "".join(
            nib.aff2axcodes(ct.affine)
        )

        mask_orientation = "".join(
            nib.aff2axcodes(mask.affine)
        )

        shape_match = ct_shape == mask_shape

        affine_match = np.allclose(
            ct.affine,
            mask.affine,
            atol=1e-4,
            rtol=0
        )

        orientation_match = (
            ct_orientation == mask_orientation
        )

        mask_data = np.asarray(
            mask.dataobj
        )

        unique_values = np.unique(mask_data)

        foreground = int(
            np.count_nonzero(mask_data)
        )

        record.update({
            "ct_shape": str(ct_shape),
            "mask_shape": str(mask_shape),
            "ct_orientation": ct_orientation,
            "mask_orientation": mask_orientation,
            "shape_match": shape_match,
            "affine_match": affine_match,
            "orientation_match": orientation_match,
            "mask_unique_values": json.dumps(
                unique_values.tolist()
            ),
            "mask_foreground_voxels": foreground,
            "status": (
                "PASS"
                if shape_match
                and affine_match
                and orientation_match
                and foreground > 0
                else "REVIEW"
            )
        })

    except Exception as exc:

        record["status"] = "ERROR"
        record["error"] = str(exc)

    results.append(record)

    print(
        f"{patient:20s} | "
        f"{cohort:10s} | "
        f"{record['status']}"
    )


report = pd.DataFrame(results)

csv_path = OUTPUT / "nifti_mask_geometry_audit.csv"
json_path = OUTPUT / "step17h_summary.json"

report.to_csv(csv_path, index=False)

summary = {
    "total_patients": len(report),
    "cohort_counts": (
        report["cohort"].value_counts().to_dict()
    ),
    "status_counts": (
        report["status"].value_counts().to_dict()
    ),
    "shape_matches": int(report["shape_match"].sum()),
    "affine_matches": int(report["affine_match"].sum()),
    "orientation_matches": int(
        report["orientation_match"].sum()
    ),
    "all_masks_nonempty": int(
        (
            report["mask_foreground_voxels"]
            .fillna(0) > 0
        ).sum()
    ),
    "inspection_only": True,
    "original_files_modified": False
}

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 75)
print("STEP 17H SUMMARY")
print("=" * 75)

print(json.dumps(summary, indent=4))

print("\nCSV:", csv_path)
print("JSON:", json_path)

print("\nSTEP 17H AUDIT COMPLETED")
