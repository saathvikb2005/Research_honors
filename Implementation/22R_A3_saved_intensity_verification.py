
from pathlib import Path
import numpy as np
import nibabel as nib
import pandas as pd

ROOT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\model_development"
    r"\step22p_full_cohort_physical_space_harmonization"
)

PATIENTS = [
    "C3N_02998",
    "C3L_04475",
    "C3L_03350",
    "PANCREAS_0050",
    "PANCREAS_0011",
    "PANCREAS_0052",
]

rows = []

print("\nSTEP22R-A3: SAVED INTENSITY VERIFICATION")
print("=" * 75)

for patient_id in PATIENTS:

    patient_dir = ROOT / "patients" / patient_id

    ct_path = (
        patient_dir /
        "ct_resampled_1p8mm_RAS_normalized.nii.gz"
    )

    metadata_path = patient_dir / "geometry_metadata.npz"

    print(f"\nPatient: {patient_id}")

    if not ct_path.is_file():
        print("ERROR: CT file missing")
        continue

    if not metadata_path.is_file():
        print("ERROR: Geometry metadata missing")
        continue

    image = nib.load(str(ct_path))
    volume = image.get_fdata(dtype=np.float32)

    finite = np.isfinite(volume)

    if not finite.all():
        print("WARNING: Non-finite voxels detected")

    values = volume[finite]

    q = np.percentile(
        values,
        [0, 1, 5, 25, 50, 75, 95, 99, 100]
    )

    with np.load(metadata_path) as meta:

        metadata_keys = list(meta.files)

        normalization_action = (
            str(meta["normalization_action"].item())
            if "normalization_action" in meta.files
            else "NOT STORED"
        )

        source_affine = (
            meta["source_affine"]
            if "source_affine" in meta.files
            else None
        )

        target_affine = (
            meta["target_affine"]
            if "target_affine" in meta.files
            else None
        )

    axis_codes = nib.aff2axcodes(image.affine)
    spacing = nib.affines.voxel_sizes(image.affine)

    print("Shape:", volume.shape)
    print("Axis codes:", axis_codes)
    print("Spacing:", spacing)
    print("Finite voxels:", int(finite.sum()))
    print("Minimum:", float(values.min()))
    print("Maximum:", float(values.max()))
    print("Mean:", float(values.mean()))
    print("Standard deviation:", float(values.std()))
    print("Percentiles [0,1,5,25,50,75,95,99,100]:")
    print(q)
    print("Fraction near zero:", float(np.mean(np.abs(values) < 1e-6)))
    print("Unique values (rounded 4 decimals):",
          int(np.unique(np.round(values, 4)).size))
    print("Metadata keys:", metadata_keys)
    print("Normalization action:", normalization_action)

    rows.append({
        "patient_id": patient_id,
        "shape": str(volume.shape),
        "axis_codes": str(axis_codes),
        "spacing_x": float(spacing[0]),
        "spacing_y": float(spacing[1]),
        "spacing_z": float(spacing[2]),
        "finite_voxels": int(finite.sum()),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "q01": float(q[1]),
        "q05": float(q[2]),
        "median": float(q[4]),
        "q95": float(q[6]),
        "q99": float(q[7]),
        "fraction_near_zero": float(
            np.mean(np.abs(values) < 1e-6)
        ),
        "unique_rounded_4dp": int(
            np.unique(np.round(values, 4)).size
        ),
        "normalization_action": normalization_action,
    })

output_dir = ROOT.parent / "step22r_a3_saved_intensity_verification"
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(rows)

csv_path = output_dir / "step22r_a3_intensity_results.csv"
df.to_csv(csv_path, index=False)

print("\n" + "=" * 75)
print("FINAL SUMMARY")
print(df.to_string(index=False))
print("\nSaved:", csv_path)
print("Patients inspected:", len(df))
print("Errors:", len(PATIENTS) - len(df))
