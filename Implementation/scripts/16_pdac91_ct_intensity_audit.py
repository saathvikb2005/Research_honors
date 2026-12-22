
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

CT_DIR = BASE / "Volumes"
METADATA = BASE / "Metadata.xlsx"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\ct_intensity_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

MAX_PERCENTILE_SAMPLES = 2_000_000
RNG = np.random.default_rng(42)


def normalize(name):
    return name.replace("-", "_").strip().lower()


metadata = pd.read_excel(METADATA)

metadata.columns = [
    "serial_number",
    "case_id",
    "source",
    "tumor_diameter_cm",
    "t_stage",
    "tumor_location",
    "mpd_dilation",
    "cbd_dilation",
    "pancreatic_atrophy"
]

metadata["case_id"] = metadata["case_id"].apply(
    normalize
)

source_map = dict(
    zip(metadata["case_id"], metadata["source"])
)

files = sorted(CT_DIR.glob("*.nii.gz"))

print("CT volumes found:", len(files))

records = []

for index, path in enumerate(files, start=1):

    case_id = normalize(path.name[:-7])

    print(f"[{index}/{len(files)}] Processing {case_id}")

    try:
        img = nib.load(str(path))

        # Load only one CT volume at a time.
        data = img.get_fdata(dtype=np.float32)

        finite = np.isfinite(data)
        finite_values = data[finite]

        if finite_values.size == 0:
            raise ValueError("No finite image voxels")

        # Deterministic sampling for percentile calculation.
        if finite_values.size > MAX_PERCENTILE_SAMPLES:
            sample_indices = RNG.choice(
                finite_values.size,
                MAX_PERCENTILE_SAMPLES,
                replace=False
            )
            sample = finite_values[sample_indices]
        else:
            sample = finite_values

        percentiles = np.percentile(
            sample,
            [1, 5, 25, 50, 75, 95, 99]
        )

        zooms = img.header.get_zooms()[:3]
        orientation = nib.aff2axcodes(img.affine)

        # NIfTI spacing is reported here.
        # It is not necessarily the original DICOM
        # SliceThickness field.
        record = {
            "case_id": case_id,
            "source": source_map.get(case_id, "UNKNOWN"),

            "shape": str(data.shape),
            "voxel_spacing_x_mm": zooms[0],
            "voxel_spacing_y_mm": zooms[1],
            "voxel_spacing_z_mm": zooms[2],

            "orientation": "".join(orientation),

            "total_voxels": data.size,
            "finite_voxels": int(finite.sum()),
            "nonfinite_voxels": int((~finite).sum()),

            "minimum": float(finite_values.min()),
            "maximum": float(finite_values.max()),
            "mean": float(finite_values.mean()),
            "std": float(finite_values.std()),

            "p01": percentiles[0],
            "p05": percentiles[1],
            "p25": percentiles[2],
            "p50": percentiles[3],
            "p75": percentiles[4],
            "p95": percentiles[5],
            "p99": percentiles[6],

            "status": "PASS"
        }

    except Exception as exc:
        record = {
            "case_id": case_id,
            "source": source_map.get(case_id, "UNKNOWN"),
            "status": "ERROR",
            "error": str(exc)
        }

    records.append(record)

    del data
    if "finite_values" in locals():
        del finite_values

df = pd.DataFrame(records)

report = OUT / "pdac91_ct_intensity_audit.csv"
df.to_csv(report, index=False)

print("\n========== AUDIT SUMMARY ==========")
print(df["status"].value_counts(dropna=False))

print("\n========== SOURCE SUMMARY ==========")

valid = df[df["status"] == "PASS"]

for column in [
    "voxel_spacing_x_mm",
    "voxel_spacing_y_mm",
    "voxel_spacing_z_mm",
    "minimum",
    "maximum",
    "mean",
    "std",
    "p01",
    "p50",
    "p99"
]:
    print(f"\n{column}")
    print(
        valid.groupby("source")[column]
        .agg(["count", "mean", "median", "min", "max"])
        .round(3)
    )

print("\nSaved report:")
print(report)

print("\nCT INTENSITY AUDIT COMPLETED")
