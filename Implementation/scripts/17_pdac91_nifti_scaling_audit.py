
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")
CT_DIR = BASE / "Volumes"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\ct_intensity_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

records = []

for i, path in enumerate(sorted(CT_DIR.glob("*.nii.gz")), 1):

    case_id = path.name[:-7]

    print(f"[{i}/91] {case_id}")

    img = nib.load(str(path))

    # Effective scaling from the data proxy
    proxy = img.dataobj

    slope = float(proxy.slope)
    intercept = float(proxy.inter)

    # Header fields may be undefined after Nibabel
    # has transferred scaling information to the proxy.
    header_slope = img.header["scl_slope"]
    header_inter = img.header["scl_inter"]

    data = img.get_fdata(dtype=np.float32)

    finite = np.isfinite(data)
    values = data[finite]

    records.append({
        "case_id": case_id,
        "shape": str(data.shape),
        "dtype": str(img.get_data_dtype()),

        "proxy_slope": slope,
        "proxy_intercept": intercept,

        "header_scl_slope": float(header_slope),
        "header_scl_inter": float(header_inter),

        "scaled_min": float(values.min()),
        "scaled_max": float(values.max()),
        "scaled_mean": float(values.mean()),
        "scaled_std": float(values.std()),

        "finite_voxels": int(finite.sum()),
        "nonfinite_voxels": int((~finite).sum()),

        "orientation": "".join(
            nib.aff2axcodes(img.affine)
        ),

        "spacing": str(
            np.round(img.header.get_zooms()[:3], 4).tolist()
        )
    })

    del data, values, finite

df = pd.DataFrame(records)

output = OUT / "pdac91_nifti_scaling_audit.csv"
df.to_csv(output, index=False)

print("\n========== SCALING SUMMARY ==========")

for column in [
    "proxy_slope",
    "proxy_intercept",
    "header_scl_slope",
    "header_scl_inter",
    "scaled_min",
    "scaled_max",
    "scaled_mean"
]:
    print(f"\n{column}")
    print(df.groupby(
        df["case_id"].str.startswith("pancreas_")
        .map({True: "MSD", False: "TCIA"})
    )[column].agg(["count", "min", "median", "max"]))

print("\nNon-finite values:", df["nonfinite_voxels"].sum())
print("Cases:", len(df))
print("Saved:", output)
