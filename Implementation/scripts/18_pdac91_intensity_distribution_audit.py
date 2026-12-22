
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")
CT_DIR = BASE / "Volumes"
PAN_DIR = BASE / "Pancreas_Masks"
TUM_DIR = BASE / "Tumor_Masks"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\ct_intensity_audit"
)
OUT.mkdir(parents=True, exist_ok=True)



def find_mask(folder, case_id, mask_type):
    """
    Match CT IDs against mask filenames, ignoring
    hyphens and underscores and removing mask suffixes.
    """

    target = (
        case_id.replace("_", "")
        .replace("-", "")
        .lower()
    )

    suffix = f"_{mask_type}"

    for path in folder.glob("*.nii.gz"):
        name = path.name[:-7]

        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]

        normalized = (
            name.replace("_", "")
            .replace("-", "")
            .lower()
        )

        if normalized == target:
            return path

    raise FileNotFoundError(
        f"{mask_type} mask not found for {case_id}"
    )



def summarize(values, prefix):
    values = np.asarray(values)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_p01": np.nan,
            f"{prefix}_p99": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
        }

    return {
        f"{prefix}_count": int(len(values)),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p01": float(np.percentile(values, 1)),
        f"{prefix}_p99": float(np.percentile(values, 99)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


records = []

ct_files = sorted(CT_DIR.glob("*.nii.gz"))

for i, ct_path in enumerate(ct_files, 1):
    case_id = ct_path.name[:-7]
    source = "MSD" if case_id.startswith("pancreas_") else "TCIA"

    print(f"[{i}/{len(ct_files)}] {case_id}")

    ct_img = nib.load(str(ct_path))
    ct = ct_img.get_fdata(dtype=np.float32)

    pan_path = find_mask(PAN_DIR, case_id, "pancreas")
    tum_path = find_mask(TUM_DIR, case_id, "tumor")

    pan_img = nib.load(str(pan_path))
    tum_img = nib.load(str(tum_path))

    pancreas = pan_img.get_fdata(dtype=np.float32) > 0
    tumor = tum_img.get_fdata(dtype=np.float32) > 0

    if ct.shape != pancreas.shape or ct.shape != tumor.shape:
        raise ValueError(f"Shape mismatch: {case_id}")

    if not np.allclose(ct_img.affine, pan_img.affine, atol=1e-4):
        raise ValueError(f"Pancreas affine mismatch: {case_id}")

    if not np.allclose(ct_img.affine, tum_img.affine, atol=1e-4):
        raise ValueError(f"Tumor affine mismatch: {case_id}")

    finite = np.isfinite(ct)
    values = ct[finite]

    # Approximate body region; this is an intensity threshold,
    # not a clinically validated body segmentation.
    body = finite & (ct > -500)

    row = {
        "case_id": case_id,
        "source": source,
        "total_voxels": int(ct.size),
        "nonfinite_voxels": int((~finite).sum()),

        "pct_below_minus_1024": float(
            100 * np.mean(values < -1024)
        ),
        "pct_below_minus_1500": float(
            100 * np.mean(values < -1500)
        ),
        "pct_below_minus_2000": float(
            100 * np.mean(values < -2000)
        ),

        "body_voxels_threshold_gt_minus500": int(body.sum()),
        "pancreas_voxels": int(pancreas.sum()),
        "tumor_voxels": int(tumor.sum()),

        "body_pct_below_minus_1024": (
            float(100 * np.mean(ct[body] < -1024))
            if body.any() else np.nan
        ),
    }

    row.update(summarize(values, "whole"))
    row.update(summarize(ct[body], "body"))
    row.update(summarize(ct[pancreas], "pancreas"))
    row.update(summarize(ct[tumor], "tumor"))

    records.append(row)

    del ct, pancreas, tumor, finite, body, values

df = pd.DataFrame(records)

output = OUT / "pdac91_intensity_distribution_audit.csv"
df.to_csv(output, index=False)

print("\n========== SOURCE SUMMARY ==========")

columns = [
    "pct_below_minus_1024",
    "pct_below_minus_1500",
    "pct_below_minus_2000",
    "body_pct_below_minus_1024",
    "whole_median",
    "body_median",
    "pancreas_median",
    "tumor_median",
]

for column in columns:
    print(f"\n{column}")
    print(df.groupby("source")[column].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(3))

print("\nCases processed:", len(df))
print("Saved:", output)
