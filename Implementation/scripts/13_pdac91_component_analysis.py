
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

PANCREAS_DIR = BASE / "Pancreas_Masks"
TUMOR_DIR = BASE / "Tumor_Masks"

REPORT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\multislice_audit\pdac91_component_analysis.csv"
)

FLAGGED = [
    "C3L_01703", "C3L_02890", "C3L_03350",
    "C3N_00198", "C3N_00303", "C3N_01165",
    "pancreas_033", "pancreas_053", "pancreas_162",
    "pancreas_164", "pancreas_185", "pancreas_257",
    "pancreas_272", "pancreas_306"
]


def normalize(filename):
    name = filename[:-7]

    for suffix in ("_pancreas", "_tumor"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]

    return name.replace("-", "_")


def component_sizes(mask):
    structure = np.ones((3, 3, 3), dtype=np.uint8)

    labels, count = ndimage.label(
        mask,
        structure=structure
    )

    sizes = np.bincount(labels.ravel())[1:]
    sizes = sorted(sizes.tolist(), reverse=True)

    total = int(mask.sum())

    return count, sizes, total


def inventory(folder):
    return {
        normalize(p.name): p
        for p in folder.glob("*.nii.gz")
    }


pancreas_files = inventory(PANCREAS_DIR)
tumor_files = inventory(TUMOR_DIR)

records = []

for case in FLAGGED:

    p_img = nib.load(str(pancreas_files[case]))
    t_img = nib.load(str(tumor_files[case]))

    p_mask = np.asarray(p_img.dataobj) > 0
    t_mask = np.asarray(t_img.dataobj) > 0

    p_count, p_sizes, p_total = component_sizes(p_mask)
    t_count, t_sizes, t_total = component_sizes(t_mask)

    overlap = int(np.count_nonzero(p_mask & t_mask))

    records.append({
        "case_id": case,
        "pancreas_components": p_count,
        "pancreas_largest_component": p_sizes[0] if p_sizes else 0,
        "pancreas_second_component": p_sizes[1] if len(p_sizes) > 1 else 0,
        "pancreas_component_sizes": str(p_sizes),
        "pancreas_total_voxels": p_total,
        "tumor_components": t_count,
        "tumor_component_sizes": str(t_sizes),
        "tumor_total_voxels": t_total,
        "tumor_inside_pancreas_fraction": (
            overlap / t_total if t_total else np.nan
        )
    })

df = pd.DataFrame(records)
df.to_csv(REPORT, index=False)

print("\nCOMPONENT ANALYSIS")
print(df.to_string(index=False))
print("\nSaved:", REPORT)
