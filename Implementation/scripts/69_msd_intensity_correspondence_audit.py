
from pathlib import Path
import hashlib
import json
from datetime import datetime

import nibabel as nib
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PDAC_VOLUMES = Path(
    r"D:\RESEARCH HONORS\DATASETS\PDAC_91\Volumes"
)

TASK07_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

SCRIPT68_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results\preprocessing"
    r"\script68_msd_nifti_duplicate_verification"
)

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\preprocessing"
    r"\script69_msd_intensity_correspondence_audit"
)

OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_id(filename):
    name = filename.lower()

    if name.endswith(".nii.gz"):
        name = name[:-7]
    elif name.endswith(".nii"):
        name = name[:-4]

    if name.endswith("_0000"):
        name = name[:-5]

    return name.replace("-", "_")


def calculate_statistics(path):
    image = nib.load(str(path))

    # Load scaled voxel values without modifying the source file.
    data = np.asarray(image.dataobj, dtype=np.float64)

    if not np.isfinite(data).all():
        raise ValueError("Non-finite voxel values detected")

    flat = data.reshape(-1)

    percentiles = np.percentile(
        flat,
        [0.1, 1, 5, 50, 95, 99, 99.9]
    )

    affine = np.asarray(image.affine, dtype=float)
    spacing = tuple(float(x) for x in image.header.get_zooms()[:3])

    orientation = "".join(nib.aff2axcodes(affine))

    stats = {
        "shape": str(tuple(image.shape)),
        "spacing_x": spacing[0],
        "spacing_y": spacing[1],
        "spacing_z": spacing[2],
        "orientation": orientation,
        "minimum": float(np.min(flat)),
        "maximum": float(np.max(flat)),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "p001": float(percentiles[0]),
        "p01": float(percentiles[1]),
        "p05": float(percentiles[2]),
        "p50": float(percentiles[3]),
        "p95": float(percentiles[4]),
        "p99": float(percentiles[5]),
        "p999": float(percentiles[6]),
        "voxels_below_minus1024": int(np.count_nonzero(flat < -1024)),
        "fraction_below_minus1024": float(
            np.count_nonzero(flat < -1024) / flat.size
        ),
        "voxels_exact_minus2048": int(
            np.count_nonzero(flat == -2048)
        ),
        "voxels_exact_minus3024": int(
            np.count_nonzero(flat == -3024)
        ),
        "total_voxels": int(flat.size),
    }

    return stats


# ---------------------------------------------------------
# VALIDATE INPUTS
# ---------------------------------------------------------

print("=" * 76)
print("SCRIPT 69 - MSD INTENSITY CORRESPONDENCE AUDIT")
print("=" * 76)

if not PDAC_VOLUMES.exists():
    raise FileNotFoundError(PDAC_VOLUMES)

if not TASK07_ROOT.exists():
    raise FileNotFoundError(TASK07_ROOT)

hash_csv = SCRIPT68_DIR / "script68_hash_comparison.csv"

if not hash_csv.exists():
    raise FileNotFoundError(
        "Script 68 hash comparison CSV not found."
    )

hash_df = pd.read_csv(hash_csv)

if len(hash_df) != 49:
    raise RuntimeError(
        f"Expected 49 Script 68 comparisons; found {len(hash_df)}"
    )

if not hash_df["byte_identical"].astype(bool).all():
    raise RuntimeError(
        "Script 68 contains non-identical files. "
        "Resolve that before proceeding."
    )


# ---------------------------------------------------------
# BUILD FILE MAPS
# ---------------------------------------------------------

pdac_files = {
    normalize_id(p.name): p
    for p in PDAC_VOLUMES.glob("*.nii.gz")
}

task07_files = {}

for folder in ["imagesTr", "imagesTs"]:
    image_dir = TASK07_ROOT / folder

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    for p in image_dir.glob("*.nii.gz"):
        case_id = normalize_id(p.name)

        if case_id in task07_files:
            raise RuntimeError(
                f"Duplicate Task07 ID: {case_id}"
            )

        task07_files[case_id] = p


common_ids = sorted(set(pdac_files) & set(task07_files))

if len(common_ids) != 49:
    raise RuntimeError(
        f"Expected 49 common IDs; found {len(common_ids)}"
    )

print("Common cases:", len(common_ids))
print("Starting volume statistics...\n")


# ---------------------------------------------------------
# CASE-WISE ANALYSIS
# ---------------------------------------------------------

records = []
errors = []

for index, case_id in enumerate(common_ids, 1):

    path_a = pdac_files[case_id]
    path_b = task07_files[case_id]

    try:
        hash_a = sha256_file(path_a)
        hash_b = sha256_file(path_b)

        identical = hash_a == hash_b

        if not identical:
            raise RuntimeError(
                "Hash mismatch detected during Script 69."
            )

        stats_a = calculate_statistics(path_a)
        stats_b = calculate_statistics(path_b)

        record = {
            "case_id": case_id,
            "pdac91_path": str(path_a),
            "task07_path": str(path_b),
            "sha256_identical": identical,
            "pdac91_sha256": hash_a,
            "task07_sha256": hash_b,
        }

        for key, value in stats_a.items():
            record[f"pdac91_{key}"] = value

        for key, value in stats_b.items():
            record[f"task07_{key}"] = value

        record["shape_match"] = (
            stats_a["shape"] == stats_b["shape"]
        )

        record["spacing_match"] = all(
            np.isclose(
                stats_a[f"spacing_{axis}"],
                stats_b[f"spacing_{axis}"],
                rtol=0,
                atol=1e-7
            )
            for axis in ["x", "y", "z"]
        )

        record["orientation_match"] = (
            stats_a["orientation"] == stats_b["orientation"]
        )

        record["intensity_statistics_match"] = all(
            np.isclose(
                stats_a[key],
                stats_b[key],
                rtol=0,
                atol=1e-9
            )
            for key in [
                "minimum", "maximum", "mean", "std",
                "p001", "p01", "p05", "p50",
                "p95", "p99", "p999",
                "fraction_below_minus1024"
            ]
        )

        records.append(record)

        print(
            f"[{index}/{len(common_ids)}] {case_id} "
            f"| Min={stats_a['minimum']:.2f} "
            f"| Max={stats_a['maximum']:.2f} "
            f"| Below -1024={stats_a['fraction_below_minus1024']:.4%} "
            f"| HASH=IDENTICAL"
        )

    except Exception as exc:
        errors.append({
            "case_id": case_id,
            "error": str(exc)
        })

        print(f"[{index}/{len(common_ids)}] {case_id} ERROR: {exc}")


# ---------------------------------------------------------
# EXPORT RESULTS
# ---------------------------------------------------------

result_df = pd.DataFrame(records)

result_df.to_csv(
    OUT / "script69_patient_intensity_comparison.csv",
    index=False
)

pd.DataFrame(errors).to_csv(
    OUT / "script69_processing_errors.csv",
    index=False
)

if len(result_df):
    summary_metrics = {
        "cases_processed": len(result_df),
        "processing_errors": len(errors),
        "hash_identical_cases": int(
            result_df["sha256_identical"].sum()
        ),
        "shape_matches": int(
            result_df["shape_match"].sum()
        ),
        "spacing_matches": int(
            result_df["spacing_match"].sum()
        ),
        "orientation_matches": int(
            result_df["orientation_match"].sum()
        ),
        "intensity_statistics_match": int(
            result_df["intensity_statistics_match"].sum()
        ),
        "cases_with_below_minus1024": int(
            (
                result_df["pdac91_voxels_below_minus1024"] > 0
            ).sum()
        ),
        "cases_with_exact_minus2048": int(
            (
                result_df["pdac91_voxels_exact_minus2048"] > 0
            ).sum()
        ),
        "cases_with_exact_minus3024": int(
            (
                result_df["pdac91_voxels_exact_minus3024"] > 0
            ).sum()
        ),
        "median_fraction_below_minus1024": float(
            result_df[
                "pdac91_fraction_below_minus1024"
            ].median()
        ),
        "maximum_fraction_below_minus1024": float(
            result_df[
                "pdac91_fraction_below_minus1024"
            ].max()
        )
    }
else:
    summary_metrics = {
        "cases_processed": 0,
        "processing_errors": len(errors)
    }


summary = {
    "script": 69,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "summary": summary_metrics,
    "limitations": [
        "Byte-identical copies are not independent observations.",
        "Intensity statistics do not establish HU calibration.",
        "Exact extreme values do not independently prove padding.",
        "No source images or masks were modified.",
        "No clipping, normalization, replacement or exclusion was applied."
    ]
}

with open(
    OUT / "script69_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)


# ---------------------------------------------------------
# FINAL REPORT
# ---------------------------------------------------------

report = [
    "SCRIPT 69 - MSD INTENSITY CORRESPONDENCE AUDIT",
    "=" * 65,
    f"Expected common cases: {len(common_ids)}",
    f"Successfully processed: {len(result_df)}",
    f"Processing errors: {len(errors)}",
    "",
    "CORRESPONDENCE RESULTS",
    "-" * 65,
]

for key, value in summary_metrics.items():
    report.append(f"{key}: {value}")

report += [
    "",
    "INTERPRETATION LIMITATIONS",
    "-" * 65,
    "1. Byte-identical copies are not independent observations.",
    "2. Intensity statistics do not establish HU calibration.",
    "3. Exact extreme values do not independently prove padding.",
    "4. No images or masks were modified.",
    "5. No clipping, normalization, replacement or exclusion was applied."
]

(OUT / "script69_audit_report.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "\n".join(report))
print("\nOutput directory:")
print(OUT)

if len(result_df) == 49 and not errors:
    print("\nSCRIPT 69 COMPLETED - PASS")
else:
    print("\nSCRIPT 69 COMPLETED - REVIEW REQUIRED")

