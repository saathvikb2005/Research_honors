
from pathlib import Path
import hashlib
import pandas as pd
import json
from datetime import datetime

PDAC_VOLUMES = Path(
    r"D:\RESEARCH HONORS\DATASETS\PDAC_91\Volumes"
)

TASK07_ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\preprocessing"
    r"\script68_msd_nifti_duplicate_verification"
)
OUT.mkdir(parents=True, exist_ok=True)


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


print("=" * 72)
print("SCRIPT 68 - CORRECTED MSD NIFTI DUPLICATE VERIFICATION")
print("=" * 72)

if not PDAC_VOLUMES.exists():
    raise FileNotFoundError(PDAC_VOLUMES)

if not TASK07_ROOT.exists():
    raise FileNotFoundError(TASK07_ROOT)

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

print("\nPDAC_91 volume files:", len(pdac_files))
print("Task07 image files:", len(task07_files))

common_ids = sorted(set(pdac_files) & set(task07_files))
pdac_only = sorted(set(pdac_files) - set(task07_files))
task07_only = sorted(set(task07_files) - set(pdac_files))

print("Common IDs:", len(common_ids))
print("PDAC_91-only IDs:", len(pdac_only))
print("Task07-only IDs:", len(task07_only))

records = []

for i, case_id in enumerate(common_ids, 1):
    a = pdac_files[case_id]
    b = task07_files[case_id]

    hash_a = sha256_file(a)
    hash_b = sha256_file(b)

    identical = hash_a == hash_b

    records.append({
        "case_id": case_id,
        "pdac91_file": str(a),
        "task07_file": str(b),
        "pdac91_size": a.stat().st_size,
        "task07_size": b.stat().st_size,
        "pdac91_sha256": hash_a,
        "task07_sha256": hash_b,
        "byte_identical": identical
    })

    print(
        f"[{i}/{len(common_ids)}] {case_id}: "
        f"{'IDENTICAL' if identical else 'DIFFERENT'}"
    )

df = pd.DataFrame(records)

df.to_csv(
    OUT / "script68_hash_comparison.csv",
    index=False
)

pd.DataFrame({"case_id": pdac_only}).to_csv(
    OUT / "script68_pdac91_only_ids.csv",
    index=False
)

pd.DataFrame({"case_id": task07_only}).to_csv(
    OUT / "script68_task07_only_ids.csv",
    index=False
)

identical = (
    int(df["byte_identical"].sum())
    if not df.empty else 0
)
different = len(df) - identical

summary = {
    "script": 68,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "pdac91_volumes": len(pdac_files),
    "task07_image_files": len(task07_files),
    "common_ids": len(common_ids),
    "pdac91_only_ids": len(pdac_only),
    "task07_only_ids": len(task07_only),
    "byte_identical": identical,
    "different_hashes": different,
    "comparison_performed": len(common_ids) > 0,
    "conclusion": (
        "All common files are byte-identical."
        if common_ids and different == 0
        else (
            "Some common files have different hashes."
            if different > 0
            else "No common files found; comparison not performed."
        )
    ),
    "limitations": [
        "Byte identity does not establish original DICOM provenance.",
        "Different hashes do not necessarily mean different image content.",
        "No images or masks were modified."
    ]
}

with open(
    OUT / "script68_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

report = f"""
SCRIPT 68 - CORRECTED MSD NIFTI DUPLICATE VERIFICATION
======================================================

PDAC_91 volumes: {len(pdac_files)}
Task07 image files: {len(task07_files)}
Common IDs: {len(common_ids)}

PDAC_91-only IDs: {len(pdac_only)}
Task07-only IDs: {len(task07_only)}

Byte-identical files: {identical}
Different hashes: {different}

Comparison performed: {len(common_ids) > 0}

Conclusion:
{summary["conclusion"]}

No images or masks modified.
"""

(OUT / "script68_audit_report.txt").write_text(
    report, encoding="utf-8"
)

print("\n" + report)
print("Output directory:", OUT)
print("SCRIPT 68 COMPLETED")
