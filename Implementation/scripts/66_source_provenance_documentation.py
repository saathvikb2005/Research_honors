from pathlib import Path
import json
import pandas as pd
from datetime import datetime

BASE = Path(r"D:\RESEARCH HONORS\Implementation")

METADATA_PATH = (
    BASE / "results" / "preprocessing" /
    "script65_metadata_patient_provenance_reconciliation" /
    "script65_metadata_snapshot.csv"
)

MANIFEST_PATH = (
    BASE / "results" / "cohort_phase" /
    "script53_corrected" / "preprocessing_manifest.csv"
)

OUT = (
    BASE / "results" / "preprocessing" /
    "script66_source_provenance_documentation"
)
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("SCRIPT 66 - SOURCE PROVENANCE DOCUMENTATION")
print("=" * 76)

metadata = pd.read_csv(METADATA_PATH, dtype=str)
manifest = pd.read_csv(MANIFEST_PATH, dtype=str)

metadata["Case"] = metadata["Case"].str.strip()
metadata["Source"] = metadata["Source"].str.strip().str.upper()
manifest["patient_id"] = manifest["patient_id"].str.strip()

joined = metadata.merge(
    manifest,
    left_on="Case",
    right_on="patient_id",
    how="left",
    validate="one_to_one",
    indicator=True
)

matched = joined[joined["_merge"] == "both"].copy()

if len(matched) != 91:
    raise RuntimeError(
        f"Expected 91 matched records, found {len(matched)}"
    )

if joined["_merge"].ne("both").any():
    raise RuntimeError("Some metadata records did not match the manifest.")

source_mapping = (
    matched.groupby(["Source", "cohort", "label", "split_group"])
    .size()
    .reset_index(name="patient_count")
)

expected = {
    ("TCIA", "CPTAC-PDA", "1", "PRIMARY_5FOLD"): 42,
    ("MSD", "MSD", "1", "EXTERNAL_POSITIVE_ONLY"): 49,
}

actual = {
    (r.Source, r.cohort, r.label, r.split_group): int(r.patient_count)
    for r in source_mapping.itertuples(index=False)
}

if actual != expected:
    raise RuntimeError(
        "Source-to-cohort mapping differs from expected values.\n"
        f"Expected: {expected}\nActual: {actual}"
    )

source_mapping.to_csv(
    OUT / "script66_source_cohort_mapping.csv",
    index=False
)

matched[
    ["Case", "Source", "cohort", "label", "split_group", "ct_path"]
].to_csv(
    OUT / "script66_patient_source_reconciliation.csv",
    index=False
)

documentation = {
    "audit": "Script 66 - Source Provenance Documentation",
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "metadata_records": int(len(metadata)),
    "manifest_records": int(len(manifest)),
    "matched_records": int(len(matched)),
    "unmatched_records": int(joined["_merge"].ne("both").sum()),
    "source_mapping": [
        {
            "metadata_source": "TCIA",
            "manifest_cohort": "CPTAC-PDA",
            "patients": 42,
            "role": "Primary positive cohort",
            "label": 1
        },
        {
            "metadata_source": "MSD",
            "manifest_cohort": "MSD",
            "patients": 49,
            "role": "External positive-only cohort",
            "label": 1
        }
    ],
    "published_resource": {
        "title": "Pancreas cancer segmentation on portal-venous phase CTs",
        "doi": "10.5281/zenodo.5510649",
        "resource_url": "https://zenodo.org/records/5510650",
        "publication": "Suman et al., 2021",
        "description": (
            "42 selected cases from TCIA CPTAC-PDA and "
            "49 selected cases from the MSD testing subset."
        )
    },
    "limitations": [
        "Source labels establish dataset-level correspondence, "
        "not original DICOM-to-NIfTI conversion provenance.",
        "No pixel-level comparison with original DICOM images was performed.",
        "The 80 TCIA-Pancreas-CT controls are separate from the "
        "42 TCIA CPTAC-PDA positive cases.",
        "The primary cohort has collection-label confounding."
    ],
    "images_modified": False,
    "masks_modified": False,
    "patients_excluded": False
}

with open(
    OUT / "script66_provenance_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(documentation, f, indent=4)

report = f"""
SCRIPT 66 - SOURCE PROVENANCE DOCUMENTATION
===========================================

Metadata records: {len(metadata)}
Manifest records: {len(manifest)}
Matched records: {len(matched)}
Unmatched records: {joined["_merge"].ne("both").sum()}

SOURCE MAPPING
--------------

TCIA -> CPTAC-PDA
Patients: 42
Role: Primary positive cohort

MSD -> MSD
Patients: 49
Role: External positive-only cohort

DOCUMENTATION
-------------

Resource: Pancreas cancer segmentation on portal-venous phase CTs
DOI: 10.5281/zenodo.5510649
Publication: Suman et al., 2021

The resource description identifies 42 selected cases from
TCIA CPTAC-PDA and 49 selected cases from the MSD testing subset.

IMPORTANT LIMITATIONS
---------------------

1. Dataset correspondence does not establish DICOM-to-NIfTI
   conversion provenance.
2. No original DICOM-to-NIfTI pixel comparison was performed.
3. The 80 TCIA-Pancreas-CT controls are a separate collection.
4. The primary cohort has collection-label confounding.

Images modified: No
Masks modified: No
Patients excluded: No

STATUS: PASS
"""

(OUT / "script66_audit_report.txt").write_text(
    report, encoding="utf-8"
)

print(report)
print("Output directory:")
print(OUT)
print("=" * 76)
print("SCRIPT 66 COMPLETED")