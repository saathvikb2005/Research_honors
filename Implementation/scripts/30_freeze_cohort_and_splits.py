
from pathlib import Path
import pandas as pd
import numpy as np
import pydicom

from sklearn.model_selection import StratifiedKFold


# ============================================================
# 0. CONFIGURATION
# ============================================================

BASE = Path(r"D:\RESEARCH HONORS")

PDAC_ROOT = BASE / "DATASETS" / "PDAC_91"

PDAC_METADATA = PDAC_ROOT / "Metadata.xlsx"
PDAC_VOLUMES = PDAC_ROOT / "Volumes"
PDAC_PANCREAS_MASKS = PDAC_ROOT / "Pancreas_Masks"
PDAC_TUMOR_MASKS = PDAC_ROOT / "Tumor_Masks"

TCIA_ROOT = BASE / "DATASETS" / "DATASET-1 website"
TCIA_DICOM_ROOT = TCIA_ROOT / "pancreas_ct"
TCIA_METADATA = TCIA_ROOT / "metadata" / "metadata.csv"

OUTPUT = BASE / "Implementation" / "results" / "cohort_phase"
OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5


# ============================================================
# 1. VALIDATE INPUT DIRECTORIES
# ============================================================

print("\n========================================")
print("SCRIPT 30: COHORT FREEZING")
print("========================================")

required_paths = [
    PDAC_METADATA,
    PDAC_VOLUMES,
    PDAC_PANCREAS_MASKS,
    PDAC_TUMOR_MASKS,
    TCIA_DICOM_ROOT,
    TCIA_METADATA
]

for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(
            f"Required dataset path not found:\n{path}"
        )

print("\n[PASS] All required dataset paths exist.")


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_id(value):
    """Normalize an identifier without changing its meaning."""

    if pd.isna(value):
        return ""

    value = str(value).strip()

    # Handle numeric IDs accidentally read as floating-point text.
    if value.endswith(".0"):
        value = value[:-2]

    return value


def normalize_filename(value):
    """Normalize filename punctuation for matching."""

    return value.lower().replace("_", "-")


def find_nii(folder, case_id, suffix=""):
    """
    Find a NIfTI file using the case ID and optional mask suffix.

    Example:
    CT:       C3L_00395.nii.gz
    Pancreas: C3L-00395_pancreas.nii.gz
    Tumor:    C3L-00395_tumor.nii.gz
    """

    normalized_id = case_id.replace("_", "-").lower()

    candidates = [
        folder / f"{case_id}{suffix}.nii.gz",
        folder / f"{case_id}{suffix}.nii",
        folder / f"{normalized_id}{suffix}.nii.gz",
        folder / f"{normalized_id}{suffix}.nii"
    ]

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    # Fallback: compare normalized complete filenames.
    expected_names = {
        f"{normalized_id}{suffix.lower()}.nii.gz",
        f"{normalized_id}{suffix.lower()}.nii"
    }

    for path in folder.iterdir():

        if not path.is_file():
            continue

        if normalize_filename(path.name) in expected_names:
            return str(path)

    return ""


def classify_pdac_source(value):
    """Classify the PDAC-91 source."""

    text = str(value).strip().lower()

    if "msd" in text:
        return "MSD"

    if "cptac" in text or "tcia" in text:
        return "CPTAC-PDA"

    raise ValueError(
        f"Unrecognized PDAC source value: {value}"
    )


# ============================================================
# 3. LOAD PDAC-91 COHORT
# ============================================================

print("\n[1/5] Loading PDAC-91 metadata...")

pdac_df = pd.read_excel(PDAC_METADATA)

required_columns = {"Case", "Source"}

missing_columns = required_columns - set(pdac_df.columns)

if missing_columns:
    raise ValueError(
        f"Missing metadata columns: {missing_columns}"
    )

if len(pdac_df) != 91:
    raise ValueError(
        f"Expected 91 records, found {len(pdac_df)}"
    )

pdac_df["Case"] = pdac_df["Case"].map(normalize_id)

if pdac_df["Case"].eq("").any():
    raise ValueError("Empty case identifiers found.")

if pdac_df["Case"].duplicated().any():
    raise ValueError("Duplicate PDAC case identifiers found.")


pdac_records = []
pdac_errors = []

for _, row in pdac_df.iterrows():

    case_id = row["Case"]

    source = classify_pdac_source(row["Source"])

    # CT volume
    volume = find_nii(
        PDAC_VOLUMES,
        case_id
    )

    # Pancreas mask
    pancreas_mask = find_nii(
        PDAC_PANCREAS_MASKS,
        case_id,
        "_pancreas"
    )

    # Tumor mask
    tumor_mask = find_nii(
        PDAC_TUMOR_MASKS,
        case_id,
        "_tumor"
    )

    missing_files = []

    if not volume:
        missing_files.append("CT volume")

    if not pancreas_mask:
        missing_files.append("Pancreas mask")

    if not tumor_mask:
        missing_files.append("Tumor mask")

    if missing_files:

        pdac_errors.append({
            "case_id": case_id,
            "missing_files": ", ".join(missing_files)
        })

        continue

    pdac_records.append({

        "case_uid": f"PDAC91:{case_id}",

        "patient_id": case_id,

        "cohort": source,

        "label": 1,

        "label_description": "PDAC-positive segmentation cohort",

        "evidence_basis": (
            "PDAC-91 resource description and tumor segmentation; "
            "diagnostic wording subject to source documentation"
        ),

        "ct_path": volume,

        "pancreas_mask_path": pancreas_mask,

        "tumor_mask_path": tumor_mask,

        "dicom_directory": "",

        "dicom_file_count": 0,

        "dicom_files": ""

    })


if pdac_errors:

    error_df = pd.DataFrame(pdac_errors)

    error_path = OUTPUT / "pdac_file_matching_errors.csv"

    error_df.to_csv(error_path, index=False)

    raise FileNotFoundError(
        f"{len(pdac_errors)} PDAC cases have missing files.\n"
        f"See: {error_path}"
    )


print(f"PDAC cases mapped: {len(pdac_records)}")

print(
    pd.Series(
        [r["cohort"] for r in pdac_records]
    ).value_counts()
)


if len(pdac_records) != 91:
    raise ValueError(
        "All 91 PDAC records were not successfully mapped."
    )

print("[PASS] All 91 CT volumes and masks matched.")


# ============================================================
# 4. LOAD TCIA CONTROL COHORT
# ============================================================

print("\n[2/5] Loading TCIA metadata...")

tcia_df = pd.read_csv(
    TCIA_METADATA,
    dtype=str
)

if "PatientID" not in tcia_df.columns:
    raise ValueError(
        "PatientID column missing from TCIA metadata."
    )

tcia_df["PatientID"] = (
    tcia_df["PatientID"].map(normalize_id)
)

tcia_df = tcia_df[
    tcia_df["PatientID"] != ""
].copy()

tcia_ids = sorted(
    tcia_df["PatientID"].unique().tolist()
)

if len(tcia_ids) != 80:
    raise ValueError(
        f"Expected 80 unique TCIA patients; found {len(tcia_ids)}"
    )

if len(tcia_df) != 80:
    raise ValueError(
        f"Expected 80 metadata records; found {len(tcia_df)}"
    )

print(f"TCIA metadata records: {len(tcia_df)}")
print(f"Unique TCIA patients: {len(tcia_ids)}")


# ============================================================
# 5. MAP DICOM FILES TO PATIENT IDs
# ============================================================

print("\n[3/5] Mapping TCIA DICOM files...")

patient_files = {
    patient_id: []
    for patient_id in tcia_ids
}

dicom_count = 0
unmatched_dicom = 0
read_errors = 0

all_files = [
    path
    for path in TCIA_DICOM_ROOT.rglob("*")
    if path.is_file()
    and not path.name.startswith("._")
]

print(f"Files to inspect: {len(all_files)}")

for index, path in enumerate(all_files, start=1):

    try:

        ds = pydicom.dcmread(
            str(path),
            stop_before_pixels=True,
            force=True
        )

        patient_id = normalize_id(
            getattr(ds, "PatientID", "")
        )

        if patient_id in patient_files:

            patient_files[patient_id].append(
                str(path)
            )

            dicom_count += 1

        elif patient_id:

            unmatched_dicom += 1

    except Exception:

        read_errors += 1

    if index % 2000 == 0:

        print(
            f"Processed {index}/{len(all_files)} files..."
        )


print(f"\nMapped DICOM files: {dicom_count}")
print(f"Unmatched DICOM files: {unmatched_dicom}")
print(f"Unreadable/non-DICOM files: {read_errors}")


# Check that all 80 patients have DICOM files.

missing_patients = [
    patient_id
    for patient_id, files in patient_files.items()
    if len(files) == 0
]

if missing_patients:

    raise RuntimeError(
        "DICOM files missing for these patients:\n"
        + "\n".join(missing_patients)
    )


# ============================================================
# 6. BUILD TCIA CONTROL RECORDS
# ============================================================

control_records = []

for patient_id in tcia_ids:

    files = sorted(patient_files[patient_id])

    control_records.append({

        "case_uid": f"TCIA-PANCREAS-CT:{patient_id}",

        "patient_id": patient_id,

        "cohort": "TCIA-Pancreas-CT",

        "label": 0,

        "label_description": "Non-cancer control",

        "evidence_basis": (
            "TCIA Pancreas-CT collection inclusion criteria; "
            "not claimed as pathology-confirmed negative"
        ),

        "ct_path": "",

        "pancreas_mask_path": "",

        "tumor_mask_path": "",

        "dicom_directory": str(
            Path(files[0]).parent
        ),

        "dicom_file_count": len(files),

        "dicom_files": ";".join(files)

    })


print(
    f"TCIA control patients mapped: {len(control_records)}"
)

if len(control_records) != 80:
    raise ValueError(
        "Expected exactly 80 TCIA control records."
    )

print("[PASS] All 80 TCIA patients mapped.")


# ============================================================
# 7. COMBINE COHORTS
# ============================================================

print("\n[4/5] Creating combined cohort manifest...")

manifest = pd.DataFrame(
    pdac_records + control_records
)

if len(manifest) != 171:
    raise ValueError(
        f"Expected 171 cases; found {len(manifest)}"
    )

if manifest["case_uid"].duplicated().any():
    raise ValueError(
        "Duplicate case_uid values detected."
    )


expected_counts = {
    "CPTAC-PDA": 42,
    "MSD": 49,
    "TCIA-Pancreas-CT": 80
}

actual_counts = (
    manifest["cohort"]
    .value_counts()
    .to_dict()
)

for cohort, expected in expected_counts.items():

    actual = actual_counts.get(cohort, 0)

    if actual != expected:

        raise ValueError(
            f"{cohort}: expected {expected}, found {actual}"
        )


# Verify binary labels.

if not set(manifest["label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected label values.")

manifest_path = (
    OUTPUT / "combined_cohort_manifest.csv"
)

manifest.to_csv(
    manifest_path,
    index=False
)

print("\nCombined cohort summary:")

print(
    manifest.groupby(
        ["cohort", "label"]
    ).size()
)

print(f"\nManifest saved: {manifest_path}")


# ============================================================
# 8. CREATE PRIMARY COHORT
# ============================================================

print("\n[5/5] Creating five-fold assignments...")

primary = manifest[
    manifest["cohort"].isin([
        "CPTAC-PDA",
        "TCIA-Pancreas-CT"
    ])
].copy()

if len(primary) != 122:
    raise ValueError(
        f"Expected 122 primary cases; found {len(primary)}"
    )

if primary["case_uid"].duplicated().any():
    raise ValueError(
        "Duplicate primary case identifiers detected."
    )

if primary["label"].value_counts().to_dict() != {
    1: 42,
    0: 80
}:
    raise ValueError(
        "Primary cohort label distribution is incorrect."
    )


# ============================================================
# 9. PATIENT-LEVEL STRATIFIED FIVE-FOLD SPLITTING
# ============================================================

X = np.zeros((len(primary), 1))

y = primary["label"].to_numpy()

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

assignments = []

for fold, (train_idx, test_idx) in enumerate(
    skf.split(X, y),
    start=1
):

    fold_data = primary.copy()

    fold_data["fold"] = fold

    fold_data["role"] = "train"

    fold_data.iloc[
        test_idx,
        fold_data.columns.get_loc("role")
    ] = "test"

    assignments.append(fold_data)


fold_df = pd.concat(
    assignments,
    ignore_index=True
)


# Verify each case is test exactly once.

test_counts = (
    fold_df[
        fold_df["role"] == "test"
    ]
    .groupby("case_uid")
    .size()
)

if len(test_counts) != 122:
    raise RuntimeError(
        "Not all primary cases appear in test partitions."
    )

if not (test_counts == 1).all():
    raise RuntimeError(
        "A patient appears in multiple test folds "
        "or is missing from a test fold."
    )


fold_path = (
    OUTPUT / "primary_5fold_assignments.csv"
)

fold_df.to_csv(
    fold_path,
    index=False
)


# ============================================================
# 10. SAVE SUMMARY FILES
# ============================================================

summary = (
    manifest.groupby(
        ["cohort", "label"]
    )
    .size()
    .reset_index(name="case_count")
)

summary_path = (
    OUTPUT / "cohort_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


# Separate MSD positive-only cohort.

msd_external = manifest[
    manifest["cohort"] == "MSD"
].copy()

msd_path = (
    OUTPUT / "msd_positive_only_cohort.csv"
)

msd_external.to_csv(
    msd_path,
    index=False
)


# ============================================================
# 11. FOLD DISTRIBUTION REPORT
# ============================================================

print("\n----------------------------------------")
print("TEST FOLD DISTRIBUTION")
print("----------------------------------------")

test_distribution = (
    fold_df[
        fold_df["role"] == "test"
    ]
    .groupby(
        ["fold", "cohort", "label"]
    )
    .size()
    .unstack(
        ["cohort", "label"],
        fill_value=0
    )
)

print(test_distribution)


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n========================================")
print("COHORT PHASE COMPLETED")
print("========================================")

print(f"Total inventory: {len(manifest)}")

print(f"Primary binary cohort: {len(primary)}")

print(
    "CPTAC-PDA positive cases:",
    (primary["label"] == 1).sum()
)

print(
    "TCIA control cases:",
    (primary["label"] == 0).sum()
)

print(
    "Separate MSD positive cases:",
    len(msd_external)
)

print("\nOutput directory:")
print(OUTPUT)

print("\nGenerated files:")

for path in [
    manifest_path,
    fold_path,
    summary_path,
    msd_path
]:

    print(f"[CREATED] {path}")

print("\nAll cohort inventory checks passed.")
