
from pathlib import Path
import re
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PDAC_BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

METADATA_FILE = PDAC_BASE / "Metadata.xlsx"

TASK07_BASE = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-2 drive"
    r"\Task07_Pancreas\Task07_Pancreas"
)

TRAIN_DIR = TASK07_BASE / "imagesTr"
TEST_DIR = TASK07_BASE / "imagesTs"

OUT_DIR = Path(
    r"D:\RESEARCH HONORS\Implementation\results"
    r"\pdac91_audit\provenance_leakage_audit"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def normalize(value):
    value = str(value).strip().lower()
    value = re.sub(r"\.nii(\.gz)?$", "", value)
    value = value.replace("-", "_")
    return value


def get_case_ids(folder):
    if not folder.exists():
        raise FileNotFoundError(
            f"Directory not found: {folder}"
        )

    files = (
        list(folder.glob("*.nii.gz"))
        + list(folder.glob("*.nii"))
    )

    return {
        normalize(f.name)
        for f in files
    }


def find_column(df, expected):
    for col in df.columns:
        if str(col).strip().lower() == expected.lower():
            return col

    raise ValueError(
        f"Column '{expected}' not found. "
        f"Available columns: {list(df.columns)}"
    )


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Starting Script 25")
print("-" * 60)

metadata = pd.read_excel(METADATA_FILE)

case_col = find_column(metadata, "Case")
source_col = find_column(metadata, "Source")

metadata["normalized_case"] = (
    metadata[case_col].apply(normalize)
)

metadata["normalized_source"] = (
    metadata[source_col]
    .astype(str)
    .str.strip()
    .str.upper()
)

train_ids = get_case_ids(TRAIN_DIR)
test_ids = get_case_ids(TEST_DIR)

print("PDAC metadata records:", len(metadata))
print("Task07 training images:", len(train_ids))
print("Task07 test images:", len(test_ids))


# --------------------------------------------------
# DUPLICATE IDENTIFIER CHECK
# --------------------------------------------------

duplicate_cases = metadata[
    metadata["normalized_case"].duplicated(keep=False)
]

print("\nDuplicate PDAC case identifiers:",
      len(duplicate_cases))


# --------------------------------------------------
# CASE-LEVEL PROVENANCE AUDIT
# --------------------------------------------------

records = []

for _, row in metadata.iterrows():

    case_id = row["normalized_case"]
    source = row["normalized_source"]

    in_train = case_id in train_ids
    in_test = case_id in test_ids

    if in_train and in_test:
        match = "BOTH_TRAIN_AND_TEST"
    elif in_train:
        match = "TASK07_TRAIN"
    elif in_test:
        match = "TASK07_TEST"
    else:
        match = "NO_DIRECT_ID_MATCH"

    records.append({
        "case_id": case_id,
        "source": source,
        "task07_train_match": in_train,
        "task07_test_match": in_test,
        "task07_match_status": match
    })

report = pd.DataFrame(records)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

msd = report[
    report["source"].str.contains("MSD", na=False)
]

tcia = report[
    report["source"].str.contains(
        "TCIA|CPTAC", regex=True, na=False
    )
]

print("\nSOURCE DISTRIBUTION")
print("MSD records:", len(msd))
print("TCIA/CPTAC records:", len(tcia))

print("\nTASK07 MATCH SUMMARY")
print(report["task07_match_status"].value_counts())

print("\nMSD MATCH SUMMARY")
print(msd["task07_match_status"].value_counts())

print("\nTCIA/CPTAC MATCH SUMMARY")
print(tcia["task07_match_status"].value_counts())


# --------------------------------------------------
# EXPECTED OVERLAP REVIEW
# --------------------------------------------------

msd_test = msd[
    msd["task07_match_status"] == "TASK07_TEST"
]

msd_train = msd[
    msd["task07_match_status"] == "TASK07_TRAIN"
]

print("\nOVERLAP CHECK")
print("MSD cases matching Task07 test:",
      len(msd_test))
print("MSD cases matching Task07 train:",
      len(msd_train))

print("\nPotential leakage warning:")
if len(msd_train) > 0:
    print(
        "WARNING: PDAC cases overlap Task07 training data."
    )
else:
    print(
        "No direct identifier overlap with Task07 training "
        "was found."
    )

if len(msd_test) > 0:
    print(
        "IMPORTANT: These Task07 test cases must not also "
        "be treated as independent external test cases "
        "if the same patients are used for model training."
    )


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

report_path = (
    OUT_DIR / "pdac91_case_provenance_report.csv"
)

summary_path = (
    OUT_DIR / "pdac91_provenance_summary.txt"
)

report.to_csv(report_path, index=False)

with open(summary_path, "w", encoding="utf-8") as f:
    f.write("PDAC 91 CASE PROVENANCE AUDIT\n")
    f.write("=" * 45 + "\n")
    f.write(f"Total metadata records: {len(metadata)}\n")
    f.write(f"Duplicate identifiers: {len(duplicate_cases)}\n")
    f.write(f"MSD records: {len(msd)}\n")
    f.write(f"TCIA/CPTAC records: {len(tcia)}\n")
    f.write(
        f"MSD matching Task07 test: {len(msd_test)}\n"
    )
    f.write(
        f"MSD matching Task07 train: {len(msd_train)}\n"
    )
    f.write("\nMatch status:\n")
    f.write(
        report["task07_match_status"]
        .value_counts()
        .to_string()
    )

print("\nReports saved:")
print(report_path)
print(summary_path)

print("\nScript 25 completed.")

