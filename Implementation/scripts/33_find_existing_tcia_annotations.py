
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import csv

ROOT = Path(r"D:\RESEARCH HONORS\DATASETS")

# Formats commonly used for medical-image annotations
ANNOTATION_EXTENSIONS = {
    ".nii", ".gz", ".mha", ".mhd", ".nrrd",
    ".dcm", ".xml", ".json", ".seg"
}

KEYWORDS = (
    "pancreas", "annotation", "segmentation",
    "label", "mask", "tcia"
)

print("\n========== COMPLETE ANNOTATION DISCOVERY ==========")
print("Dataset root:", ROOT)

if not ROOT.exists():
    raise FileNotFoundError(ROOT)

files_found = []
archives_found = []
archive_entries = []

for path in ROOT.rglob("*"):

    if not path.is_file():
        continue

    if path.name.startswith("._"):
        continue

    suffix = path.suffix.lower()
    lower_name = path.name.lower()
    lower_path = str(path).lower()

    # Find relevant standalone files
    if (
        suffix in ANNOTATION_EXTENSIONS
        or any(word in lower_name for word in KEYWORDS)
    ):
        files_found.append(path)

    # Inspect ZIP archives without extracting
    if suffix == ".zip":
        archives_found.append(path)

        try:
            with ZipFile(path, "r") as archive:
                for item in archive.infolist():

                    if item.is_dir():
                        continue

                    entry_name = item.filename.lower()

                    if (
                        any(word in entry_name for word in KEYWORDS)
                        or Path(entry_name).suffix.lower()
                        in ANNOTATION_EXTENSIONS
                    ):
                        archive_entries.append({
                            "archive": str(path),
                            "entry": item.filename,
                            "size_KB": round(
                                item.file_size / 1024, 2
                            )
                        })

        except BadZipFile:
            print("\nWARNING: Invalid ZIP:", path)

print("\n========== 1. RELEVANT STANDALONE FILES ==========")
print("Total:", len(files_found))

for path in files_found:
    print(path)

print("\n========== 2. ZIP ARCHIVES ==========")
print("Total ZIP archives:", len(archives_found))

for path in archives_found:
    print(path)

print("\n========== 3. RELEVANT FILES INSIDE ARCHIVES ==========")
print("Total matching entries:", len(archive_entries))

for item in archive_entries:
    print(
        "\nArchive:", item["archive"],
        "\nEntry:", item["entry"],
        "\nSize:", item["size_KB"], "KB"
    )

print("\n========== 4. TCIA-SPECIFIC CANDIDATES ==========")

tcia_candidates = []

for path in files_found:
    p = str(path).lower()

    # Exclude known PDAC_91 and Task07 resources
    if "pdac_91" in p or "task07" in p:
        continue

    if "dataset-1 website" in p or "pancreas_ct" in p:
        tcia_candidates.append(path)

for item in archive_entries:
    p = item["archive"].lower()

    if "pdac_91" in p or "task07" in p:
        continue

    if "dataset-1 website" in p or "pancreas_ct" in p:
        tcia_candidates.append(item)

print("TCIA-related candidates:", len(tcia_candidates))

for item in tcia_candidates:
    print(item)

print("\n========== 5. REPORT ==========")

report = ROOT / "annotation_discovery_report.csv"

with open(report, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Type", "Location", "Details"])

    for path in files_found:
        writer.writerow([
            "Standalone file", str(path), ""
        ])

    for item in archive_entries:
        writer.writerow([
            "Archive entry",
            item["archive"],
            item["entry"]
        ])

print("Report saved:", report)

print("\n========== AUDIT COMPLETE ==========")
print("No files were extracted, moved, deleted, or modified.")
