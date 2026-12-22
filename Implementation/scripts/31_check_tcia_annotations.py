
# from pathlib import Path
# import pandas as pd

# ROOT = Path(r"D:\RESEARCH HONORS\DATASETS")

# extensions = {
#     ".nii", ".nii.gz", ".nrrd", ".mha",
#     ".mhd", ".seg", ".dcm", ".zip",
#     ".json", ".csv", ".xml"
# }

# keywords = (
#     "annotation", "mask", "label",
#     "segmentation", "pancreas"
# )

# results = []

# print("Searching dataset directories...")

# for path in ROOT.rglob("*"):

#     if not path.is_file():
#         continue

#     name = path.name.lower()
#     full_path = str(path).lower()

#     is_annotation_name = any(
#         word in name for word in keywords
#     )

#     is_annotation_extension = (
#         path.name.lower().endswith(".nii.gz")
#         or path.suffix.lower() in extensions
#     )

#     if is_annotation_name or (
#         is_annotation_extension
#         and path.suffix.lower() != ".dcm"
#         and "pancreas_ct" not in full_path
#     ):
#         results.append({
#             "filename": path.name,
#             "extension": (
#                 ".nii.gz"
#                 if name.endswith(".nii.gz")
#                 else path.suffix.lower()
#             ),
#             "size_MB": round(
#                 path.stat().st_size / (1024 ** 2), 3
#             ),
#             "path": str(path)
#         })

# df = pd.DataFrame(results)

# output = (
#     ROOT.parent
#     / "Implementation"
#     / "results"
#     / "cohort_phase"
#     / "annotation_search_report.csv"
# )

# output.parent.mkdir(parents=True, exist_ok=True)

# df.to_csv(output, index=False)

# print("\n========== ANNOTATION SEARCH ==========")
# print("Matching files:", len(df))

# if len(df):
#     print(df.to_string(index=False))
# else:
#     print("No matching annotation files found.")

# print("\nReport:", output)


from pathlib import Path
import pandas as pd

ROOT = Path(
    r"D:\RESEARCH HONORS\DATASETS\DATASET-1 website\pancreas_ct"
)

results = []

for path in ROOT.rglob("*"):
    if not path.is_file():
        continue

    if path.name.startswith("._"):
        continue

    if path.suffix.lower() == ".dcm":
        continue

    results.append({
        "filename": path.name,
        "extension": path.suffix.lower(),
        "size_MB": round(path.stat().st_size / (1024 ** 2), 3),
        "path": str(path)
    })

df = pd.DataFrame(results)

print("\n========== TCIA-ONLY FILE AUDIT ==========")
print("Non-DICOM files:", len(df))

if not df.empty:
    print(df.to_string(index=False))
else:
    print("No non-DICOM files found inside the TCIA folder.")

output = ROOT.parent / "tcia_non_dicom_files.csv"
df.to_csv(output, index=False)

print("\nReport saved:", output)
