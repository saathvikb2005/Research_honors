
from pathlib import Path
import csv

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")
BASE = ROOT / "results" / "model_development"

KEYWORDS = [
    "oof", "calibration", "dropout", "uncertainty",
    "selective", "external", "msd", "attention",
    "comparison", "paired", "bootstrap", "mcnemar",
    "error", "anatomical", "stability", "evidence",
    "prediction", "metric", "summary", "validation"
]

EXTENSIONS = {".csv", ".json", ".md", ".txt", ".xlsx"}

if not BASE.exists():
    raise FileNotFoundError(f"Directory not found: {BASE}")

matches = []

for path in BASE.rglob("*"):
    if not path.is_file():
        continue

    name = path.name.lower()

    if path.suffix.lower() in EXTENSIONS and any(
        keyword in name for keyword in KEYWORDS
    ):
        matches.append({
            "relative_path": str(path.relative_to(BASE)),
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
        })

matches.sort(key=lambda x: x["relative_path"].lower())

OUT = BASE / "step19h_b_evidence_location"
OUT.mkdir(parents=True, exist_ok=True)

csv_path = OUT / "located_evidence_files.csv"

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["relative_path", "extension", "size_bytes"]
    )
    writer.writeheader()
    writer.writerows(matches)

print("=" * 75)
print("STEP 19H-B — LOCATE MODEL COMPARISON EVIDENCE")
print("=" * 75)
print(f"Search root: {BASE}")
print(f"Matching files: {len(matches)}")
print()

for i, item in enumerate(matches, start=1):
    print(f"{i:03d}. [{item['extension']}] {item['relative_path']}")

print()
print(f"Inventory saved: {csv_path}")
print("Read-only scan. No original files were modified.")
