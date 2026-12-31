
from pathlib import Path
import math
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# STEP22R-B3A: VISUAL REVIEW CONTACT SHEETS
# Read-only. Does not modify source data or preprocessing.
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

B2_DIR = (
    ROOT / "results" / "model_development" /
    "step22r_b2_full_cohort_source_output_reproducibility_audit"
)

CSV_PATH = B2_DIR / "step22r_b2_patient_results.csv"

OUT_DIR = (
    ROOT / "results" / "model_development" /
    "step22r_b3a_visual_review"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGES_PER_SHEET = 16
GRID_COLS = 4
GRID_ROWS = 4

CELL_W = 360
CELL_H = 300
IMAGE_W = 340
IMAGE_H = 250

BACKGROUND = (245, 245, 245)
TEXT_COLOR = (20, 20, 20)

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(f"B2 patient CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

required = ["patient_id", "cohort", "overlay_path", "status"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required CSV columns: {missing}")

df = df.sort_values(["cohort", "patient_id"]).reset_index(drop=True)

print("=" * 70)
print("STEP22R-B3A VISUAL REVIEW CONTACT SHEET GENERATION")
print("=" * 70)
print(f"Patients in CSV: {len(df)}")

# ------------------------------------------------------------
# Fonts
# ------------------------------------------------------------

try:
    font = ImageFont.truetype("arial.ttf", 16)
    small_font = ImageFont.truetype("arial.ttf", 13)
except OSError:
    font = ImageFont.load_default()
    small_font = ImageFont.load_default()

# ------------------------------------------------------------
# Verify overlays and prepare review manifest
# ------------------------------------------------------------

review_rows = []

for _, row in df.iterrows():
    image_path = Path(str(row["overlay_path"]))

    exists = image_path.exists()

    review_rows.append({
        "patient_id": row["patient_id"],
        "cohort": row["cohort"],
        "overlay_path": str(image_path),
        "overlay_exists": exists,
        "b2_status": row["status"],
        "visual_review_status": "PENDING",
        "mask_alignment": "",
        "anatomical_coverage": "",
        "mask_implausibility": "",
        "reviewer_comments": ""
    })

review_df = pd.DataFrame(review_rows)

manifest_path = OUT_DIR / "step22r_b3a_visual_review_manifest.csv"
review_df.to_csv(manifest_path, index=False)

valid_df = df[
    df["overlay_path"].apply(lambda p: Path(str(p)).exists())
].reset_index(drop=True)

missing_df = df[
    ~df["overlay_path"].apply(lambda p: Path(str(p)).exists())
].copy()

print(f"Existing overlays: {len(valid_df)}")
print(f"Missing overlays: {len(missing_df)}")

if len(missing_df):
    missing_df[
        ["patient_id", "cohort", "overlay_path"]
    ].to_csv(
        OUT_DIR / "step22r_b3a_missing_overlays.csv",
        index=False
    )

# ------------------------------------------------------------
# Generate contact sheets
# ------------------------------------------------------------

sheet_records = []

for start in range(0, len(valid_df), IMAGES_PER_SHEET):

    chunk = valid_df.iloc[start:start + IMAGES_PER_SHEET]

    sheet_number = (start // IMAGES_PER_SHEET) + 1

    sheet = Image.new(
        "RGB",
        (GRID_COLS * CELL_W, GRID_ROWS * CELL_H),
        BACKGROUND
    )

    draw = ImageDraw.Draw(sheet)

    for local_index, (_, row) in enumerate(chunk.iterrows()):

        patient_id = str(row["patient_id"])
        cohort = str(row["cohort"])
        image_path = Path(str(row["overlay_path"]))

        try:
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((IMAGE_W, IMAGE_H))

            col = local_index % GRID_COLS
            row_pos = local_index // GRID_COLS

            x = col * CELL_W
            y = row_pos * CELL_H

            draw.text(
                (x + 10, y + 5),
                patient_id,
                fill=TEXT_COLOR,
                font=font
            )

            draw.text(
                (x + 10, y + 28),
                cohort,
                fill=TEXT_COLOR,
                font=small_font
            )

            image_x = x + (CELL_W - image.width) // 2
            image_y = y + 48

            sheet.paste(image, (image_x, image_y))

            draw.rectangle(
                [x, y, x + CELL_W - 2, y + CELL_H - 2],
                outline=(170, 170, 170),
                width=1
            )

            sheet_records.append({
                "patient_id": patient_id,
                "cohort": cohort,
                "sheet_number": sheet_number,
                "image_path": str(image_path)
            })

        except Exception as exc:
            print(f"IMAGE ERROR: {patient_id}: {exc}")

    sheet_path = OUT_DIR / (
        f"step22r_b3a_contact_sheet_{sheet_number:02d}.jpg"
    )

    sheet.save(sheet_path, quality=95)

    print(f"Saved: {sheet_path.name}")

# ------------------------------------------------------------
# Save sheet index
# ------------------------------------------------------------

pd.DataFrame(sheet_records).to_csv(
    OUT_DIR / "step22r_b3a_contact_sheet_index.csv",
    index=False
)

# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP22R-B3A FINAL SUMMARY")
print("=" * 70)

print(f"Patients in B2 results: {len(df)}")
print(f"Overlays found: {len(valid_df)}")
print(f"Overlays missing: {len(missing_df)}")
print(f"Contact sheets generated: {math.ceil(len(valid_df) / IMAGES_PER_SHEET)}")

print("\nCohort counts:")
print(df.groupby("cohort")["patient_id"].count().to_string())

print("\nOutput directory:")
print(OUT_DIR)

print("\nGenerated files:")
print("- step22r_b3a_visual_review_manifest.csv")
print("- step22r_b3a_contact_sheet_index.csv")
print("- Contact sheet JPG images")
if len(missing_df):
    print("- step22r_b3a_missing_overlays.csv")

print("\nIMPORTANT:")
print("No anatomical correctness has been automatically declared.")
print("All visual assessments remain PENDING until human review.")

print("\nSTEP22R-B3A COMPLETED.")
