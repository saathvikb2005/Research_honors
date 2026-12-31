
from pathlib import Path
import json
import numpy as np
import pandas as pd

# ============================================================
# STEP22G — PHYSICAL SCALE HARMONIZATION FEASIBILITY
#
# Read-only feasibility assessment.
# No image resampling, bag regeneration, or model training.
# ============================================================

ROOT = Path.cwd()

INPUT = (
    ROOT / "results" / "model_development" /
    "step22f_physical_geometry_harmonization_assessment" /
    "step22f_patient_level_geometry.csv"
)

OUT = (
    ROOT / "results" / "model_development" /
    "step22g_harmonization_feasibility_assessment"
)
OUT.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = 224
ANISOTROPY_WARNING = 1.10

if not INPUT.exists():
    raise FileNotFoundError(f"Missing input: {INPUT}")

df = pd.read_csv(INPUT)

# ------------------------------------------------------------
# 1. Validate input
# ------------------------------------------------------------

required = [
    "patient_id",
    "cohort",
    "source_type",
    "original_fov_x_mm",
    "original_fov_y_mm",
    "effective_pixel_spacing_x_after_resize_mm",
    "effective_pixel_spacing_y_after_resize_mm",
    "inplane_spacing_ratio_final",
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs detected.")

if len(df) != 122 or df["patient_id"].nunique() != 122:
    raise ValueError("Expected 122 unique patients.")

for col in required[3:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[required[3:]].isna().any().any():
    raise ValueError("Missing or invalid physical geometry values.")

expected = {
    "CPTAC-PDA": 42,
    "TCIA-Pancreas-CT": 80
}

for cohort, count in expected.items():
    actual = int((df["cohort"] == cohort).sum())
    if actual != count:
        raise ValueError(
            f"{cohort}: expected {count}, found {actual}"
        )

# ------------------------------------------------------------
# 2. Derive candidate target spacings
# ------------------------------------------------------------

cptac = df[df["cohort"] == "CPTAC-PDA"]
tcia = df[df["cohort"] == "TCIA-Pancreas-CT"]

cptac_median = float(
    cptac[
        "effective_pixel_spacing_x_after_resize_mm"
    ].median()
)

tcia_median = float(
    tcia[
        "effective_pixel_spacing_x_after_resize_mm"
    ].median()
)

pooled_median = float(
    df[
        "effective_pixel_spacing_x_after_resize_mm"
    ].median()
)

max_fov = float(
    max(
        df["original_fov_x_mm"].max(),
        df["original_fov_y_mm"].max()
    )
)

# A 224-pixel image at this spacing covers the maximum
# observed original FOV. This is a candidate, not a recommendation.
full_fov_candidate = max_fov / TARGET_SIZE

candidate_dict = {
    "CPTAC_median_spacing": cptac_median,
    "TCIA_median_spacing": tcia_median,
    "pooled_median_spacing": pooled_median,
    "maximum_FOV_coverage_spacing": full_fov_candidate,
}

# Round only for candidate deduplication.
candidates = {}
for name, value in candidate_dict.items():
    key = round(value, 6)
    candidates.setdefault(key, []).append(name)

candidate_rows = []

for spacing, names in candidates.items():
    candidate_rows.append({
        "candidate_name": ";".join(names),
        "target_spacing_mm": spacing,
        "target_size_pixels": TARGET_SIZE,
        "resulting_physical_FOV_mm": TARGET_SIZE * spacing
    })

candidate_df = pd.DataFrame(candidate_rows)
candidate_df.to_csv(
    OUT / "step22g_candidate_spacing_options.csv",
    index=False
)

# ------------------------------------------------------------
# 3. Evaluate candidate spacing per patient
# ------------------------------------------------------------

patient_rows = []
cohort_rows = []

for spacing, names in candidates.items():

    target_fov = TARGET_SIZE * spacing

    candidate_patient_rows = []

    for _, row in df.iterrows():

        fov_x = float(row["original_fov_x_mm"])
        fov_y = float(row["original_fov_y_mm"])

        source_spacing_x = float(
            row["effective_pixel_spacing_x_after_resize_mm"]
        )
        source_spacing_y = float(
            row["effective_pixel_spacing_y_after_resize_mm"]
        )

        # Positive means crop; negative means padding.
        crop_x_mm = max(0.0, fov_x - target_fov)
        crop_y_mm = max(0.0, fov_y - target_fov)

        pad_x_mm = max(0.0, target_fov - fov_x)
        pad_y_mm = max(0.0, target_fov - fov_y)

        crop_x_fraction = crop_x_mm / fov_x
        crop_y_fraction = crop_y_mm / fov_y

        pad_x_fraction = pad_x_mm / target_fov
        pad_y_fraction = pad_y_mm / target_fov

        # Ratio > 1 means coarser target spacing (downsampling).
        # Ratio < 1 means finer target spacing (upsampling).
        scale_ratio_x = spacing / source_spacing_x
        scale_ratio_y = spacing / source_spacing_y

        if crop_x_mm > 0 or crop_y_mm > 0:
            coverage_action = "CROP_REQUIRED"
        elif pad_x_mm > 0 or pad_y_mm > 0:
            coverage_action = "PADDING_REQUIRED"
        else:
            coverage_action = "NO_CROP_OR_PADDING"

        anisotropy = float(
            row["inplane_spacing_ratio_final"]
        )

        flags = []

        if anisotropy > ANISOTROPY_WARNING:
            flags.append("SOURCE_INPLANE_ANISOTROPY")

        if anisotropy > 1.20:
            flags.append("HIGH_ANISOTROPY")

        if coverage_action == "CROP_REQUIRED":
            flags.append("PHYSICAL_FOV_CROPPING")

        if coverage_action == "PADDING_REQUIRED":
            flags.append("PHYSICAL_FOV_PADDING")

        if scale_ratio_x > 1.0 or scale_ratio_y > 1.0:
            flags.append("DOWNSAMPLING")

        if scale_ratio_x < 1.0 or scale_ratio_y < 1.0:
            flags.append("UPSAMPLING")

        result = {
            "candidate_spacing_mm": spacing,
            "candidate_name": ";".join(names),
            "patient_id": row["patient_id"],
            "cohort": row["cohort"],
            "source_type": row["source_type"],
            "original_fov_x_mm": fov_x,
            "original_fov_y_mm": fov_y,
            "target_fov_mm": target_fov,
            "crop_x_mm": crop_x_mm,
            "crop_y_mm": crop_y_mm,
            "pad_x_mm": pad_x_mm,
            "pad_y_mm": pad_y_mm,
            "crop_x_fraction": crop_x_fraction,
            "crop_y_fraction": crop_y_fraction,
            "pad_x_fraction": pad_x_fraction,
            "pad_y_fraction": pad_y_fraction,
            "source_effective_spacing_x_mm": source_spacing_x,
            "source_effective_spacing_y_mm": source_spacing_y,
            "target_to_source_spacing_ratio_x": scale_ratio_x,
            "target_to_source_spacing_ratio_y": scale_ratio_y,
            "source_inplane_anisotropy_ratio": anisotropy,
            "coverage_action": coverage_action,
            "review_flags": ";".join(flags) if flags else "NONE"
        }

        patient_rows.append(result)
        candidate_patient_rows.append(result)

    # Candidate-level cohort summary.
    candidate_df_subset = pd.DataFrame(candidate_patient_rows)

    for cohort in expected:
        sub = candidate_df_subset[
            candidate_df_subset["cohort"] == cohort
        ]

        cohort_rows.append({
            "candidate_name": ";".join(names),
            "target_spacing_mm": spacing,
            "cohort": cohort,
            "patients": len(sub),
            "crop_required": int(
                (sub["coverage_action"] == "CROP_REQUIRED").sum()
            ),
            "padding_required": int(
                (sub["coverage_action"] == "PADDING_REQUIRED").sum()
            ),
            "no_crop_or_padding": int(
                (
                    sub["coverage_action"] ==
                    "NO_CROP_OR_PADDING"
                ).sum()
            ),
            "mean_crop_x_fraction": float(
                sub["crop_x_fraction"].mean()
            ),
            "mean_crop_y_fraction": float(
                sub["crop_y_fraction"].mean()
            ),
            "maximum_crop_x_fraction": float(
                sub["crop_x_fraction"].max()
            ),
            "maximum_crop_y_fraction": float(
                sub["crop_y_fraction"].max()
            ),
            "mean_padding_x_fraction": float(
                sub["pad_x_fraction"].mean()
            ),
            "mean_padding_y_fraction": float(
                sub["pad_y_fraction"].mean()
            ),
            "downsampling_patients": int(
                (
                    (sub["target_to_source_spacing_ratio_x"] > 1.0) |
                    (sub["target_to_source_spacing_ratio_y"] > 1.0)
                ).sum()
            ),
            "upsampling_patients": int(
                (
                    (sub["target_to_source_spacing_ratio_x"] < 1.0) |
                    (sub["target_to_source_spacing_ratio_y"] < 1.0)
                ).sum()
            )
        })

patient_df = pd.DataFrame(patient_rows)
cohort_df = pd.DataFrame(cohort_rows)

patient_df.to_csv(
    OUT / "step22g_patient_candidate_impact.csv",
    index=False
)

cohort_df.to_csv(
    OUT / "step22g_cohort_candidate_comparison.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Evaluate special anisotropy patient
# ------------------------------------------------------------

special = df[
    df["inplane_spacing_ratio_final"] > ANISOTROPY_WARNING
].copy()

special.to_csv(
    OUT / "step22g_anisotropy_special_cases.csv",
    index=False
)

# ------------------------------------------------------------
# 5. Candidate trade-off summary
# ------------------------------------------------------------

tradeoff_rows = []

for spacing, names in candidates.items():
    sub = patient_df[
        patient_df["candidate_spacing_mm"] == spacing
    ]

    tradeoff_rows.append({
        "candidate_name": ";".join(names),
        "target_spacing_mm": spacing,
        "target_FOV_mm": TARGET_SIZE * spacing,
        "patients_requiring_crop": int(
            (sub["coverage_action"] == "CROP_REQUIRED").sum()
        ),
        "patients_requiring_padding": int(
            (sub["coverage_action"] == "PADDING_REQUIRED").sum()
        ),
        "patients_downsampled": int(
            (
                (sub["target_to_source_spacing_ratio_x"] > 1.0) |
                (sub["target_to_source_spacing_ratio_y"] > 1.0)
            ).sum()
        ),
        "patients_upsampled": int(
            (
                (sub["target_to_source_spacing_ratio_x"] < 1.0) |
                (sub["target_to_source_spacing_ratio_y"] < 1.0)
            ).sum()
        ),
        "maximum_crop_fraction": float(
            max(
                sub["crop_x_fraction"].max(),
                sub["crop_y_fraction"].max()
            )
        ),
        "maximum_padding_fraction": float(
            max(
                sub["pad_x_fraction"].max(),
                sub["pad_y_fraction"].max()
            )
        )
    })

tradeoff_df = pd.DataFrame(tradeoff_rows)

tradeoff_df.to_csv(
    OUT / "step22g_candidate_tradeoff_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 6. Report
# ------------------------------------------------------------

report = []

report.append(
    "STEP22G — PHYSICAL SCALE HARMONIZATION FEASIBILITY"
)
report.append("=" * 68)

report.append(f"Patients: {len(df)}")
report.append(f"Unique patients: {df['patient_id'].nunique()}")
report.append(f"CPTAC patients: {expected['CPTAC-PDA']}")
report.append(f"TCIA patients: {expected['TCIA-Pancreas-CT']}")

report.append("\nCANDIDATE SPACING OPTIONS")

for _, row in candidate_df.iterrows():
    report.append(
        f"{row['candidate_name']}: "
        f"{row['target_spacing_mm']:.6f} mm/pixel; "
        f"224x224 coverage={row['resulting_physical_FOV_mm']:.2f} mm"
    )

report.append("\nCANDIDATE IMPACT")

for _, row in tradeoff_df.iterrows():
    report.append(
        f"\n{row['candidate_name']}"
        f"\n  Target spacing: {row['target_spacing_mm']:.6f} mm"
        f"\n  Target FOV: {row['target_FOV_mm']:.2f} mm"
        f"\n  Patients requiring crop: "
        f"{row['patients_requiring_crop']}"
        f"\n  Patients requiring padding: "
        f"{row['patients_requiring_padding']}"
        f"\n  Patients downsampled: "
        f"{row['patients_downsampled']}"
        f"\n  Patients upsampled: "
        f"{row['patients_upsampled']}"
        f"\n  Maximum crop fraction: "
        f"{row['maximum_crop_fraction']:.4f}"
        f"\n  Maximum padding fraction: "
        f"{row['maximum_padding_fraction']:.4f}"
    )

report.append("\nANISOTROPY CASES")

if len(special):
    for _, row in special.iterrows():
        report.append(
            f"{row['patient_id']}: "
            f"ratio={row['inplane_spacing_ratio_final']:.4f}"
        )
else:
    report.append("None detected.")

report.append("\nINTERPRETATION")
report.append(
    "- This is a mathematical feasibility assessment only."
)
report.append(
    "- No resampling or interpolation was performed."
)
report.append(
    "- Crop/padding estimates assume a centered physical field of view."
)
report.append(
    "- Actual anatomical coverage requires image-level verification."
)
report.append(
    "- In-plane anisotropy cannot be reversed by simple resizing "
    "without interpolation and information-loss considerations."
)
report.append(
    "- A common spacing does not solve source-label confounding."
)
report.append(
    "- No candidate is automatically selected as the final method."
)

report.append("\nMODIFICATION STATUS")
report.append("Source data modified: NO")
report.append("Masks modified: NO")
report.append("Patient bags modified: NO")
report.append("Checkpoints modified: NO")
report.append("Models retrained: NO")

report_path = OUT / "step22g_report.txt"
report_path.write_text("\n".join(report), encoding="utf-8")

summary = {
    "step": "22G",
    "status": "COMPLETED",
    "patients": int(len(df)),
    "candidate_count": int(len(candidates)),
    "candidate_spacing_options": candidate_dict,
    "special_anisotropy_patients": special["patient_id"].tolist(),
    "source_data_modified": False,
    "masks_modified": False,
    "patient_bags_modified": False,
    "checkpoints_modified": False,
    "models_retrained": False,
    "final_harmonization_method_selected": False
}

with open(OUT / "step22g_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n" + "\n".join(report))

print("\nOUTPUT DIRECTORY:")
print(OUT)

print("\nGENERATED FILES:")
for file in sorted(OUT.iterdir()):
    print(file.name)
