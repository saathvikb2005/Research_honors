
from pathlib import Path
import json
import numpy as np
import pandas as pd

# ============================================================
# STEP 19F-B — MODEL 2 ERROR AND ANATOMICAL INVESTIGATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

MODEL1_PATH = (
    ROOT / "results/model_development/step10_oof_audit"
    / "all_122_oof_predictions.csv"
)

MODEL2_PATH = (
    ROOT / "results/model_development/step19d_model2_training"
    / "all_122_oof_predictions.csv"
)

PATIENT_INDEX_PATH = (
    ROOT / "results/model_development/step19c_model2_dataset_index"
    / "model2_patient_dataset_index.csv"
)

FOLD_INDEX_PATH = (
    ROOT / "results/model_development/step19c_model2_dataset_index"
    / "model2_five_fold_dataset_index.csv"
)

OUTPUT_DIR = (
    ROOT / "results/model_development"
    / "step19f_model2_error_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 78)
print("STEP 19F-B — ERROR AND ANATOMICAL INVESTIGATION")
print("=" * 78)


# ============================================================
# 1. LOAD AND VALIDATE SOURCE FILES
# ============================================================

for path in [
    MODEL1_PATH,
    MODEL2_PATH,
    PATIENT_INDEX_PATH,
    FOLD_INDEX_PATH,
]:
    if not path.exists():
        raise FileNotFoundError(path)

m1 = pd.read_csv(MODEL1_PATH)
m2 = pd.read_csv(MODEL2_PATH)
patient_index = pd.read_csv(PATIENT_INDEX_PATH)
fold_index = pd.read_csv(FOLD_INDEX_PATH)

required_oof = {
    "patient_id", "cohort", "label",
    "probability", "prediction", "fold"
}

for name, df in [("Model 1", m1), ("Model 2", m2)]:
    missing = required_oof - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")

if m1["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in Model 1 OOF.")

if m2["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in Model 2 OOF.")

if patient_index["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs in patient index.")

if len(m1) != 122 or len(m2) != 122:
    raise ValueError("Expected exactly 122 OOF rows per model.")

print("\nSOURCE VALIDATION: PASS")
print("Model 1 patients:", len(m1))
print("Model 2 patients:", len(m2))
print("Anatomical index patients:", len(patient_index))


# ============================================================
# 2. ALIGN MODEL PREDICTIONS
# ============================================================

comparison = m1.merge(
    m2,
    on="patient_id",
    how="inner",
    suffixes=("_model1", "_model2"),
    validate="one_to_one",
)

if len(comparison) != 122:
    raise ValueError("Patient alignment failed.")

for column in ["label", "cohort", "fold"]:
    c1 = comparison[f"{column}_model1"].astype(str)
    c2 = comparison[f"{column}_model2"].astype(str)

    if not c1.equals(c2):
        raise ValueError(
            f"Model 1 and Model 2 disagree on {column}."
        )

comparison["label"] = comparison["label_model1"].astype(int)
comparison["cohort"] = comparison["cohort_model1"]
comparison["fold"] = comparison["fold_model1"].astype(int)

comparison["model1_correct"] = (
    comparison["prediction_model1"].astype(int)
    == comparison["label"]
)

comparison["model2_correct"] = (
    comparison["prediction_model2"].astype(int)
    == comparison["label"]
)

comparison["model1_error"] = ~comparison["model1_correct"]
comparison["model2_error"] = ~comparison["model2_correct"]

comparison["error_category"] = np.select(
    [
        comparison["model1_correct"] & comparison["model2_correct"],
        comparison["model1_error"] & comparison["model2_error"],
        comparison["model1_correct"] & comparison["model2_error"],
        comparison["model1_error"] & comparison["model2_correct"],
    ],
    [
        "BOTH_CORRECT",
        "BOTH_WRONG",
        "MODEL2_NEW_ERROR",
        "MODEL2_CORRECTED_MODEL1_ERROR",
    ],
    default="UNCLASSIFIED",
)

if (comparison["error_category"] == "UNCLASSIFIED").any():
    raise ValueError("Unclassified patient comparison.")

# Verify preserved test folds.
preserved_test = fold_index[
    fold_index["role"].astype(str).str.lower() == "test"
][["patient_id", "fold"]].copy()

if preserved_test["patient_id"].duplicated().any():
    raise ValueError("Duplicate preserved test assignments.")

comparison = comparison.merge(
    preserved_test,
    on="patient_id",
    how="left",
    suffixes=("", "_preserved"),
    validate="one_to_one",
)

if comparison["fold_preserved"].isna().any():
    raise ValueError("Missing preserved test fold.")

if not (
    comparison["fold"].astype(int)
    == comparison["fold_preserved"].astype(int)
).all():
    raise ValueError("OOF folds differ from preserved assignments.")

comparison.drop(columns=["fold_preserved"], inplace=True)

print("\nPATIENT ALIGNMENT: PASS")
print("Preserved test folds: PASS")


# ============================================================
# 3. EXTRACT ANATOMICAL MASK FEATURES
# ============================================================

print("\nEXTRACTING ANATOMICAL BAG FEATURES")

anatomical_rows = []

for _, row in patient_index.iterrows():

    patient_id = str(row["patient_id"])
    bag_path = Path(str(row["bag_path"]))

    record = {
        "patient_id": patient_id,
        "bag_audit_status": str(row["status"]),
        "slice_count_index": int(row["slice_count"]),
        "mask_foreground_pixels_index": int(
            row["mask_foreground_pixels"]
        ),
        "input_channels": int(row["input_channels"]),
        "bag_exists": bag_path.exists(),
    }

    if not bag_path.exists():
        record["mask_audit_status"] = "MISSING_BAG"
        anatomical_rows.append(record)
        continue

    try:
        with np.load(bag_path) as data:

            images = data["images"]

            if images.ndim != 4 or images.shape[1] != 2:
                raise ValueError(
                    f"Unexpected bag shape: {images.shape}"
                )

            ct = images[:, 0].astype(np.float32)
            mask = images[:, 1].astype(np.float32)

            if not np.isfinite(ct).all():
                raise ValueError("Non-finite CT values.")

            if not np.isfinite(mask).all():
                raise ValueError("Non-finite mask values.")

            if not np.isin(np.unique(mask), [0.0, 1.0]).all():
                raise ValueError("Mask is not binary.")

            slice_areas = mask.sum(axis=(1, 2))
            total_pixels = int(mask.size)
            foreground_pixels = int(mask.sum())

            nonzero_slices = int(
                np.count_nonzero(slice_areas)
            )

            record.update({
                "mask_audit_status": "PASS",
                "bag_slice_count": int(images.shape[0]),
                "image_height": int(images.shape[2]),
                "image_width": int(images.shape[3]),
                "total_mask_pixels": total_pixels,
                "total_foreground_pixels": foreground_pixels,
                "mean_mask_area_per_slice": float(
                    slice_areas.mean()
                ),
                "median_mask_area_per_slice": float(
                    np.median(slice_areas)
                ),
                "maximum_mask_area_per_slice": float(
                    slice_areas.max()
                ),
                "minimum_mask_area_per_slice": float(
                    slice_areas.min()
                ),
                "mean_mask_coverage": float(mask.mean()),
                "mean_mask_coverage_percent": float(
                    mask.mean() * 100
                ),
                "nonzero_mask_slices": nonzero_slices,
                "nonzero_mask_slice_percent": float(
                    100 * nonzero_slices / len(slice_areas)
                ),
                "ct_min": float(ct.min()),
                "ct_max": float(ct.max()),
                "ct_mean": float(ct.mean()),
                "ct_std": float(ct.std()),
            })

            if len(slice_areas) != int(row["slice_count"]):
                raise ValueError(
                    "Bag slice count differs from patient index."
                )

            if foreground_pixels != int(
                row["mask_foreground_pixels"]
            ):
                raise ValueError(
                    "Mask foreground count differs from index."
                )

    except Exception as exc:
        record["mask_audit_status"] = "FAIL"
        record["mask_audit_error"] = str(exc)

    anatomical_rows.append(record)

anatomy = pd.DataFrame(anatomical_rows)

if len(anatomy) != 122:
    raise ValueError("Anatomical feature extraction incomplete.")

if not (anatomy["mask_audit_status"] == "PASS").all():
    failures = anatomy[
        anatomy["mask_audit_status"] != "PASS"
    ]
    failures.to_csv(
        OUTPUT_DIR / "anatomical_extraction_failures.csv",
        index=False,
    )
    raise RuntimeError(
        f"{len(failures)} anatomical bags failed."
    )

print("Anatomical bags audited:", len(anatomy))
print("Anatomical bag failures:", 0)


# ============================================================
# 4. BUILD COMPLETE PATIENT-LEVEL COMPARISON
# ============================================================

comparison = comparison.merge(
    anatomy,
    on="patient_id",
    how="left",
    validate="one_to_one",
)

if comparison["mask_audit_status"].isna().any():
    raise ValueError("Missing anatomical features.")

comparison = comparison.sort_values(
    ["fold", "patient_id"]
).reset_index(drop=True)

comparison_path = (
    OUTPUT_DIR / "patient_level_error_anatomical_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)


# ============================================================
# 5. ERROR CATEGORY REPORTS
# ============================================================

category_counts = (
    comparison["error_category"]
    .value_counts()
    .rename_axis("error_category")
    .reset_index(name="patients")
)

category_counts.to_csv(
    OUTPUT_DIR / "error_category_counts.csv",
    index=False,
)

new_errors = comparison[
    comparison["error_category"] == "MODEL2_NEW_ERROR"
].copy()

corrected_errors = comparison[
    comparison["error_category"]
    == "MODEL2_CORRECTED_MODEL1_ERROR"
].copy()

both_wrong = comparison[
    comparison["error_category"] == "BOTH_WRONG"
].copy()

model2_errors = comparison[
    comparison["model2_error"]
].copy()

new_errors.to_csv(
    OUTPUT_DIR / "model2_new_errors.csv",
    index=False,
)

corrected_errors.to_csv(
    OUTPUT_DIR / "model2_corrected_model1_errors.csv",
    index=False,
)

both_wrong.to_csv(
    OUTPUT_DIR / "both_models_wrong.csv",
    index=False,
)

model2_errors.to_csv(
    OUTPUT_DIR / "all_model2_errors.csv",
    index=False,
)


# ============================================================
# 6. FOLD 5 INVESTIGATION
# ============================================================

fold5 = comparison[
    comparison["fold"] == 5
].copy()

fold5_errors = fold5[
    fold5["model2_error"]
].copy()

fold5_errors = fold5_errors.sort_values(
    "probability_model2"
)

fold5_errors.to_csv(
    OUTPUT_DIR / "fold5_model2_errors.csv",
    index=False,
)

fold5_summary = {
    "patients": int(len(fold5)),
    "model1_errors": int(fold5["model1_error"].sum()),
    "model2_errors": int(fold5["model2_error"].sum()),
    "model2_new_errors": int(
        (fold5["error_category"] == "MODEL2_NEW_ERROR").sum()
    ),
    "model2_corrected_model1_errors": int(
        (
            fold5["error_category"]
            == "MODEL2_CORRECTED_MODEL1_ERROR"
        ).sum()
    ),
    "model2_error_patient_ids": (
        fold5_errors["patient_id"].astype(str).tolist()
    ),
}

with open(
    OUTPUT_DIR / "fold5_investigation_summary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(fold5_summary, f, indent=4)


# ============================================================
# 7. ANATOMICAL FEATURE COMPARISON
# ============================================================

feature_columns = [
    "bag_slice_count",
    "total_foreground_pixels",
    "mean_mask_area_per_slice",
    "median_mask_area_per_slice",
    "maximum_mask_area_per_slice",
    "mean_mask_coverage_percent",
    "nonzero_mask_slices",
    "nonzero_mask_slice_percent",
    "ct_mean",
    "ct_std",
]

groups = {
    "BOTH_CORRECT": comparison[
        comparison["error_category"] == "BOTH_CORRECT"
    ],
    "BOTH_WRONG": comparison[
        comparison["error_category"] == "BOTH_WRONG"
    ],
    "MODEL2_NEW_ERROR": new_errors,
    "MODEL2_CORRECTED_MODEL1_ERROR": corrected_errors,
    "ALL_MODEL2_ERRORS": model2_errors,
    "ALL_MODEL2_CORRECT": comparison[
        comparison["model2_correct"]
    ],
}

group_rows = []

for group_name, group in groups.items():

    for feature in feature_columns:

        values = pd.to_numeric(
            group[feature],
            errors="coerce"
        ).dropna()

        group_rows.append({
            "group": group_name,
            "feature": feature,
            "n": int(len(values)),
            "mean": (
                float(values.mean()) if len(values) else None
            ),
            "median": (
                float(values.median()) if len(values) else None
            ),
            "std": (
                float(values.std()) if len(values) > 1 else None
            ),
            "minimum": (
                float(values.min()) if len(values) else None
            ),
            "maximum": (
                float(values.max()) if len(values) else None
            ),
        })

group_summary = pd.DataFrame(group_rows)

group_summary.to_csv(
    OUTPUT_DIR / "anatomical_feature_group_summary.csv",
    index=False,
)


# ============================================================
# 8. COHORT AND FOLD ERROR SUMMARY
# ============================================================

cohort_summary = (
    comparison.groupby("cohort")
    .agg(
        patients=("patient_id", "count"),
        model1_errors=("model1_error", "sum"),
        model2_errors=("model2_error", "sum"),
        model2_new_errors=(
            "error_category",
            lambda x: (x == "MODEL2_NEW_ERROR").sum()
        ),
        corrected_model1_errors=(
            "error_category",
            lambda x: (
                x == "MODEL2_CORRECTED_MODEL1_ERROR"
            ).sum()
        ),
    )
    .reset_index()
)

cohort_summary.to_csv(
    OUTPUT_DIR / "cohort_error_summary.csv",
    index=False,
)

fold_summary = (
    comparison.groupby("fold")
    .agg(
        patients=("patient_id", "count"),
        model1_errors=("model1_error", "sum"),
        model2_errors=("model2_error", "sum"),
        model2_new_errors=(
            "error_category",
            lambda x: (x == "MODEL2_NEW_ERROR").sum()
        ),
        corrected_model1_errors=(
            "error_category",
            lambda x: (
                x == "MODEL2_CORRECTED_MODEL1_ERROR"
            ).sum()
        ),
        mean_model1_probability=("probability_model1", "mean"),
        mean_model2_probability=("probability_model2", "mean"),
    )
    .reset_index()
)

fold_summary.to_csv(
    OUTPUT_DIR / "fold_error_summary.csv",
    index=False,
)


# ============================================================
# 9. FINAL AUDIT SUMMARY
# ============================================================

summary = {
    "step": "19F-B",
    "status": "PASS",
    "patients": int(len(comparison)),
    "anatomical_bags_audited": int(len(anatomy)),
    "anatomical_bag_failures": 0,
    "model1_errors": int(comparison["model1_error"].sum()),
    "model2_errors": int(comparison["model2_error"].sum()),
    "both_correct": int(
        (comparison["error_category"] == "BOTH_CORRECT").sum()
    ),
    "both_wrong": int(
        (comparison["error_category"] == "BOTH_WRONG").sum()
    ),
    "model2_new_errors": int(len(new_errors)),
    "model2_corrected_model1_errors": int(len(corrected_errors)),
    "fold5": fold5_summary,
    "outputs": [
        "patient_level_error_anatomical_comparison.csv",
        "error_category_counts.csv",
        "model2_new_errors.csv",
        "model2_corrected_model1_errors.csv",
        "both_models_wrong.csv",
        "all_model2_errors.csv",
        "fold5_model2_errors.csv",
        "fold5_investigation_summary.json",
        "anatomical_feature_group_summary.csv",
        "cohort_error_summary.csv",
        "fold_error_summary.csv",
    ],
    "limitations": [
        "Anatomical feature comparisons are descriptive.",
        "Associations do not establish that mask properties caused errors.",
        "Primary cohort has complete source-label confounding.",
        "The analysis does not establish PDAC-specific diagnostic validity.",
    ],
    "original_predictions_modified": False,
    "original_folds_modified": False,
    "original_bags_modified": False,
}

with open(
    OUTPUT_DIR / "step19f_summary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary, f, indent=4)


# ============================================================
# 10. CONSOLE REPORT
# ============================================================

print("\n" + "=" * 78)
print("STEP 19F-B — FINAL INVESTIGATION SUMMARY")
print("=" * 78)

print("\nERROR CATEGORY COUNTS")
print(category_counts.to_string(index=False))

print("\nMODEL 2 NEW ERRORS")
if len(new_errors):
    print(
        new_errors[
            [
                "patient_id", "cohort", "label", "fold",
                "probability_model1", "prediction_model1",
                "probability_model2", "prediction_model2",
                "bag_slice_count",
                "mean_mask_coverage_percent",
                "total_foreground_pixels",
            ]
        ].to_string(index=False)
    )
else:
    print("None")

print("\nMODEL 2 CORRECTED MODEL 1 ERRORS")
if len(corrected_errors):
    print(
        corrected_errors[
            [
                "patient_id", "cohort", "label", "fold",
                "probability_model1", "probability_model2",
                "bag_slice_count",
                "mean_mask_coverage_percent",
            ]
        ].to_string(index=False)
    )
else:
    print("None")

print("\nFOLD 5 INVESTIGATION")
print(json.dumps(fold5_summary, indent=4))

print("\nANATOMICAL FEATURE GROUP SUMMARY")
print(
    group_summary[
        group_summary["feature"].isin([
            "bag_slice_count",
            "mean_mask_area_per_slice",
            "mean_mask_coverage_percent",
            "nonzero_mask_slice_percent",
        ])
    ].to_string(index=False)
)

print("\nFOLD ERROR SUMMARY")
print(fold_summary.to_string(index=False))

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nOriginal prediction files modified: NO")
print("Original folds modified: NO")
print("Original anatomical bags modified: NO")

print("\nSTEP 19F-B: PASS")
