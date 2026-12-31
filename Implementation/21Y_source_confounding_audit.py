
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# ============================================================
# STEP 21Y - SOURCE-CONFOUNDING AUDIT
# No main-model training or retraining.
# Bag size is descriptive only and excluded from the probe.
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

BAG_DIR = (
    ROOT / "results/model_development/"
    "step06_primary_cohort_v2/patient_bags"
)

OUT = (
    ROOT / "results/model_development/"
    "step21_aam_mil/step21y_source_confounding_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5

# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def scalar_value(value):
    """Convert an NPZ scalar or one-element array to Python value."""
    arr = np.asarray(value)

    if arr.size == 1:
        return arr.reshape(-1)[0].item()

    return str(value)

def decode_text(value):
    value = scalar_value(value)

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    return str(value)

def cliff_delta(x, y):
    """
    Cliff's delta:
    positive means values in x tend to be larger than values in y.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    greater = 0
    less = 0

    for value in x:
        greater += np.sum(value > y)
        less += np.sum(value < y)

    return (greater - less) / (len(x) * len(y))

def safe_float(value):
    value = float(value)
    return value if np.isfinite(value) else np.nan

# ============================================================
# 2. DISCOVER AND LOAD PATIENT BAGS
# ============================================================

files = sorted(BAG_DIR.glob("*.npz"))

if not files:
    raise FileNotFoundError(
        f"No NPZ files found in:\n{BAG_DIR}"
    )

print("=" * 75)
print("STEP 21Y - SOURCE-CONFOUNDING AUDIT")
print("=" * 75)
print("Bag directory:", BAG_DIR)
print("NPZ files discovered:", len(files))

records = []
failures = []

for index, path in enumerate(files, start=1):
    try:
        with np.load(path, allow_pickle=True) as data:

            required = {
                "images",
                "patient_id",
                "cohort",
                "label"
            }

            missing = required - set(data.files)

            if missing:
                raise KeyError(
                    f"Missing keys: {sorted(missing)}"
                )

            images = np.asarray(data["images"], dtype=np.float32)

            patient_id = decode_text(data["patient_id"])
            cohort = decode_text(data["cohort"])
            label = int(scalar_value(data["label"]))

            if images.ndim != 4:
                raise ValueError(
                    f"Expected images shape (N,C,H,W), got {images.shape}"
                )

            if images.shape[0] == 0:
                raise ValueError("Empty patient bag.")

            if images.shape[1] != 1:
                raise ValueError(
                    f"Expected one image channel, got {images.shape[1]}"
                )

            if not np.isfinite(images).all():
                raise ValueError("NaN or Inf detected.")

            if label not in (0, 1):
                raise ValueError(f"Invalid label: {label}")

            # Descriptive bag-size measurement only.
            num_slices = int(images.shape[0])

            # Per-patient pixel distribution.
            pixels = images.reshape(-1)

            # Per-slice statistics.
            slice_means = images.mean(axis=(1, 2, 3))
            slice_stds = images.std(axis=(1, 2, 3))

            record = {
                "patient_id": patient_id,
                "cohort": cohort,
                "label": label,
                "num_slices": num_slices,

                "pixel_mean": safe_float(pixels.mean()),
                "pixel_std": safe_float(pixels.std()),

                "pixel_q05": safe_float(np.quantile(pixels, 0.05)),
                "pixel_q25": safe_float(np.quantile(pixels, 0.25)),
                "pixel_q50": safe_float(np.quantile(pixels, 0.50)),
                "pixel_q75": safe_float(np.quantile(pixels, 0.75)),
                "pixel_q95": safe_float(np.quantile(pixels, 0.95)),

                "fraction_near_zero": safe_float(
                    np.mean(pixels <= 0.01)
                ),
                "fraction_near_one": safe_float(
                    np.mean(pixels >= 0.99)
                ),

                "mean_slice_intensity": safe_float(
                    slice_means.mean()
                ),
                "std_slice_intensity": safe_float(
                    slice_means.std()
                ),
                "mean_slice_std": safe_float(
                    slice_stds.mean()
                ),
                "std_slice_std": safe_float(
                    slice_stds.std()
                )
            }

            records.append(record)

        if index % 20 == 0:
            print(f"Processed {index}/{len(files)} bags")

    except Exception as exc:
        failures.append({
            "file": path.name,
            "error": str(exc)
        })

df = pd.DataFrame(records)

if failures:
    pd.DataFrame(failures).to_csv(
        OUT / "step21y_failed_bags.csv",
        index=False
    )

if len(df) != 122:
    raise ValueError(
        f"Expected 122 valid patients, found {len(df)}. "
        "Inspect failed-bag report before proceeding."
    )

if df.patient_id.duplicated().any():
    duplicates = df.loc[
        df.patient_id.duplicated(keep=False)
    ]

    duplicates.to_csv(
        OUT / "step21y_duplicate_patients.csv",
        index=False
    )

    raise ValueError("Duplicate patient IDs found.")

print("\nValid patient bags:", len(df))
print("Failed bags:", len(failures))
print("Unique patients:", df.patient_id.nunique())

# ============================================================
# 3. COHORT AND LABEL INTEGRITY
# ============================================================

print("\n=== COHORT COUNTS ===")
print(
    df.groupby(["cohort", "label"])
    .size()
    .to_string()
)

cohort_label_table = pd.crosstab(
    df["cohort"],
    df["label"]
)

cohort_label_table.to_csv(
    OUT / "step21y_cohort_label_crosstab.csv"
)

if df.groupby("cohort")["label"].nunique().max() != 1:
    raise ValueError(
        "A cohort contains more than one label. "
        "Inspect cohort-label mapping."
    )

if df.groupby("label")["cohort"].nunique().max() != 1:
    raise ValueError(
        "A label appears in more than one cohort. "
        "The expected complete confounding pattern has changed."
    )

if set(df.label.unique()) != {0, 1}:
    raise ValueError("Both classes are not present.")

print("\nCOHORT-LABEL MAPPING:")
print(cohort_label_table)

# ============================================================
# 4. PATIENT-LEVEL DESCRIPTIVE STATISTICS
# ============================================================

df.to_csv(
    OUT / "step21y_patient_level_image_statistics.csv",
    index=False
)

feature_columns = [
    "pixel_mean",
    "pixel_std",
    "pixel_q05",
    "pixel_q25",
    "pixel_q50",
    "pixel_q75",
    "pixel_q95",
    "fraction_near_zero",
    "fraction_near_one",
    "mean_slice_intensity",
    "std_slice_intensity",
    "mean_slice_std",
    "std_slice_std"
]

group_summary = (
    df.groupby(["cohort", "label"])[
        ["num_slices"] + feature_columns
    ]
    .agg(["count", "mean", "std", "median", "min", "max"])
)

group_summary.to_csv(
    OUT / "step21y_cohort_descriptive_statistics.csv"
)

print("\n=== COHORT DESCRIPTIVE STATISTICS ===")

for cohort in sorted(df.cohort.unique()):
    subset = df[df.cohort == cohort]

    print(f"\nCohort: {cohort}")
    print("Patients:", len(subset))
    print("Label:", subset.label.iloc[0])

    for column in [
        "num_slices",
        "pixel_mean",
        "pixel_std",
        "pixel_q05",
        "pixel_q50",
        "pixel_q95",
        "fraction_near_zero",
        "fraction_near_one",
        "mean_slice_intensity"
    ]:
        print(
            f"{column:25s}",
            f"mean={subset[column].mean():.6f}",
            f"std={subset[column].std():.6f}",
            f"median={subset[column].median():.6f}"
        )

# ============================================================
# 5. STATISTICAL DIFFERENCE BETWEEN COHORTS
# ============================================================

negative = df[df.label == 0]
positive = df[df.label == 1]

comparison_rows = []

for column in ["num_slices"] + feature_columns:

    x = positive[column].dropna().to_numpy()
    y = negative[column].dropna().to_numpy()

    if len(x) == 0 or len(y) == 0:
        continue

    test = mannwhitneyu(
        x,
        y,
        alternative="two-sided"
    )

    pooled_sd = np.sqrt(
        (
            (len(x) - 1) * np.var(x, ddof=1) +
            (len(y) - 1) * np.var(y, ddof=1)
        ) /
        max(len(x) + len(y) - 2, 1)
    )

    if pooled_sd > 0:
        standardized_difference = (
            np.mean(x) - np.mean(y)
        ) / pooled_sd
    else:
        standardized_difference = np.nan

    comparison_rows.append({
        "feature": column,
        "positive_mean": np.mean(x),
        "negative_mean": np.mean(y),
        "positive_median": np.median(x),
        "negative_median": np.median(y),
        "mean_difference_positive_minus_negative": (
            np.mean(x) - np.mean(y)
        ),
        "standardized_mean_difference": standardized_difference,
        "cliffs_delta_positive_vs_negative": cliff_delta(x, y),
        "mann_whitney_U": test.statistic,
        "mann_whitney_p": test.pvalue
    })

comparison = pd.DataFrame(comparison_rows)

# Benjamini-Hochberg correction across tested features.
p_values = comparison["mann_whitney_p"].to_numpy()
m = len(p_values)

order = np.argsort(p_values)
adjusted = np.empty(m, dtype=float)

running_min = 1.0

for reverse_position in range(m - 1, -1, -1):
    original_position = order[reverse_position]

    rank = reverse_position + 1

    candidate = (
        p_values[original_position] * m / rank
    )

    running_min = min(running_min, candidate)
    adjusted[original_position] = min(running_min, 1.0)

comparison["mann_whitney_p_BH"] = adjusted
comparison["BH_significant_0.05"] = adjusted < 0.05

comparison = comparison.sort_values(
    "mann_whitney_p_BH"
)

comparison.to_csv(
    OUT / "step21y_cohort_statistical_comparison.csv",
    index=False
)

print("\n=== COHORT STATISTICAL COMPARISON ===")
print(comparison.to_string(index=False))

# ============================================================
# 6. IMAGE-STATISTICS SOURCE-PROXY PROBE
# ============================================================

# IMPORTANT:
# This probe predicts the existing label, which is perfectly
# confounded with cohort source.
#
# It excludes num_slices completely.
# It is not a cancer-detection model.
# It is a diagnostic audit of cohort separability.

X = df[feature_columns].copy()
y = df["label"].to_numpy()

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED
)

probe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=SEED
    ))
])

# Out-of-fold probability predictions.
probe_probabilities = cross_val_predict(
    probe,
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

probe_predictions = (
    probe_probabilities >= 0.5
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y,
    probe_predictions,
    labels=[0, 1]
).ravel()

probe_metrics = {
    "patients": int(len(y)),
    "features_used": len(feature_columns),
    "bag_size_feature_used": False,
    "folds": N_FOLDS,
    "accuracy": accuracy_score(y, probe_predictions),
    "balanced_accuracy": balanced_accuracy_score(
        y, probe_predictions
    ),
    "ROC_AUC": roc_auc_score(y, probe_probabilities),
    "sensitivity": tp / max(tp + fn, 1),
    "specificity": tn / max(tn + fp, 1),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)
}

with open(
    OUT / "step21y_image_statistics_probe_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(probe_metrics, f, indent=4)

probe_predictions_df = df[
    ["patient_id", "cohort", "label"]
].copy()

probe_predictions_df["probe_probability_positive"] = (
    probe_probabilities
)

probe_predictions_df["probe_prediction"] = (
    probe_predictions
)

probe_predictions_df.to_csv(
    OUT / "step21y_image_statistics_probe_oof_predictions.csv",
    index=False
)

print("\n=== IMAGE-STATISTICS SOURCE-PROXY PROBE ===")
print(json.dumps(probe_metrics, indent=4))

print("\nClassification report:")
print(
    classification_report(
        y,
        probe_predictions,
        target_names=["Label 0", "Label 1"],
        zero_division=0
    )
)

# ============================================================
# 7. FOLD-WISE PROBE PERFORMANCE
# ============================================================

fold_rows = []

for fold_number, (_, test_indices) in enumerate(
    cv.split(X, y),
    start=1
):
    yy = y[test_indices]
    pp = probe_probabilities[test_indices]
    hh = probe_predictions[test_indices]

    fold_tn, fold_fp, fold_fn, fold_tp = confusion_matrix(
        yy,
        hh,
        labels=[0, 1]
    ).ravel()

    fold_rows.append({
        "fold": fold_number,
        "patients": len(test_indices),
        "positive": int(yy.sum()),
        "negative": int((yy == 0).sum()),
        "TN": int(fold_tn),
        "FP": int(fold_fp),
        "FN": int(fold_fn),
        "TP": int(fold_tp),
        "accuracy": accuracy_score(yy, hh),
        "balanced_accuracy": balanced_accuracy_score(yy, hh),
        "ROC_AUC": roc_auc_score(yy, pp)
    })

fold_results = pd.DataFrame(fold_rows)

fold_results.to_csv(
    OUT / "step21y_image_statistics_probe_fold_metrics.csv",
    index=False
)

print("\n=== PROBE FOLD-WISE RESULTS ===")
print(fold_results.to_string(index=False))

# ============================================================
# 8. FINAL AUDIT SUMMARY
# ============================================================

summary = {
    "step": "21Y",
    "valid_patients": int(len(df)),
    "positive_patients": int((df.label == 1).sum()),
    "negative_patients": int((df.label == 0).sum()),
    "cohorts": sorted(df.cohort.unique().tolist()),
    "cohort_label_mapping": {
        str(k): int(v)
        for k, v in df.groupby("cohort").label.first().items()
    },
    "complete_source_label_confounding": True,
    "bag_size_used_as_probe_feature": False,
    "main_model_retrained": False,
    "image_statistics_probe": probe_metrics,
    "interpretation_warning": (
        "The image-statistics probe distinguishes labels that are "
        "perfectly confounded with cohort source. Its performance "
        "cannot be interpreted as disease-specific detection."
    )
}

with open(
    OUT / "step21y_final_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 75)
print("STEP 21Y COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nOutput directory:")
print(OUT)

print("\nGenerated reports:")
for path in sorted(OUT.iterdir()):
    print("-", path.name)

print("\nIMPORTANT:")
print(
    "The source-proxy probe is not a clinical cancer classifier. "
    "Source and label are completely confounded."
)