
from pathlib import Path
import numpy as np
import pandas as pd

from scipy.stats import binomtest
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    confusion_matrix,
    precision_score,
    f1_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

# ============================================================
# STEP 21X - PAIRED STATISTICAL COMPARISON
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

ORIGINAL_DIR = (
    ROOT / "results/model_development/step21_aam_mil/"
    "step21g_training/predictions"
)

BALANCED_FILE = (
    ROOT / "results/model_development/step21_aam_mil/"
    "step21v_class_balanced_training/predictions/"
    "aam_mil_balanced_final_oof_predictions.csv"
)

OUT = (
    ROOT / "results/model_development/step21_aam_mil/"
    "step21x_statistical_comparison"
)

N_BOOTSTRAP = 5000
SEED = 42
THRESHOLD = 0.5

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. LOAD PREDICTIONS
# ============================================================

def load_original():
    files = [
        ORIGINAL_DIR / f"aam_mil_fold_{k}_test_predictions.csv"
        for k in range(1, 6)
    ]

    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing original prediction files:\n" +
            "\n".join(missing)
        )

    frames = []

    for fold, path in enumerate(files, start=1):
        df = pd.read_csv(path, dtype={"patient_id": str})

        if "fold" not in df.columns:
            df["fold"] = fold

        frames.append(df)

    return pd.concat(frames, ignore_index=True)

def get_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col

    raise KeyError(
        f"Missing {description}. Available columns: {list(df.columns)}"
    )

def standardize(df, model_name):
    prob_col = get_column(
        df,
        ["probability_positive", "prob_positive", "prob", "p_positive"],
        "positive probability"
    )

    pred_col = get_column(
        df,
        ["prediction", "predicted_label", "pred"],
        "predicted label"
    )

    required = ["patient_id", "label"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"{model_name}: missing {col}")

    result = pd.DataFrame({
        "patient_id": df["patient_id"].astype(str),
        "label": df["label"].astype(int),
        "probability": df[prob_col].astype(float),
        "prediction": df[pred_col].astype(int)
    })

    if "fold" in df.columns:
        result["fold"] = df["fold"].astype(int)

    if result["patient_id"].duplicated().any():
        raise ValueError(f"{model_name}: duplicate patient IDs")

    if not result["probability"].between(0, 1).all():
        raise ValueError(f"{model_name}: invalid probabilities")

    if not result["prediction"].isin([0, 1]).all():
        raise ValueError(f"{model_name}: invalid predictions")

    mismatch = (
        result["prediction"] !=
        (result["probability"] >= THRESHOLD).astype(int)
    ).sum()

    print(f"{model_name} threshold mismatches: {mismatch}")

    if mismatch:
        raise ValueError(
            f"{model_name}: prediction and probability mismatch"
        )

    return result

original = standardize(
    load_original(),
    "Original AAM-MIL"
)

balanced = standardize(
    pd.read_csv(BALANCED_FILE, dtype={"patient_id": str}),
    "Balanced AAM-MIL"
)

if len(original) != 122 or len(balanced) != 122:
    raise ValueError("Both models must have exactly 122 patients.")

original = original.sort_values("patient_id").reset_index(drop=True)
balanced = balanced.sort_values("patient_id").reset_index(drop=True)

if set(original.patient_id) != set(balanced.patient_id):
    raise ValueError("Patient ID sets do not match.")

if not np.array_equal(original.label, balanced.label):
    raise ValueError("Patient labels do not match.")

if "fold" not in original.columns:
    raise ValueError("Original predictions do not contain fold information.")

if "fold" in balanced.columns:
    check = original[["patient_id", "fold"]].merge(
        balanced[["patient_id", "fold"]],
        on="patient_id",
        suffixes=("_original", "_balanced")
    )

    if not np.array_equal(check.fold_original, check.fold_balanced):
        raise ValueError("Fold assignments differ between models.")

# Original fold assignments are used as canonical.
data = original.merge(
    balanced,
    on=["patient_id", "label"],
    suffixes=("_original", "_balanced")
)
# Restore canonical fold column after merge
if "fold_original" in data.columns:
    data["fold"] = data["fold_original"]
elif "fold" in data.columns:
    pass
else:
    raise KeyError("Fold information is missing after merge.")

print("\nFold assignment counts:")
print(data["fold"].value_counts().sort_index())

y = data.label.to_numpy()

p_original = data.probability_original.to_numpy()
p_balanced = data.probability_balanced.to_numpy()

pred_original = data.prediction_original.to_numpy()
pred_balanced = data.prediction_balanced.to_numpy()

correct_original = pred_original == y
correct_balanced = pred_balanced == y

print("=" * 72)
print("STEP 21X - STATISTICAL COMPARISON")
print("=" * 72)
print("Patients:", len(data))
print("Positive:", int(y.sum()))
print("Negative:", int((y == 0).sum()))
print("Bootstrap repetitions:", N_BOOTSTRAP)

# ============================================================
# 2. PAIRED METRIC DIFFERENCES
# ============================================================

def metric_values(indices):
    yy = y[indices]

    po = p_original[indices]
    pb = p_balanced[indices]

    ho = pred_original[indices]
    hb = pred_balanced[indices]

    return {
        "AUC": (
            roc_auc_score(yy, pb) -
            roc_auc_score(yy, po)
        ),
        "Accuracy": (
            accuracy_score(yy, hb) -
            accuracy_score(yy, ho)
        ),
        "Balanced_accuracy": (
            balanced_accuracy_score(yy, hb) -
            balanced_accuracy_score(yy, ho)
        ),
        "Sensitivity": (
            recall_score(yy, hb, zero_division=0) -
            recall_score(yy, ho, zero_division=0)
        ),
        "Specificity": (
            confusion_matrix(yy, hb, labels=[0, 1])[0, 0] /
            max((yy == 0).sum(), 1)
            -
            confusion_matrix(yy, ho, labels=[0, 1])[0, 0] /
            max((yy == 0).sum(), 1)
        ),
        "F1": (
            f1_score(yy, hb, zero_division=0) -
            f1_score(yy, ho, zero_division=0)
        ),
        "PR_AUC": (
            average_precision_score(yy, pb) -
            average_precision_score(yy, po)
        ),
        "Brier": (
            brier_score_loss(yy, pb) -
            brier_score_loss(yy, po)
        ),
        "LogLoss": (
            log_loss(yy, pb, labels=[0, 1]) -
            log_loss(yy, po, labels=[0, 1])
        )
    }

all_indices = np.arange(len(y))
observed = metric_values(all_indices)

rng = np.random.default_rng(SEED)

positive_indices = np.where(y == 1)[0]
negative_indices = np.where(y == 0)[0]

bootstrap_results = {key: [] for key in observed}

for _ in range(N_BOOTSTRAP):
    # Stratified paired bootstrap:
    # both models use the exact same resampled patients.
    sample_pos = rng.choice(
        positive_indices,
        size=len(positive_indices),
        replace=True
    )

    sample_neg = rng.choice(
        negative_indices,
        size=len(negative_indices),
        replace=True
    )

    indices = np.concatenate([sample_pos, sample_neg])

    values = metric_values(indices)

    for key, value in values.items():
        bootstrap_results[key].append(value)

rows = []

for metric, difference in observed.items():
    values = np.asarray(bootstrap_results[metric])

    low, high = np.percentile(values, [2.5, 97.5])

    rows.append({
        "metric": metric,
        "original_value": (
            observed[metric] * 0
        ),
        "difference_balanced_minus_original": difference,
        "bootstrap_ci_low": low,
        "bootstrap_ci_high": high,
        "ci_excludes_zero": bool(low > 0 or high < 0)
    })

# Add actual original and balanced values separately.
def full_metrics(prob, pred):
    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "AUC": roc_auc_score(y, prob),
        "Accuracy": accuracy_score(y, pred),
        "Balanced_accuracy": balanced_accuracy_score(y, pred),
        "Sensitivity": recall_score(y, pred, zero_division=0),
        "Specificity": tn / max(tn + fp, 1),
        "F1": f1_score(y, pred, zero_division=0),
        "PR_AUC": average_precision_score(y, prob),
        "Brier": brier_score_loss(y, prob),
        "LogLoss": log_loss(y, prob, labels=[0, 1])
    }

original_metrics = full_metrics(p_original, pred_original)
balanced_metrics = full_metrics(p_balanced, pred_balanced)

for row in rows:
    key = row["metric"]
    row["original_value"] = original_metrics[key]
    row["balanced_value"] = balanced_metrics[key]

difference_table = pd.DataFrame(rows)

difference_table.to_csv(
    OUT / "step21x_paired_bootstrap_differences.csv",
    index=False
)

print("\n=== PAIRED BOOTSTRAP DIFFERENCES ===")
print(difference_table.to_string(index=False))

# ============================================================
# 3. MCNEMAR EXACT TEST
# ============================================================

# b: original correct, balanced wrong
# c: original wrong, balanced correct

b = int((correct_original & ~correct_balanced).sum())
c = int((~correct_original & correct_balanced).sum())

discordant = b + c

if discordant:
    mcnemar_p = binomtest(
        c,
        discordant,
        p=0.5,
        alternative="two-sided"
    ).pvalue
else:
    mcnemar_p = 1.0

mcnemar = pd.DataFrame([{
    "original_correct_balanced_wrong": b,
    "original_wrong_balanced_correct": c,
    "discordant_patients": discordant,
    "exact_mcnemar_p": mcnemar_p
}])

mcnemar.to_csv(
    OUT / "step21x_mcnemar_test.csv",
    index=False
)

print("\n=== MCNEMAR EXACT TEST ===")
print(mcnemar.to_string(index=False))

# ============================================================
# 4. PATIENT-LEVEL TRANSITIONS
# ============================================================

def transition(row):
    o = row.prediction_original
    z = row.prediction_balanced
    label = row.label

    if o == z == label:
        return "Both correct"

    if o == z and o != label:
        return "Both wrong"

    if o == label and z != label:
        return "Original correct, balanced wrong"

    if o != label and z == label:
        return "Original wrong, balanced correct"

    return "Other"

data["transition"] = data.apply(transition, axis=1)

transition_table = (
    data.groupby(["label", "transition"])
    .size()
    .reset_index(name="patients")
)

transition_table.to_csv(
    OUT / "step21x_patient_transitions.csv",
    index=False
)

data.to_csv(
    OUT / "step21x_patient_level_details.csv",
    index=False
)

print("\n=== PATIENT TRANSITIONS ===")
print(
    data["transition"].value_counts().to_string()
)

# ============================================================
# 5. CLASS-SPECIFIC PROBABILITY ANALYSIS
# ============================================================

probability_rows = []

for label, class_name in [(0, "Negative"), (1, "Positive")]:
    mask = y == label

    for model_name, probabilities in [
        ("Original AAM-MIL", p_original),
        ("Balanced AAM-MIL", p_balanced)
    ]:
        values = probabilities[mask]

        probability_rows.append({
            "class": class_name,
            "model": model_name,
            "patients": len(values),
            "mean_positive_probability": values.mean(),
            "median_positive_probability": np.median(values),
            "std_positive_probability": values.std(),
            "minimum": values.min(),
            "maximum": values.max(),
            "predicted_positive_at_0.5": int(
                (values >= THRESHOLD).sum()
            )
        })

probability_table = pd.DataFrame(probability_rows)

probability_table.to_csv(
    OUT / "step21x_class_probability_analysis.csv",
    index=False
)

print("\n=== CLASS-SPECIFIC PROBABILITY ANALYSIS ===")
print(probability_table.to_string(index=False))

# ============================================================
# 6. FOLD-WISE COMPARISON
# ============================================================

fold_rows = []

for fold in sorted(data.fold.unique()):
    g = data[data.fold == fold]

    yy = g.label.to_numpy()

    for model_name, prob_col, pred_col in [
        (
            "Original AAM-MIL",
            "probability_original",
            "prediction_original"
        ),
        (
            "Balanced AAM-MIL",
            "probability_balanced",
            "prediction_balanced"
        )
    ]:
        pp = g[prob_col].to_numpy()
        hh = g[pred_col].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            yy, hh, labels=[0, 1]
        ).ravel()

        fold_rows.append({
            "fold": int(fold),
            "model": model_name,
            "patients": len(g),
            "positive": int((yy == 1).sum()),
            "negative": int((yy == 0).sum()),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "accuracy": accuracy_score(yy, hh),
            "sensitivity": recall_score(
                yy, hh, zero_division=0
            ),
            "specificity": tn / max(tn + fp, 1),
            "balanced_accuracy": balanced_accuracy_score(yy, hh),
            "ROC_AUC": (
                roc_auc_score(yy, pp)
                if len(np.unique(yy)) == 2 else np.nan
            )
        })

fold_table = pd.DataFrame(fold_rows)

fold_table.to_csv(
    OUT / "step21x_fold_comparison.csv",
    index=False
)

print("\n=== FOLD-WISE COMPARISON ===")
print(fold_table.to_string(index=False))

# ============================================================
# 7. FINAL SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "model": "Original AAM-MIL",
        **original_metrics
    },
    {
        "model": "Balanced AAM-MIL",
        **balanced_metrics
    }
])

summary.to_csv(
    OUT / "step21x_final_metric_summary.csv",
    index=False
)

print("\n=== FINAL METRICS ===")
print(summary.to_string(index=False))

print("\n=== KEY STATISTICAL FINDINGS ===")
print("AUC difference:", round(observed["AUC"], 6))
print(
    "AUC bootstrap 95% CI:",
    difference_table.loc[
        difference_table.metric == "AUC",
        ["bootstrap_ci_low", "bootstrap_ci_high"]
    ].to_numpy().round(6).tolist()
)
print("McNemar exact p-value:", round(mcnemar_p, 6))
print("Original correct / balanced wrong:", b)
print("Original wrong / balanced correct:", c)

print("\nAll reports saved to:")
print(OUT)

print("\nSTEP 21X COMPLETED SUCCESSFULLY")