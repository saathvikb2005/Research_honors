from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import torch


# ============================================================
# STEP 20G-B
# ECD-MIL CHECKPOINT AND PROBABILITY BEHAVIOUR DIAGNOSTICS
# Read-only investigation
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

TRAIN_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20d_ecd_mil_training"
)

OOF_FILE = TRAIN_DIR / "ecd_mil_oof_predictions.csv"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20g_b_probability_checkpoint_diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except Exception:
        return None


def write_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def print_section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def summarize_series(series):
    s = pd.to_numeric(series, errors="coerce").dropna()

    if len(s) == 0:
        return {}

    return {
        "count": int(len(s)),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "q25": float(s.quantile(0.25)),
        "median": float(s.median()),
        "q75": float(s.quantile(0.75)),
        "max": float(s.max()),
    }


# ============================================================
# 2. LOAD OOF PREDICTIONS
# ============================================================

print_section("20G-B | OOF DATA VALIDATION")

if not OOF_FILE.exists():
    raise FileNotFoundError(f"OOF file not found: {OOF_FILE}")

df = pd.read_csv(OOF_FILE)

required_columns = [
    "fold",
    "patient_id",
    "cohort",
    "label",
    "predicted_label",
    "probability_negative",
    "probability_positive",
    "alpha_negative",
    "alpha_positive",
    "total_evidence",
    "insufficiency",
    "conflict",
    "raw_jsd",
    "attention_entropy",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required OOF columns: {missing}")

if df["patient_id"].nunique() != len(df):
    raise ValueError("Duplicate patient IDs detected in OOF predictions.")

if len(df) != 122:
    warnings.warn(f"Expected 122 OOF patients; found {len(df)}.")

print(f"OOF rows       : {len(df)}")
print(f"Unique patients: {df['patient_id'].nunique()}")
print(f"Positive cases : {(df['label'] == 1).sum()}")
print(f"Negative cases : {(df['label'] == 0).sum()}")
print(f"Folds          : {sorted(df['fold'].unique().tolist())}")


# ============================================================
# 3. DIRICHLET ALPHA AND PROBABILITY ANALYSIS
# ============================================================

print_section("DIRICHLET AND PROBABILITY DISTRIBUTIONS")

distribution_rows = []

features = [
    "probability_positive",
    "probability_negative",
    "alpha_positive",
    "alpha_negative",
    "total_evidence",
    "insufficiency",
    "conflict",
    "raw_jsd",
    "attention_entropy",
]

for fold in sorted(df["fold"].unique()):

    fold_df = df[df["fold"] == fold]

    for label in [0, 1]:

        subset = fold_df[fold_df["label"] == label]

        for feature in features:

            stats = summarize_series(subset[feature])

            if not stats:
                continue

            distribution_rows.append({
                "fold": int(fold),
                "true_label": int(label),
                "class_name": "Positive" if label == 1 else "Negative",
                "feature": feature,
                **stats,
            })

distribution_df = pd.DataFrame(distribution_rows)

distribution_df.to_csv(
    OUTPUT_DIR / "fold_class_distribution_summary.csv",
    index=False
)

print(
    distribution_df[
        (distribution_df["feature"] == "probability_positive")
    ].to_string(index=False)
)


# ============================================================
# 4. CHECK DIRICHLET PROBABILITY CONSISTENCY
# ============================================================

print_section("DIRICHLET CONSISTENCY CHECK")

alpha_sum = df["alpha_positive"] + df["alpha_negative"]

calculated_probability = (
    df["alpha_positive"] / alpha_sum
)

probability_difference = (
    calculated_probability - df["probability_positive"]
).abs()

evidence_difference = (
    (df["alpha_positive"] - 1)
    + (df["alpha_negative"] - 1)
    - df["total_evidence"]
).abs()

consistency = {
    "maximum_probability_difference": float(
        probability_difference.max()
    ),
    "mean_probability_difference": float(
        probability_difference.mean()
    ),
    "maximum_evidence_difference": float(
        evidence_difference.max()
    ),
    "mean_evidence_difference": float(
        evidence_difference.mean()
    ),
    "probability_consistency_pass": bool(
        probability_difference.max() < 1e-5
    ),
    "evidence_consistency_pass": bool(
        evidence_difference.max() < 1e-4
    ),
}

print(json.dumps(consistency, indent=4))

write_json(
    consistency,
    OUTPUT_DIR / "dirichlet_consistency.json"
)


# ============================================================
# 5. FOLD-WISE RANKING AND THRESHOLD ANALYSIS
# ============================================================

print_section("FOLD-WISE PROBABILITY RANKING")

ranking_rows = []

for fold in sorted(df["fold"].unique()):

    subset = df[df["fold"] == fold].copy()

    positive = subset.loc[
        subset["label"] == 1,
        "probability_positive"
    ]

    negative = subset.loc[
        subset["label"] == 0,
        "probability_positive"
    ]

    if len(positive) == 0 or len(negative) == 0:
        continue

    min_positive = float(positive.min())
    max_negative = float(negative.max())

    ranking_rows.append({
        "fold": int(fold),
        "positive_count": int(len(positive)),
        "negative_count": int(len(negative)),
        "positive_mean": float(positive.mean()),
        "negative_mean": float(negative.mean()),
        "positive_median": float(positive.median()),
        "negative_median": float(negative.median()),
        "positive_min": min_positive,
        "positive_max": float(positive.max()),
        "negative_min": float(negative.min()),
        "negative_max": max_negative,
        "all_positive_above_all_negative": bool(
            min_positive > max_negative
        ),
        "positive_cases_below_0_5": int((positive < 0.5).sum()),
        "negative_cases_above_0_5": int((negative >= 0.5).sum()),
        "minimum_positive_minus_maximum_negative": (
            min_positive - max_negative
        ),
    })

ranking_df = pd.DataFrame(ranking_rows)

ranking_df.to_csv(
    OUTPUT_DIR / "fold_probability_ranking.csv",
    index=False
)

print(ranking_df.to_string(index=False))


# ============================================================
# 6. TOTAL EVIDENCE AND POSITIVE PROBABILITY RELATIONSHIP
# ============================================================

print_section("TOTAL EVIDENCE AND PROBABILITY RELATIONSHIP")

correlation_rows = []

for fold in sorted(df["fold"].unique()):

    subset = df[df["fold"] == fold]

    for feature in [
        "total_evidence",
        "alpha_positive",
        "alpha_negative",
        "insufficiency",
    ]:

        rho = subset[
            [feature, "probability_positive"]
        ].corr(method="spearman").iloc[0, 1]

        correlation_rows.append({
            "fold": int(fold),
            "feature": feature,
            "spearman_correlation_with_positive_probability": (
                safe_float(rho)
            ),
        })

correlation_df = pd.DataFrame(correlation_rows)

correlation_df.to_csv(
    OUTPUT_DIR / "evidence_probability_correlations.csv",
    index=False
)

print(correlation_df.to_string(index=False))


# ============================================================
# 7. PATIENT-LEVEL ERROR ANALYSIS
# ============================================================

print_section("FALSE NEGATIVE AND FALSE POSITIVE DIRICHLET ANALYSIS")

df["error_type"] = "Correct"

df.loc[
    (df["label"] == 1) & (df["predicted_label"] == 0),
    "error_type"
] = "False Negative"

df.loc[
    (df["label"] == 0) & (df["predicted_label"] == 1),
    "error_type"
] = "False Positive"

error_rows = []

for error_type in [
    "Correct",
    "False Negative",
    "False Positive",
]:

    subset = df[df["error_type"] == error_type]

    if len(subset) == 0:
        continue

    for feature in [
        "probability_positive",
        "alpha_positive",
        "alpha_negative",
        "total_evidence",
        "insufficiency",
        "conflict",
        "attention_entropy",
    ]:

        stats = summarize_series(subset[feature])

        error_rows.append({
            "error_type": error_type,
            "feature": feature,
            **stats,
        })

error_summary = pd.DataFrame(error_rows)

error_summary.to_csv(
    OUTPUT_DIR / "error_group_dirichlet_summary.csv",
    index=False
)

print(error_summary.to_string(index=False))


# ============================================================
# 8. CHECKPOINT STRUCTURE INSPECTION
# ============================================================

print_section("CHECKPOINT STRUCTURE INSPECTION")

checkpoint_rows = []


def inspect_checkpoint(path, fold, checkpoint_type):

    record = {
        "fold": fold,
        "checkpoint_type": checkpoint_type,
        "path": str(path),
        "exists": path.exists(),
        "load_success": False,
        "top_level_type": None,
        "top_level_keys": None,
        "state_dict_candidates": None,
        "tensor_count": None,
        "total_tensor_parameters": None,
        "error": None,
    }

    if not path.exists():
        record["error"] = "File not found"
        return record, None

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        record["load_success"] = True
        record["top_level_type"] = type(checkpoint).__name__

        if isinstance(checkpoint, dict):

            record["top_level_keys"] = list(
                checkpoint.keys()
            )

            state_candidates = {}

            for key, value in checkpoint.items():

                if isinstance(value, dict):

                    tensor_items = {
                        k: v
                        for k, v in value.items()
                        if torch.is_tensor(v)
                    }

                    if len(tensor_items) > 0:

                        state_candidates[key] = tensor_items

                elif torch.is_tensor(value):

                    state_candidates.setdefault(
                        "__top_level_tensors__",
                        {}
                    )[key] = value

            record["state_dict_candidates"] = list(
                state_candidates.keys()
            )

            all_tensors = []

            for candidate in state_candidates.values():
                all_tensors.extend(candidate.values())

            record["tensor_count"] = len(all_tensors)

            record["total_tensor_parameters"] = int(
                sum(t.numel() for t in all_tensors)
            )

            return record, state_candidates

        return record, None

    except Exception as exc:

        record["error"] = (
            f"{type(exc).__name__}: {str(exc)}"
        )

        return record, None


checkpoint_objects = {}

for fold in range(1, 6):

    fold_dir = TRAIN_DIR / f"fold_{fold}"

    best_path = fold_dir / "best_model.pt"
    last_path = fold_dir / "last_training_state.pt"

    for checkpoint_type, path in [
        ("best_model", best_path),
        ("last_training_state", last_path),
    ]:

        record, candidates = inspect_checkpoint(
            path,
            fold,
            checkpoint_type
        )

        checkpoint_rows.append(record)

        if candidates is not None:

            checkpoint_objects[
                (fold, checkpoint_type)
            ] = candidates

        print(
            f"Fold {fold} | {checkpoint_type}: "
            f"exists={record['exists']}, "
            f"loaded={record['load_success']}, "
            f"keys={record['top_level_keys']}, "
            f"candidates={record['state_dict_candidates']}, "
            f"error={record['error']}"
        )


checkpoint_df = pd.DataFrame(checkpoint_rows)

checkpoint_df.to_csv(
    OUTPUT_DIR / "checkpoint_structure_inventory.csv",
    index=False
)


# ============================================================
# 9. COMPARE BEST AND LAST MODEL STATE DICTIONARIES
# ============================================================

print_section("BEST VS LAST CHECKPOINT PARAMETER COMPARISON")

comparison_rows = []


def identify_model_state(candidates):

    if not candidates:
        return None, None

    preferred_names = [
        "model_state_dict",
        "state_dict",
        "model",
        "model_state",
    ]

    for name in preferred_names:

        if name in candidates:

            return name, candidates[name]

    # If only one candidate exists, use it.
    if len(candidates) == 1:

        name = list(candidates.keys())[0]

        return name, candidates[name]

    return None, None


for fold in range(1, 6):

    best_candidates = checkpoint_objects.get(
        (fold, "best_model")
    )

    last_candidates = checkpoint_objects.get(
        (fold, "last_training_state")
    )

    if best_candidates is None or last_candidates is None:

        comparison_rows.append({
            "fold": fold,
            "status": "CHECKPOINT_UNAVAILABLE",
        })

        continue

    best_name, best_state = identify_model_state(
        best_candidates
    )

    last_name, last_state = identify_model_state(
        last_candidates
    )

    if best_state is None or last_state is None:

        comparison_rows.append({
            "fold": fold,
            "status": "MODEL_STATE_NOT_IDENTIFIED",
            "best_candidates": list(best_candidates.keys()),
            "last_candidates": list(last_candidates.keys()),
        })

        continue

    common_keys = sorted(
        set(best_state.keys()) & set(last_state.keys())
    )

    comparable_keys = []

    differences = []
    best_norms = []

    for key in common_keys:

        a = best_state[key]
        b = last_state[key]

        if not torch.is_tensor(a) or not torch.is_tensor(b):
            continue

        if a.shape != b.shape:
            continue

        if not (a.is_floating_point() or a.is_complex()):
            continue

        a = a.detach().float()
        b = b.detach().float()

        diff_norm = torch.linalg.vector_norm(a - b).item()
        best_norm = torch.linalg.vector_norm(a).item()

        differences.append(diff_norm)
        best_norms.append(best_norm)
        comparable_keys.append(key)

    total_diff_sq = sum(x * x for x in differences)
    total_best_sq = sum(x * x for x in best_norms)

    relative_difference = (
        np.sqrt(total_diff_sq)
        / max(np.sqrt(total_best_sq), 1e-12)
    )

    comparison_rows.append({
        "fold": fold,
        "status": "COMPARED",
        "best_state_candidate": best_name,
        "last_state_candidate": last_name,
        "best_tensor_count": len(best_state),
        "last_tensor_count": len(last_state),
        "common_tensor_count": len(comparable_keys),
        "changed_tensor_count": int(
            sum(x > 0 for x in differences)
        ),
        "relative_parameter_difference": float(
            relative_difference
        ),
    })


comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    OUTPUT_DIR / "best_vs_last_parameter_comparison.csv",
    index=False
)

print(comparison_df.to_string(index=False))


# ============================================================
# 10. FOLD 4 AND 5 PATIENT-LEVEL DETAILS
# ============================================================

print_section("FOLD 4 AND FOLD 5 PATIENT-LEVEL DETAILS")

selected = df[df["fold"].isin([4, 5])].copy()

selected = selected.sort_values(
    ["fold", "label", "probability_positive"],
    ascending=[True, False, False]
)

detail_columns = [
    "fold",
    "patient_id",
    "cohort",
    "label",
    "predicted_label",
    "probability_positive",
    "alpha_positive",
    "alpha_negative",
    "total_evidence",
    "insufficiency",
    "conflict",
    "attention_entropy",
    "error_type",
]

selected[detail_columns].to_csv(
    OUTPUT_DIR / "fold4_fold5_patient_details.csv",
    index=False
)

print(selected[detail_columns].to_string(index=False))


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

summary = {
    "step": "20G-B",
    "description": (
        "Read-only checkpoint and probability behaviour diagnostics"
    ),
    "device": str(DEVICE),
    "oof_rows": int(len(df)),
    "unique_patients": int(df["patient_id"].nunique()),
    "probability_consistency": consistency,
    "fold_ranking": ranking_rows,
    "checkpoint_inventory": checkpoint_rows,
    "best_vs_last_comparison": comparison_rows,
    "important_note": (
        "Parameter differences do not establish which checkpoint "
        "generalizes better. Last-checkpoint inference has not been "
        "performed by this script."
    ),
}

write_json(
    summary,
    OUTPUT_DIR / "step20gb_final_summary.json"
)


# ============================================================
# 12. FINAL STATUS
# ============================================================

print_section("STEP 20G-B COMPLETED")

print(f"Output directory:\n{OUTPUT_DIR}")

print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.iterdir()):
    if path.is_file():
        print(f" - {path.name}")

print("\nNo model weights, OOF predictions, folds, or existing results")
print("were modified.")

print("\nIMPORTANT:")
print("This step inspects checkpoint structures and parameter changes.")
print("It does not yet run last-checkpoint inference.")