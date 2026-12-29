
from pathlib import Path
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision.models import resnet18
from sklearn.metrics import roc_auc_score


# ============================================================
# STEP 12: MC DROPOUT UNCERTAINTY ESTIMATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

STEP07_DIR = (
    ROOT / "results" / "model_development"
    / "step07_dataset_index"
)

STEP09_DIR = (
    ROOT / "results" / "model_development"
    / "step09_model1_training"
)

STEP10_DIR = (
    ROOT / "results" / "model_development"
    / "step10_oof_audit"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step12_mc_dropout_uncertainty"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OOF_PATH = STEP10_DIR / "all_122_oof_predictions.csv"

PATIENT_INDEX_PATH = (
    STEP07_DIR / "patient_dataset_index.csv"
)

SEED = 42
MC_PASSES = 30
INFERENCE_CHUNK_SIZE = 2

FEATURE_DIM = 512
ATTENTION_DIM = 128
DROPOUT = 0.25

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# MODEL ARCHITECTURE — SAME AS STEP 09
# ============================================================

class ResNet18SliceEncoder(nn.Module):

    def __init__(self, dropout=0.25):
        super().__init__()

        backbone = resnet18(weights=None)

        backbone.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.encoder = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        x = self.encoder(x)
        x = torch.flatten(x, 1)

        return self.dropout(x)


class GatedAttentionMIL(nn.Module):

    def __init__(
        self,
        feature_dim=512,
        attention_dim=128
    ):
        super().__init__()

        self.tanh_layer = nn.Linear(
            feature_dim,
            attention_dim
        )

        self.sigmoid_layer = nn.Linear(
            feature_dim,
            attention_dim
        )

        self.score_layer = nn.Linear(
            attention_dim,
            1
        )

    def forward(self, features):

        a = torch.tanh(
            self.tanh_layer(features)
        )

        b = torch.sigmoid(
            self.sigmoid_layer(features)
        )

        scores = self.score_layer(
            a * b
        ).squeeze(-1)

        weights = torch.softmax(
            scores,
            dim=0
        )

        patient_features = torch.sum(
            weights.unsqueeze(-1) * features,
            dim=0
        )

        return patient_features, weights


class ResNet18AttentionMIL(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = ResNet18SliceEncoder(
            DROPOUT
        )

        self.attention = GatedAttentionMIL(
            FEATURE_DIM,
            ATTENTION_DIM
        )

        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(FEATURE_DIM, 1)
        )

    def forward(self, bag, chunk_size):

        feature_chunks = []

        for start in range(
            0,
            bag.shape[0],
            chunk_size
        ):

            end = min(
                start + chunk_size,
                bag.shape[0]
            )

            features = self.encoder(
                bag[start:end]
            )

            feature_chunks.append(features)

        features = torch.cat(
            feature_chunks,
            dim=0
        )

        patient_features, attention = (
            self.attention(features)
        )

        logit = self.classifier(
            patient_features.unsqueeze(0)
        ).squeeze()

        return logit, attention


# ============================================================
# LOAD PATIENT BAG
# ============================================================

def load_bag(row):

    path = Path(row["bag_path"])

    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        bag = data[
            str(row["bag_key"])
        ].astype(np.float32)

    if bag.ndim != 4:
        raise ValueError(
            f"Invalid bag dimensions: {row['patient_id']}"
        )

    if bag.shape[1:] != (1, 224, 224):
        raise ValueError(
            f"Unexpected bag shape: {bag.shape}"
        )

    if not np.isfinite(bag).all():
        raise ValueError(
            f"Non-finite bag: {row['patient_id']}"
        )

    return torch.from_numpy(bag)


# ============================================================
# ENABLE MC DROPOUT ONLY
# ============================================================

def enable_mc_dropout(model):

    # Keep the model in evaluation mode.
    model.eval()

    # Activate only dropout modules.
    # BatchNorm remains in evaluation mode.
    for module in model.modules():

        if isinstance(module, nn.Dropout):
            module.train()


# ============================================================
# UNCERTAINTY FUNCTIONS
# ============================================================

def binary_entropy(probabilities):

    probabilities = np.clip(
        probabilities,
        1e-10,
        1 - 1e-10
    )

    return -(
        probabilities * np.log(probabilities)
        +
        (1 - probabilities)
        * np.log(1 - probabilities)
    )


def calculate_uncertainty(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    predictive_mean = float(
        probabilities.mean()
    )

    predictive_variance = float(
        probabilities.var(ddof=1)
    )

    predictive_entropy = float(
        binary_entropy(
            np.array([predictive_mean])
        )[0]
    )

    expected_entropy = float(
        binary_entropy(probabilities).mean()
    )

    mutual_information = float(
        predictive_entropy - expected_entropy
    )

    mutual_information = max(
        0.0,
        mutual_information
    )

    return {
        "predictive_mean": predictive_mean,
        "predictive_variance": predictive_variance,
        "predictive_std": float(
            np.sqrt(predictive_variance)
        ),
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
        "minimum_probability": float(
            probabilities.min()
        ),
        "maximum_probability": float(
            probabilities.max()
        )
    }


# ============================================================
# MC DROPOUT INFERENCE
# ============================================================

def run_mc_dropout(model, bag):

    enable_mc_dropout(model)

    bag = bag.to(DEVICE)

    probabilities = []

    with torch.inference_mode():

        for _ in range(MC_PASSES):

            logit, _ = model(
                bag,
                INFERENCE_CHUNK_SIZE
            )

            probability = torch.sigmoid(
                logit
            ).item()

            probabilities.append(
                float(probability)
            )

    return np.asarray(
        probabilities,
        dtype=np.float64
    )


# ============================================================
# RISK-COVERAGE CURVE
# ============================================================

def calculate_risk_coverage(
    labels,
    predictions,
    uncertainty
):

    labels = np.asarray(
        labels,
        dtype=int
    )

    predictions = np.asarray(
        predictions,
        dtype=int
    )

    uncertainty = np.asarray(
        uncertainty,
        dtype=float
    )

    errors = (
        labels != predictions
    ).astype(int)

    # Low uncertainty is retained first.
    order = np.argsort(uncertainty)

    sorted_errors = errors[order]

    total = len(labels)

    rows = []

    for retained in range(1, total + 1):

        selected_errors = sorted_errors[:retained]

        coverage = retained / total

        risk = float(
            selected_errors.mean()
        )

        rows.append({
            "retained_patients": retained,
            "coverage": coverage,
            "risk": risk,
            "accuracy": 1.0 - risk,
            "uncertainty_cutoff": float(
                uncertainty[order[retained - 1]]
            )
        })

    curve = pd.DataFrame(rows)

    aurc = float(
        np.trapezoid(
            curve["risk"].to_numpy(),
            curve["coverage"].to_numpy()
        )
    )

    return curve, aurc


# ============================================================
# LOAD OOF PREDICTIONS AND ORIGINAL PATIENT INDEX
# ============================================================

print("=" * 72)
print("STEP 12: MC DROPOUT UNCERTAINTY")
print("=" * 72)

if not OOF_PATH.exists():
    raise FileNotFoundError(OOF_PATH)

if not PATIENT_INDEX_PATH.exists():
    raise FileNotFoundError(PATIENT_INDEX_PATH)

oof = pd.read_csv(OOF_PATH)

patient_index = pd.read_csv(
    PATIENT_INDEX_PATH
)

required_oof_columns = {
    "patient_id",
    "cohort",
    "label",
    "prediction",
    "probability",
    "fold"
}

required_index_columns = {
    "patient_id",
    "bag_path",
    "bag_key"
}

missing_oof = (
    required_oof_columns - set(oof.columns)
)

missing_index = (
    required_index_columns - set(patient_index.columns)
)

if missing_oof:
    raise ValueError(
        f"Missing OOF columns: {missing_oof}"
    )

if missing_index:
    raise ValueError(
        f"Missing patient index columns: {missing_index}"
    )

if len(oof) != 122:
    raise ValueError("Expected 122 OOF predictions.")

if oof["patient_id"].nunique() != 122:
    raise ValueError("Duplicate OOF patient IDs.")

if patient_index["patient_id"].nunique() != 122:
    raise ValueError("Duplicate patient index IDs.")

# Attach bag paths and keys.
oof = oof.merge(
    patient_index[
        ["patient_id", "bag_path", "bag_key"]
    ],
    on="patient_id",
    how="left",
    validate="one_to_one"
)

if oof["bag_path"].isna().any():
    raise ValueError("Missing bag paths after merge.")

if oof["bag_key"].isna().any():
    raise ValueError("Missing bag keys after merge.")

# Verify original bag files.
missing_bags = [
    path
    for path in oof["bag_path"]
    if not Path(path).exists()
]

if missing_bags:
    raise FileNotFoundError(
        f"Missing bag files: {len(missing_bags)}"
    )

print("OOF predictions:", len(oof))
print("Patient bags matched:", len(oof))
print("All patient bag files verified.")
print("MC passes per patient:", MC_PASSES)
print("Device:", DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# VERIFY ORIGINAL OOF PREDICTION COLUMNS
# ============================================================

oof["label"] = oof["label"].astype(int)
oof["prediction"] = oof["prediction"].astype(int)

if not oof["label"].isin([0, 1]).all():
    raise ValueError("Invalid original labels.")

if not oof["prediction"].isin([0, 1]).all():
    raise ValueError("Invalid original predictions.")

if not oof["probability"].between(0, 1).all():
    raise ValueError("Invalid original probabilities.")

if not oof["fold"].isin([1, 2, 3, 4, 5]).all():
    raise ValueError("Invalid fold numbers.")


# ============================================================
# PROCESS FIVE FOLDS
# ============================================================

all_results = []

start_time = time.time()

for fold_number in range(1, 6):

    print("\n" + "=" * 72)
    print(f"FOLD {fold_number}")
    print("=" * 72)

    fold_data = oof[
        oof["fold"] == fold_number
    ].copy()

    if len(fold_data) == 0:
        raise ValueError(
            f"No patients in fold {fold_number}"
        )

    checkpoint_path = (
        STEP09_DIR
        / f"fold_{fold_number}"
        / "best_model.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if checkpoint["fold"] != fold_number:
        raise ValueError(
            "Checkpoint fold mismatch."
        )

    model = ResNet18AttentionMIL().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Checkpoint best epoch:",
        checkpoint["best_epoch"]
    )

    fold_results = []

    for index, row in fold_data.iterrows():

        bag = load_bag(row)

        mc_probabilities = run_mc_dropout(
            model,
            bag
        )

        uncertainty = calculate_uncertainty(
            mc_probabilities
        )

        mc_prediction = int(
            uncertainty["predictive_mean"] >= 0.5
        )

        result = {
            "patient_id": row["patient_id"],
            "cohort": row["cohort"],
            "fold": fold_number,
            "label": int(row["label"]),
            "original_prediction": int(
                row["prediction"]
            ),
            "original_probability": float(
                row["probability"]
            ),
            "mc_prediction": mc_prediction,
            **uncertainty
        }

        fold_results.append(result)

        del bag

        if (
            len(fold_results) % 5 == 0
            or len(fold_results) == len(fold_data)
        ):

            print(
                f"Processed "
                f"{len(fold_results)}/{len(fold_data)} "
                f"patients"
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fold_df = pd.DataFrame(
        fold_results
    )

    fold_dir = OUTPUT_DIR / f"fold_{fold_number}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fold_df.to_csv(
        fold_dir / "mc_dropout_predictions.csv",
        index=False
    )

    all_results.append(fold_df)

    del model
    del checkpoint

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"Fold {fold_number} completed."
    )


# ============================================================
# CONSOLIDATE RESULTS
# ============================================================

results = pd.concat(
    all_results,
    ignore_index=True
)

if len(results) != 122:
    raise ValueError(
        "Expected 122 uncertainty predictions."
    )

if results["patient_id"].nunique() != 122:
    raise ValueError(
        "Duplicate uncertainty predictions."
    )

results = results.sort_values(
    ["fold", "patient_id"]
).reset_index(drop=True)

results["original_correct"] = (
    results["label"]
    == results["original_prediction"]
)

results["mc_correct"] = (
    results["label"]
    == results["mc_prediction"]
)

results["original_error"] = (
    ~results["original_correct"]
).astype(int)

results["mc_error"] = (
    ~results["mc_correct"]
).astype(int)

results.to_csv(
    OUTPUT_DIR / "all_122_mc_dropout_predictions.csv",
    index=False
)


# ============================================================
# VERIFY MC MEAN AGAINST ORIGINAL PROBABILITIES
# ============================================================

# Dropout sampling changes the predictions. Therefore, the
# MC mean is not expected to equal the original deterministic
# probability. We report their difference rather than
# treating it as an error.

results["absolute_mc_mean_difference"] = np.abs(
    results["predictive_mean"]
    - results["original_probability"]
)

mc_comparison_summary = {
    "mean_absolute_difference": float(
        results["absolute_mc_mean_difference"].mean()
    ),
    "median_absolute_difference": float(
        results["absolute_mc_mean_difference"].median()
    ),
    "maximum_absolute_difference": float(
        results["absolute_mc_mean_difference"].max()
    )
}


# ============================================================
# CORRECT VS INCORRECT UNCERTAINTY
# ============================================================

uncertainty_columns = [
    "predictive_variance",
    "predictive_std",
    "predictive_entropy",
    "expected_entropy",
    "mutual_information"
]

comparison_rows = []

for column in uncertainty_columns:

    correct_values = results.loc[
        results["original_correct"],
        column
    ]

    incorrect_values = results.loc[
        ~results["original_correct"],
        column
    ]

    comparison_rows.append({
        "uncertainty_measure": column,
        "correct_count": int(
            len(correct_values)
        ),
        "incorrect_count": int(
            len(incorrect_values)
        ),
        "correct_mean": float(
            correct_values.mean()
        ),
        "incorrect_mean": float(
            incorrect_values.mean()
        ),
        "correct_median": float(
            correct_values.median()
        ),
        "incorrect_median": float(
            incorrect_values.median()
        )
    })

uncertainty_comparison = pd.DataFrame(
    comparison_rows
)

uncertainty_comparison.to_csv(
    OUTPUT_DIR / "correct_vs_incorrect_uncertainty.csv",
    index=False
)


# ============================================================
# ERROR DETECTION AUROC
# ============================================================

error_detection = {}

for column in uncertainty_columns:

    auc = None

    if results["original_error"].nunique() == 2:

        auc = float(
            roc_auc_score(
                results["original_error"],
                results[column]
            )
        )

    error_detection[column] = auc


# ============================================================
# RISK-COVERAGE ANALYSIS
# ============================================================

risk_coverage_results = []

aurc_results = {}

for column in uncertainty_columns:

    curve, aurc = calculate_risk_coverage(
        labels=results["label"],
        predictions=results["original_prediction"],
        uncertainty=results[column]
    )

    curve["uncertainty_measure"] = column

    risk_coverage_results.append(curve)

    aurc_results[column] = aurc

risk_coverage_df = pd.concat(
    risk_coverage_results,
    ignore_index=True
)

risk_coverage_df.to_csv(
    OUTPUT_DIR / "risk_coverage_curves.csv",
    index=False
)


# ============================================================
# SELECTIVE PREDICTION SUMMARY
# ============================================================

selective_summary = []

for column in uncertainty_columns:

    curve = risk_coverage_df[
        risk_coverage_df["uncertainty_measure"] == column
    ].sort_values("coverage")

    for target_coverage in [
        1.00,
        0.90,
        0.80,
        0.70,
        0.50
    ]:

        selected = curve[
            curve["coverage"] <= target_coverage
        ]

        if len(selected) == 0:
            selected = curve.iloc[[0]]

        selected_row = selected.iloc[-1]

        selective_summary.append({
            "uncertainty_measure": column,
            "target_coverage": target_coverage,
            "actual_coverage": float(
                selected_row["coverage"]
            ),
            "retained_patients": int(
                selected_row["retained_patients"]
            ),
            "risk": float(
                selected_row["risk"]
            ),
            "accuracy": float(
                selected_row["accuracy"]
            )
        })

selective_df = pd.DataFrame(
    selective_summary
)

selective_df.to_csv(
    OUTPUT_DIR / "selective_prediction_summary.csv",
    index=False
)


# ============================================================
# FOLD-WISE SUMMARY
# ============================================================

fold_summaries = []

for fold_number in range(1, 6):

    data = results[
        results["fold"] == fold_number
    ]

    fold_summaries.append({
        "fold": fold_number,
        "patients": int(len(data)),
        "mean_predictive_variance": float(
            data["predictive_variance"].mean()
        ),
        "mean_predictive_entropy": float(
            data["predictive_entropy"].mean()
        ),
        "mean_mutual_information": float(
            data["mutual_information"].mean()
        ),
        "original_errors": int(
            data["original_error"].sum()
        ),
        "mc_errors": int(
            data["mc_error"].sum()
        )
    })

fold_summary_df = pd.DataFrame(
    fold_summaries
)

fold_summary_df.to_csv(
    OUTPUT_DIR / "fold_uncertainty_summary.csv",
    index=False
)


# ============================================================
# ERROR CASES
# ============================================================

error_cases = results[
    results["original_error"] == 1
].copy()

error_cases.to_csv(
    OUTPUT_DIR / "original_model_error_uncertainty.csv",
    index=False
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "step": "12",
    "status": "PASS",
    "method": "Monte Carlo Dropout",
    "model": "ResNet18 + Gated Attention MIL",
    "mc_passes": MC_PASSES,
    "dropout_probability": DROPOUT,
    "patients": int(len(results)),
    "original_errors": int(
        results["original_error"].sum()
    ),
    "mc_prediction_errors": int(
        results["mc_error"].sum()
    ),
    "mc_mean_comparison": mc_comparison_summary,
    "uncertainty_error_detection_auc": error_detection,
    "aurc": aurc_results,
    "mean_uncertainty": {
        column: float(
            results[column].mean()
        )
        for column in uncertainty_columns
    },
    "interpretation_warning": (
        "MC Dropout uncertainty is an approximate model "
        "uncertainty measure. It does not establish "
        "distribution-shift detection or clinical validity. "
        "The source-label confounding remains."
    ),
    "elapsed_seconds": round(
        time.time() - start_time,
        2
    )
}

with open(
    OUTPUT_DIR / "step12_mc_dropout_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# FINAL TERMINAL REPORT
# ============================================================

print("\n" + "=" * 72)
print("STEP 12 FINAL SUMMARY")
print("=" * 72)

print("\nCorrect vs incorrect uncertainty:")

print(
    uncertainty_comparison.to_string(
        index=False
    )
)

print("\nError detection AUROC:")

print(
    json.dumps(
        error_detection,
        indent=4
    )
)

print("\nAURC:")

print(
    json.dumps(
        aurc_results,
        indent=4
    )
)

print("\nSelective prediction:")

print(
    selective_df.to_string(
        index=False
    )
)

print("\nFold summary:")

print(
    fold_summary_df.to_string(
        index=False
    )
)

print("\nMC mean comparison:")

print(
    json.dumps(
        mc_comparison_summary,
        indent=4
    )
)

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTEP 12: PASS")
