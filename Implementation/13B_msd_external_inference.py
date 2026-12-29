
from pathlib import Path
import json
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision.models import resnet18


# ============================================================
# STEP 13B: EXTERNAL MSD INFERENCE
# ============================================================

ROOT = Path(
    r"D:\RESEARCH HONORS\Implementation"
)

STEP09_DIR = (
    ROOT / "results" / "model_development"
    / "step09_model1_training"
)

STEP13A_DIR = (
    ROOT / "results" / "model_development"
    / "step13a_msd_external_preparation"
)

BAG_DIR = STEP13A_DIR / "patient_bags"

REPORT_PATH = (
    STEP13A_DIR / "msd_external_bag_report.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step13b_msd_external_inference"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

MC_PASSES = 30

DROPOUT = 0.25

FEATURE_DIM = 512

ATTENTION_DIM = 128

INFERENCE_CHUNK_SIZE = 2

DECISION_THRESHOLD = 0.5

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
# MODEL ARCHITECTURE
# SAME ARCHITECTURE AS STEP 08, 09 AND 12
# ============================================================

class ResNet18SliceEncoder(nn.Module):

    def __init__(self, dropout=0.25):

        super().__init__()

        backbone = resnet18(
            weights=None
        )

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

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(self, x):

        x = self.encoder(x)

        x = torch.flatten(
            x,
            1
        )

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

    def forward(
        self,
        bag,
        chunk_size
    ):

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

            feature_chunks.append(
                features
            )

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

def load_patient_bag(row):

    bag_path = Path(
        str(row["bag_path"])
    )

    if not bag_path.is_file():

        raise FileNotFoundError(
            bag_path
        )

    with np.load(
        bag_path,
        allow_pickle=False
    ) as data:

        bag = data[
            str(row["bag_key"])
        ].astype(np.float32)

    if bag.ndim != 4:

        raise ValueError(
            f"Invalid bag dimensions: {bag.shape}"
        )

    if bag.shape[1:] != (
        1,
        224,
        224
    ):

        raise ValueError(
            f"Invalid bag image shape: {bag.shape}"
        )

    if not np.isfinite(bag).all():

        raise ValueError(
            "Non-finite input values detected."
        )

    if bag.min() < 0 or bag.max() > 1:

        raise ValueError(
            "Input intensity range outside [0,1]."
        )

    return torch.from_numpy(bag)


# ============================================================
# MC DROPOUT ACTIVATION
# ============================================================

def enable_mc_dropout(model):

    model.eval()

    # Activate dropout only.
    # BatchNorm remains in evaluation mode.

    for module in model.modules():

        if isinstance(module, nn.Dropout):

            module.train()


# ============================================================
# DETERMINISTIC INFERENCE
# ============================================================

def deterministic_prediction(
    model,
    bag
):

    model.eval()

    bag = bag.to(DEVICE)

    with torch.inference_mode():

        logit, attention = model(
            bag,
            INFERENCE_CHUNK_SIZE
        )

        probability = torch.sigmoid(
            logit
        ).item()

    return float(probability)


# ============================================================
# MC DROPOUT INFERENCE
# ============================================================

def mc_dropout_prediction(
    model,
    bag
):

    enable_mc_dropout(
        model
    )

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
# ENTROPY
# ============================================================

def binary_entropy(probability):

    probability = np.clip(
        probability,
        1e-10,
        1.0 - 1e-10
    )

    return -(
        probability * np.log(probability)
        +
        (1.0 - probability)
        * np.log(1.0 - probability)
    )


# ============================================================
# UNCERTAINTY METRICS
# ============================================================

def calculate_uncertainty(
    mc_probabilities
):

    mean_probability = float(
        mc_probabilities.mean()
    )

    variance = float(
        mc_probabilities.var(
            ddof=1
        )
    )

    standard_deviation = float(
        np.sqrt(variance)
    )

    predictive_entropy = float(
        binary_entropy(
            mean_probability
        )
    )

    expected_entropy = float(
        binary_entropy(
            mc_probabilities
        ).mean()
    )

    mutual_information = max(
        0.0,
        predictive_entropy - expected_entropy
    )

    return {
        "mc_mean_probability": mean_probability,
        "mc_variance": variance,
        "mc_std": standard_deviation,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information
    }


# ============================================================
# LOAD AND VALIDATE EXTERNAL DATASET
# ============================================================

print("=" * 72)

print("STEP 13B: MSD EXTERNAL INFERENCE")

print("=" * 72)

if not REPORT_PATH.exists():

    raise FileNotFoundError(
        REPORT_PATH
    )

external = pd.read_csv(
    REPORT_PATH
)

required_columns = {
    "patient_id",
    "cohort",
    "label",
    "bag_path",
    "bag_key",
    "slice_count",
    "status"
}

missing_columns = (
    required_columns - set(external.columns)
)

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if len(external) != 49:

    raise ValueError(
        f"Expected 49 patients, found {len(external)}"
    )

if external["patient_id"].nunique() != 49:

    raise ValueError(
        "Duplicate external patient IDs."
    )

if not (
    external["cohort"] == "MSD"
).all():

    raise ValueError(
        "Unexpected cohort detected."
    )

if not (
    external["label"].astype(int) == 1
).all():

    raise ValueError(
        "Expected all external cases to be positive."
    )

if not (
    external["status"] == "PASS"
).all():

    raise ValueError(
        "External preparation contains failed records."
    )

for path in external["bag_path"]:

    if not Path(path).is_file():

        raise FileNotFoundError(path)


print("External patients:", len(external))

print("Positive cases:", int(external["label"].sum()))

print("Device:", DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("MC passes per model:", MC_PASSES)

print("Number of trained fold models:", 5)


# ============================================================
# LOAD FIVE TRAINED MODELS
# ============================================================

models = {}

checkpoint_information = []

for fold_number in range(1, 6):

    print(
        f"\nLoading fold {fold_number} checkpoint..."
    )

    checkpoint_path = (
        STEP09_DIR
        / f"fold_{fold_number}"
        / "best_model.pt"
    )

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            checkpoint_path
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if checkpoint["fold"] != fold_number:

        raise ValueError(
            f"Fold mismatch in checkpoint {fold_number}"
        )

    model = ResNet18AttentionMIL().to(
        DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    models[fold_number] = model

    checkpoint_information.append({
        "fold": fold_number,
        "best_epoch": int(
            checkpoint["best_epoch"]
        ),
        "checkpoint_path": str(
            checkpoint_path
        )
    })

    print(
        f"Fold {fold_number}: loaded successfully | "
        f"best epoch {checkpoint['best_epoch']}"
    )

    del checkpoint


# ============================================================
# EXTERNAL INFERENCE
# ============================================================

all_patient_results = []

all_fold_results = []

start_time = time.time()

for patient_index, row in external.iterrows():

    patient_id = str(
        row["patient_id"]
    )

    print(
        f"\nPatient {patient_index + 1}/49: {patient_id}"
    )

    bag = load_patient_bag(
        row
    )

    patient_fold_predictions = []

    patient_mc_distributions = []

    for fold_number in range(1, 6):

        model = models[fold_number]

        # One deterministic prediction.
        deterministic_prob = (
            deterministic_prediction(
                model,
                bag
            )
        )

        # Thirty stochastic predictions.
        mc_probabilities = (
            mc_dropout_prediction(
                model,
                bag
            )
        )

        uncertainty = calculate_uncertainty(
            mc_probabilities
        )

        mc_mean = uncertainty[
            "mc_mean_probability"
        ]

        fold_prediction = int(
            deterministic_prob >= DECISION_THRESHOLD
        )

        patient_fold_predictions.append(
            mc_mean
        )

        patient_mc_distributions.append(
            mc_probabilities
        )

        fold_result = {
            "patient_id": patient_id,
            "cohort": "MSD",
            "label": 1,
            "fold": fold_number,
            "slice_count": int(
                row["slice_count"]
            ),
            "deterministic_probability": (
                deterministic_prob
            ),
            "deterministic_prediction": (
                fold_prediction
            ),
            "mc_mean_probability": mc_mean,
            "mc_variance": uncertainty[
                "mc_variance"
            ],
            "mc_std": uncertainty[
                "mc_std"
            ],
            "predictive_entropy": uncertainty[
                "predictive_entropy"
            ],
            "expected_entropy": uncertainty[
                "expected_entropy"
            ],
            "mutual_information": uncertainty[
                "mutual_information"
            ]
        }

        all_fold_results.append(
            fold_result
        )

        print(
            f"  Fold {fold_number}: "
            f"det={deterministic_prob:.5f}, "
            f"MC mean={mc_mean:.5f}, "
            f"variance={uncertainty['mc_variance']:.7f}"
        )

    # --------------------------------------------------------
    # Combine five fold-model predictions.
    # --------------------------------------------------------

    fold_means = np.asarray(
        patient_fold_predictions,
        dtype=np.float64
    )

    ensemble_probability = float(
        fold_means.mean()
    )

    ensemble_prediction = int(
        ensemble_probability >= DECISION_THRESHOLD
    )

    # Between-model variance:
    # disagreement among the five MC mean probabilities.
    between_model_variance = float(
        fold_means.var(ddof=1)
    )

    # Within-model variance:
    # average stochastic MC Dropout variance.
    within_model_variance = float(
        np.mean([
            distribution.var(ddof=1)
            for distribution in patient_mc_distributions
        ])
    )

    # Combined uncertainty distribution:
    # 5 models x 30 stochastic passes.
    combined_probabilities = np.concatenate(
        patient_mc_distributions
    )

    combined_uncertainty = (
        calculate_uncertainty(
            combined_probabilities
        )
    )

    # Count model predictions.
    fold_positive_predictions = int(
        np.sum(
            fold_means >= DECISION_THRESHOLD
        )
    )

    fold_disagreement = float(
        np.std(
            fold_means,
            ddof=1
        )
    )

    result = {
        "patient_id": patient_id,
        "cohort": "MSD",
        "label": 1,
        "slice_count": int(
            row["slice_count"]
        ),

        "ensemble_probability": (
            ensemble_probability
        ),

        "ensemble_prediction": (
            ensemble_prediction
        ),

        "fold_positive_predictions": (
            fold_positive_predictions
        ),

        "fold_negative_predictions": (
            5 - fold_positive_predictions
        ),

        "between_model_variance": (
            between_model_variance
        ),

        "between_model_std": (
            fold_disagreement
        ),

        "within_model_mc_variance": (
            within_model_variance
        ),

        "combined_predictive_variance": (
            combined_uncertainty[
                "mc_variance"
            ]
        ),

        "combined_predictive_std": (
            combined_uncertainty[
                "mc_std"
            ]
        ),

        "combined_predictive_entropy": (
            combined_uncertainty[
                "predictive_entropy"
            ]
        ),

        "combined_expected_entropy": (
            combined_uncertainty[
                "expected_entropy"
            ]
        ),

        "combined_mutual_information": (
            combined_uncertainty[
                "mutual_information"
            ]
        ),

        "ensemble_positive": int(
            ensemble_prediction == 1
        )
    }

    for fold_number, probability in enumerate(
        fold_means,
        start=1
    ):

        result[
            f"fold_{fold_number}_mc_mean_probability"
        ] = float(probability)

    all_patient_results.append(
        result
    )

    del bag

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    print(
        f"Ensemble probability: "
        f"{ensemble_probability:.5f}"
    )

    print(
        f"Fold agreement: "
        f"{fold_positive_predictions}/5"
    )


# ============================================================
# CONSOLIDATE PATIENT-LEVEL RESULTS
# ============================================================

patient_df = pd.DataFrame(
    all_patient_results
)

fold_df = pd.DataFrame(
    all_fold_results
)

if len(patient_df) != 49:

    raise RuntimeError(
        "Expected 49 patient-level predictions."
    )

if patient_df["patient_id"].nunique() != 49:

    raise RuntimeError(
        "Duplicate patient-level predictions."
    )

if len(fold_df) != 245:

    raise RuntimeError(
        "Expected 245 fold-level predictions."
    )


# ============================================================
# EXTERNAL SENSITIVITY
# ============================================================

labels = patient_df["label"].to_numpy(
    dtype=int
)

predictions = patient_df[
    "ensemble_prediction"
].to_numpy(
    dtype=int
)

true_positive = int(
    np.sum(
        (labels == 1)
        & (predictions == 1)
    )
)

false_negative = int(
    np.sum(
        (labels == 1)
        & (predictions == 0)
    )
)

sensitivity = (
    true_positive / len(labels)
)


# ============================================================
# LOW-CONFIDENCE AND UNCERTAINTY FLAGS
# ============================================================

patient_df["low_confidence"] = (
    np.abs(
        patient_df["ensemble_probability"] - 0.5
    ) < 0.10
)

patient_df["high_predictive_uncertainty"] = (
    patient_df["combined_predictive_entropy"]
    >= patient_df[
        "combined_predictive_entropy"
    ].quantile(0.90)
)

patient_df["high_model_disagreement"] = (
    patient_df["between_model_std"]
    >= patient_df[
        "between_model_std"
    ].quantile(0.90)
)

# Rank patients by different uncertainty measures.
patient_df["variance_rank"] = (
    patient_df["combined_predictive_variance"]
    .rank(
        ascending=False,
        method="min"
    )
    .astype(int)
)

patient_df["entropy_rank"] = (
    patient_df["combined_predictive_entropy"]
    .rank(
        ascending=False,
        method="min"
    )
    .astype(int)
)

patient_df["model_disagreement_rank"] = (
    patient_df["between_model_std"]
    .rank(
        ascending=False,
        method="min"
    )
    .astype(int)
)


# ============================================================
# SAVE RESULTS
# ============================================================

patient_df.to_csv(
    OUTPUT_DIR
    / "msd_49_patient_ensemble_predictions.csv",
    index=False
)

fold_df.to_csv(
    OUTPUT_DIR
    / "msd_245_fold_model_predictions.csv",
    index=False
)

uncertainty_columns = [
    "combined_predictive_variance",
    "combined_predictive_std",
    "combined_predictive_entropy",
    "combined_expected_entropy",
    "combined_mutual_information",
    "between_model_variance",
    "within_model_mc_variance"
]

uncertainty_summary = []

for column in uncertainty_columns:

    values = patient_df[column]

    uncertainty_summary.append({
        "measure": column,
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()),
        "minimum": float(values.min()),
        "maximum": float(values.max())
    })

uncertainty_summary_df = pd.DataFrame(
    uncertainty_summary
)

uncertainty_summary_df.to_csv(
    OUTPUT_DIR
    / "msd_external_uncertainty_summary.csv",
    index=False
)


# ============================================================
# PROBABILITY DISTRIBUTION SUMMARY
# ============================================================

probabilities = patient_df[
    "ensemble_probability"
]

probability_summary = {
    "mean": float(
        probabilities.mean()
    ),
    "median": float(
        probabilities.median()
    ),
    "standard_deviation": float(
        probabilities.std()
    ),
    "minimum": float(
        probabilities.min()
    ),
    "maximum": float(
        probabilities.max()
    ),
    "below_0_5": int(
        (probabilities < 0.5).sum()
    ),
    "at_or_above_0_5": int(
        (probabilities >= 0.5).sum()
    ),
    "low_confidence_0_4_to_0_6": int(
        (
            (probabilities >= 0.4)
            & (probabilities <= 0.6)
        ).sum()
    )
}


# ============================================================
# FOLD-LEVEL SENSITIVITY
# ============================================================

fold_sensitivity_rows = []

for fold_number in range(1, 6):

    fold_data = fold_df[
        fold_df["fold"] == fold_number
    ]

    positive_predictions = int(
        (
            fold_data["deterministic_prediction"] == 1
        ).sum()
    )

    fold_sensitivity_rows.append({
        "fold": fold_number,
        "patients": len(fold_data),
        "positive_predictions": positive_predictions,
        "negative_predictions": (
            len(fold_data) - positive_predictions
        ),
        "sensitivity": (
            positive_predictions / len(fold_data)
        )
    })

fold_sensitivity_df = pd.DataFrame(
    fold_sensitivity_rows
)

fold_sensitivity_df.to_csv(
    OUTPUT_DIR
    / "msd_fold_wise_sensitivity.csv",
    index=False
)


# ============================================================
# MODEL AGREEMENT SUMMARY
# ============================================================

agreement_counts = (
    patient_df[
        "fold_positive_predictions"
    ]
    .value_counts()
    .sort_index()
)

agreement_summary = {
    str(int(k)): int(v)
    for k, v in agreement_counts.items()
}


# ============================================================
# SAVE SUMMARY JSON
# ============================================================

summary = {

    "step": "13B",

    "status": "PASS",

    "evaluation": (
        "External positive-only MSD inference"
    ),

    "model": (
        "ResNet18 + Gated Attention MIL"
    ),

    "external_cohort": "MSD",

    "patients": 49,

    "fold_models": 5,

    "mc_passes_per_fold_model": MC_PASSES,

    "total_stochastic_forward_passes": (
        49 * 5 * MC_PASSES
    ),

    "decision_threshold": DECISION_THRESHOLD,

    "positive_cases": 49,

    "true_positive": true_positive,

    "false_negative": false_negative,

    "external_sensitivity": float(
        sensitivity
    ),

    "probability_summary": probability_summary,

    "uncertainty_summary": {
        row["measure"]: {
            "mean": row["mean"],
            "median": row["median"],
            "std": row["std"],
            "minimum": row["minimum"],
            "maximum": row["maximum"]
        }
        for row in uncertainty_summary
    },

    "fold_sensitivity": (
        fold_sensitivity_rows
    ),

    "fold_agreement_distribution": (
        agreement_summary
    ),

    "low_confidence_cases": int(
        patient_df["low_confidence"].sum()
    ),

    "high_predictive_uncertainty_cases": int(
        patient_df[
            "high_predictive_uncertainty"
        ].sum()
    ),

    "high_model_disagreement_cases": int(
        patient_df[
            "high_model_disagreement"
        ].sum()
    ),

    "not_calculated": [
        "Specificity",
        "Binary ROC-AUC",
        "Balanced accuracy"
    ],

    "methodological_warning": (
        "The MSD cohort is positive-only and its class-2 "
        "segmentation label represents cancer/mass, not "
        "necessarily pathology-confirmed PDAC. External "
        "specificity and binary discrimination metrics "
        "cannot be estimated. The five-fold models are "
        "correlated because their training sets overlap. "
        "Ensemble uncertainty is exploratory and must not "
        "be interpreted as proof of distribution-shift "
        "detection or clinical validity."
    ),

    "checkpoint_information": (
        checkpoint_information
    ),

    "elapsed_seconds": round(
        time.time() - start_time,
        2
    ),

    "output_directory": str(
        OUTPUT_DIR
    )
}

with open(
    OUTPUT_DIR / "step13b_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# RELEASE MODELS
# ============================================================

for model in models.values():

    del model

models.clear()

if torch.cuda.is_available():

    torch.cuda.empty_cache()


# ============================================================
# FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("STEP 13B FINAL SUMMARY")

print("=" * 72)

print("\nExternal patients:", len(patient_df))

print(
    "External sensitivity:",
    f"{sensitivity:.4f}"
)

print(
    "True positives:",
    true_positive
)

print(
    "False negatives:",
    false_negative
)

print("\nProbability summary:")

print(
    json.dumps(
        probability_summary,
        indent=4
    )
)

print("\nFold-wise sensitivity:")

print(
    fold_sensitivity_df.to_string(
        index=False
    )
)

print("\nUncertainty summary:")

print(
    uncertainty_summary_df.to_string(
        index=False
    )
)

print("\nFold agreement distribution:")

print(
    json.dumps(
        agreement_summary,
        indent=4
    )
)

print(
    "\nOutput directory:",
    OUTPUT_DIR
)

print("\nSTEP 13B: PASS")
