
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision.models import resnet18

# ============================================================
# STEP 14C: ATTENTION DISTRIBUTION ANALYSIS
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

STEP09_DIR = (
    ROOT / "results" / "model_development"
    / "step09_model1_training"
)

STEP13A_DIR = (
    ROOT / "results" / "model_development"
    / "step13a_msd_external_preparation"
)

STEP14B_DIR = (
    ROOT / "results" / "model_development"
    / "step14b_patient_uncertainty_case_audit"
)

OUTPUT_DIR = (
    ROOT / "results" / "model_development"
    / "step14c_attention_distribution_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BAG_REPORT = STEP13A_DIR / "msd_external_bag_report.csv"

CASE_FILE = (
    STEP14B_DIR / "12_patient_level_case_audit.csv"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

FEATURE_DIM = 512
ATTENTION_DIM = 128
DROPOUT = 0.25
CHUNK_SIZE = 2

TOP_K = 5

# ============================================================
# 1. MODEL ARCHITECTURE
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

        gated = a * b

        scores = self.score_layer(
            gated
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

        self.encoder = ResNet18SliceEncoder(DROPOUT)

        self.attention = GatedAttentionMIL(
            FEATURE_DIM,
            ATTENTION_DIM
        )

        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(FEATURE_DIM, 1)
        )

    def forward(self, bag, chunk_size=2):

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

            feature_chunks.append(
                self.encoder(bag[start:end])
            )

        features = torch.cat(
            feature_chunks,
            dim=0
        )

        patient_features, attention = self.attention(
            features
        )

        logit = self.classifier(
            patient_features.unsqueeze(0)
        ).squeeze()

        return logit, attention


# ============================================================
# 2. LOAD PATIENT BAGS
# ============================================================

def load_bag(row):

    path = Path(str(row["bag_path"]))

    if not path.is_file():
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
            f"Invalid bag dimensions: {bag.shape}"
        )

    if bag.shape[1:] != (1, 224, 224):
        raise ValueError(
            f"Unexpected shape: {bag.shape}"
        )

    return torch.from_numpy(bag)


# ============================================================
# 3. ATTENTION METRICS
# ============================================================

def calculate_attention_metrics(weights):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    weights = np.clip(
        weights,
        1e-12,
        None
    )

    weights = weights / weights.sum()

    n = len(weights)

    entropy = -np.sum(
        weights * np.log(weights)
    )

    normalized_entropy = (
        entropy / np.log(n)
        if n > 1 else 0.0
    )

    effective_slices = np.exp(entropy)

    top1 = np.sort(weights)[::-1][:1].sum()

    top3 = np.sort(weights)[::-1][:3].sum()

    top5 = np.sort(weights)[::-1][:5].sum()

    return {
        "attention_entropy": float(entropy),
        "normalized_attention_entropy": float(
            normalized_entropy
        ),
        "effective_attention_slices": float(
            effective_slices
        ),
        "top1_attention_mass": float(top1),
        "top3_attention_mass": float(top3),
        "top5_attention_mass": float(top5),
        "maximum_attention": float(weights.max()),
        "minimum_attention": float(weights.min()),
    }


def jensen_shannon_divergence(p, q):

    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    p = np.clip(p, 1e-12, None)
    q = np.clip(q, 1e-12, None)

    p /= p.sum()
    q /= q.sum()

    m = 0.5 * (p + q)

    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))

    return float(
        0.5 * kl_pm + 0.5 * kl_qm
    )


# ============================================================
# 4. LOAD DATA AND CHECKPOINTS
# ============================================================

print("=" * 75)
print("STEP 14C: ATTENTION DISTRIBUTION ANALYSIS")
print("=" * 75)

print("Device:", DEVICE)

external = pd.read_csv(BAG_REPORT)

cases = pd.read_csv(CASE_FILE)

if len(external) != 49:
    raise ValueError("Expected 49 external patients.")

if len(cases) != 12:
    raise ValueError("Expected 12 disagreement cases.")

if external["patient_id"].duplicated().any():
    raise ValueError("Duplicate external patient IDs.")

case_ids = set(cases["patient_id"])

print("External patients:", len(external))
print("Disagreement cases:", len(case_ids))

models = {}

for fold in range(1, 6):

    checkpoint_path = (
        STEP09_DIR
        / f"fold_{fold}"
        / "best_model.pt"
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if checkpoint["fold"] != fold:
        raise ValueError(
            f"Checkpoint fold mismatch: {fold}"
        )

    model = ResNet18AttentionMIL().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    models[fold] = model

    print(
        f"Fold {fold} checkpoint loaded | "
        f"Best epoch: {checkpoint['best_epoch']}"
    )

    del checkpoint


# ============================================================
# 5. EXTRACT ATTENTION DISTRIBUTIONS
# ============================================================

fold_rows = []
slice_rows = []

attention_store = {}

start_time = time.time()

for patient_index, row in external.iterrows():

    patient_id = str(row["patient_id"])

    bag = load_bag(row).to(DEVICE)

    attention_store[patient_id] = {}

    print(
        f"\nPatient {patient_index + 1}/49: "
        f"{patient_id}"
    )

    for fold in range(1, 6):

        model = models[fold]

        with torch.inference_mode():

            logit, attention = model(
                bag,
                chunk_size=CHUNK_SIZE
            )

            probability = torch.sigmoid(logit)

        weights = attention.cpu().numpy()

        probability = float(
            probability.cpu().item()
        )

        if not np.isfinite(weights).all():
            raise ValueError(
                f"Invalid attention: {patient_id}, fold {fold}"
            )

        if not np.isclose(
            weights.sum(),
            1.0,
            atol=1e-5
        ):
            raise ValueError(
                f"Attention normalization failed: "
                f"{patient_id}, fold {fold}"
            )

        metrics = calculate_attention_metrics(weights)

        attention_store[patient_id][fold] = weights

        fold_rows.append({
            "patient_id": patient_id,
            "fold": fold,
            "label": int(row["label"]),
            "slice_count": len(weights),
            "probability": probability,
            **metrics
        })

        top_indices = np.argsort(
            weights
        )[::-1][:TOP_K]

        for rank, slice_index in enumerate(
            top_indices,
            start=1
        ):

            slice_rows.append({
                "patient_id": patient_id,
                "fold": fold,
                "slice_index": int(slice_index),
                "attention_rank": rank,
                "attention_weight": float(
                    weights[slice_index]
                ),
                "probability": probability
            })

    del bag

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# 6. SAVE FOLD-LEVEL RESULTS
# ============================================================

fold_df = pd.DataFrame(fold_rows)

fold_df.to_csv(
    OUTPUT_DIR / "attention_fold_level_metrics.csv",
    index=False
)

top_df = pd.DataFrame(slice_rows)

top_df.to_csv(
    OUTPUT_DIR / "top5_attended_slices_per_fold.csv",
    index=False
)


# ============================================================
# 7. CROSS-FOLD ATTENTION SIMILARITY
# ============================================================

similarity_rows = []

for patient_id, distributions in attention_store.items():

    for fold_a in range(1, 6):

        for fold_b in range(
            fold_a + 1,
            6
        ):

            p = distributions[fold_a]
            q = distributions[fold_b]

            if len(p) != len(q):
                raise ValueError(
                    f"Slice count mismatch: {patient_id}"
                )

            jsd = jensen_shannon_divergence(
                p,
                q
            )

            similarity_rows.append({
                "patient_id": patient_id,
                "fold_a": fold_a,
                "fold_b": fold_b,
                "jensen_shannon_divergence": jsd
            })

similarity_df = pd.DataFrame(similarity_rows)

similarity_df.to_csv(
    OUTPUT_DIR / "cross_fold_attention_similarity.csv",
    index=False
)


# ============================================================
# 8. PATIENT-LEVEL SUMMARY
# ============================================================

patient_rows = []

for patient_id, distributions in attention_store.items():

    patient_fold_metrics = fold_df[
        fold_df["patient_id"] == patient_id
    ]

    patient_similarity = similarity_df[
        similarity_df["patient_id"] == patient_id
    ]

    mean_distribution = np.mean(
        np.stack([
            distributions[f]
            for f in range(1, 6)
        ]),
        axis=0
    )

    mean_distribution /= mean_distribution.sum()

    patient_rows.append({
        "patient_id": patient_id,
        "slice_count": len(mean_distribution),
        "mean_attention_entropy": (
            patient_fold_metrics[
                "attention_entropy"
            ].mean()
        ),
        "mean_normalized_attention_entropy": (
            patient_fold_metrics[
                "normalized_attention_entropy"
            ].mean()
        ),
        "mean_effective_attention_slices": (
            patient_fold_metrics[
                "effective_attention_slices"
            ].mean()
        ),
        "mean_top1_attention_mass": (
            patient_fold_metrics[
                "top1_attention_mass"
            ].mean()
        ),
        "mean_top5_attention_mass": (
            patient_fold_metrics[
                "top5_attention_mass"
            ].mean()
        ),
        "mean_cross_fold_jsd": (
            patient_similarity[
                "jensen_shannon_divergence"
            ].mean()
        ),
        "maximum_cross_fold_jsd": (
            patient_similarity[
                "jensen_shannon_divergence"
            ].max()
        ),
        "mean_probability": (
            patient_fold_metrics[
                "probability"
            ].mean()
        )
    })

patient_summary = pd.DataFrame(patient_rows)

patient_summary.to_csv(
    OUTPUT_DIR / "patient_attention_summary.csv",
    index=False
)


# ============================================================
# 9. FOCUS ON 12 DISAGREEMENT CASES
# ============================================================

case_summary = patient_summary[
    patient_summary["patient_id"].isin(case_ids)
].copy()

case_summary = case_summary.merge(
    cases[
        [
            "patient_id",
            "ensemble_probability",
            "between_model_variance",
            "within_model_mc_variance"
        ]
    ],
    on="patient_id",
    how="left"
)

case_summary = case_summary.sort_values(
    "mean_cross_fold_jsd",
    ascending=False
)

case_summary.to_csv(
    OUTPUT_DIR / "12_case_attention_analysis.csv",
    index=False
)


# ============================================================
# 10. VISUALIZE ATTENTION DISTRIBUTIONS
# ============================================================

for patient_id in sorted(case_ids):

    distributions = attention_store[patient_id]

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for fold in range(1, 6):

        weights = distributions[fold]

        ax.plot(
            np.arange(len(weights)),
            weights,
            label=f"Fold {fold}"
        )

    ax.set_title(
        f"Attention Distribution: {patient_id}"
    )

    ax.set_xlabel("Prepared bag slice index")
    ax.set_ylabel("Attention weight")

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"attention_{patient_id}.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 11. FALSE-NEGATIVE ATTENTION HEATMAP
# ============================================================

false_negative_id = "pancreas_054"

if false_negative_id in attention_store:

    distributions = attention_store[
        false_negative_id
    ]

    matrix = np.stack([
        distributions[f]
        for f in range(1, 6)
    ])

    fig, ax = plt.subplots(
        figsize=(14, 5)
    )

    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_yticks(range(5))
    ax.set_yticklabels([
        f"Fold {f}" for f in range(1, 6)
    ])

    ax.set_xlabel("Prepared bag slice index")
    ax.set_title(
        "False Negative: pancreas_054 Attention Distribution"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Attention weight"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "pancreas_054_attention_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 12. FOLD-WISE ATTENTION BEHAVIOUR
# ============================================================

fold_summary = (
    fold_df.groupby("fold")
    .agg(
        mean_attention_entropy=(
            "attention_entropy", "mean"
        ),
        mean_normalized_entropy=(
            "normalized_attention_entropy", "mean"
        ),
        mean_effective_slices=(
            "effective_attention_slices", "mean"
        ),
        mean_top1_mass=(
            "top1_attention_mass", "mean"
        ),
        mean_top5_mass=(
            "top5_attention_mass", "mean"
        ),
    )
    .reset_index()
)

fold_summary.to_csv(
    OUTPUT_DIR / "fold_attention_summary.csv",
    index=False
)


# ============================================================
# 13. VALIDATION
# ============================================================

if len(fold_df) != 245:
    raise ValueError("Expected 245 attention distributions.")

if len(top_df) != 245 * TOP_K:
    raise ValueError("Unexpected top-slice record count.")

if not np.allclose(
    fold_df["slice_count"].to_numpy(),
    external.set_index("patient_id")
    .loc[fold_df["patient_id"], "slice_count"]
    .to_numpy()
):
    raise ValueError("Slice-count consistency check failed.")

if not np.isfinite(
    fold_df.select_dtypes(
        include=[np.number]
    ).to_numpy()
).all():
    raise ValueError("Non-finite metrics detected.")


# ============================================================
# 14. SUMMARY
# ============================================================

summary = {
    "step": "14C",
    "status": "PASS",
    "patients": int(len(external)),
    "fold_attention_distributions": int(len(fold_df)),
    "disagreement_patients": int(len(case_ids)),
    "top_slices_per_fold": TOP_K,
    "device": str(DEVICE),
    "false_negative_patient": false_negative_id,
    "mean_attention_jsd": float(
        similarity_df[
            "jensen_shannon_divergence"
        ].mean()
    ),
    "mean_attention_entropy": float(
        fold_df["attention_entropy"].mean()
    ),
    "mean_normalized_attention_entropy": float(
        fold_df[
            "normalized_attention_entropy"
        ].mean()
    ),
    "mean_effective_attention_slices": float(
        fold_df[
            "effective_attention_slices"
        ].mean()
    ),
    "elapsed_seconds": round(
        time.time() - start_time,
        2
    ),
    "limitations": [
        "Attention weights are not causal explanations.",
        "Attention identifies slice weighting, not tumour localization.",
        "The five models have overlapping training sets.",
        "Prepared slice indices are not physical CT slice coordinates.",
        "Attention comparisons do not establish clinical validity.",
        "MSD class 2 is cancer/mass, not necessarily confirmed PDAC."
    ]
}

with open(
    OUTPUT_DIR / "step14c_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


print("\n" + "=" * 75)
print("STEP 14C FINAL SUMMARY")
print("=" * 75)

print("Patients:", len(external))
print("Attention distributions:", len(fold_df))
print("Disagreement cases:", len(case_ids))

print("\n12 CASE ATTENTION SUMMARY")

print(
    case_summary[
        [
            "patient_id",
            "mean_attention_entropy",
            "mean_effective_attention_slices",
            "mean_top5_attention_mass",
            "mean_cross_fold_jsd"
        ]
    ].to_string(index=False)
)

print("\nFOLD ATTENTION SUMMARY")
print(fold_summary.to_string(index=False))

print("\nSTEP 14C: PASS")
print("Output directory:", OUTPUT_DIR)
