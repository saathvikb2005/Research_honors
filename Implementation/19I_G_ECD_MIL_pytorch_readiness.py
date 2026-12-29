
from pathlib import Path
import json
import math
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# STEP 19I-G: ECD-MIL PYTORCH IMPLEMENTATION READINESS
# Synthetic smoke test only. No research data is loaded.
# ============================================================

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step19i_g_pytorch_readiness"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
FEATURE_DIM = 512
ATTENTION_DIM = 128
DROPOUT = 0.25
KAPPA = 1.0
KL_WEIGHT = 0.1

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# MODEL
# ============================================================

class ECDMIL(nn.Module):
    """
    Evidence-Conflict Decomposition MIL.

    Input:
        features: [number_of_slices, 512]

    Output:
        Patient-level probability, evidence, insufficiency,
        directional conflict, and attention.
    """

    def __init__(
        self,
        feature_dim=FEATURE_DIM,
        attention_dim=ATTENTION_DIM,
        dropout=DROPOUT,
        kappa=KAPPA,
    ):
        super().__init__()

        self.kappa = float(kappa)

        # Gated attention
        self.attention_v = nn.Linear(feature_dim, attention_dim)
        self.attention_u = nn.Linear(feature_dim, attention_dim)
        self.attention_w = nn.Linear(attention_dim, 1)

        # Slice-level positive and negative evidence
        self.evidence_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(self, features):

        if features.ndim != 2:
            raise ValueError(
                "Expected features with shape [N, feature_dim]"
            )

        if features.shape[0] < 1:
            raise ValueError("A patient bag must contain at least one slice.")

        if not torch.isfinite(features).all():
            raise ValueError("Input features contain non-finite values.")

        # ----------------------------------------------------
        # 1. Gated attention
        # ----------------------------------------------------
        gated = (
            torch.tanh(self.attention_v(features))
            * torch.sigmoid(self.attention_u(features))
        )

        attention_logits = self.attention_w(gated).squeeze(-1)
        attention = torch.softmax(attention_logits, dim=0)

        # ----------------------------------------------------
        # 2. Non-negative slice-level evidence
        # ----------------------------------------------------
        evidence = F.softplus(self.evidence_head(features))

        evidence_positive = evidence[:, 0]
        evidence_negative = evidence[:, 1]

        slice_evidence = evidence_positive + evidence_negative

        # ----------------------------------------------------
        # 3. Attention-weighted patient evidence
        # ----------------------------------------------------
        patient_positive = torch.sum(
            attention * evidence_positive
        )

        patient_negative = torch.sum(
            attention * evidence_negative
        )

        total_evidence = patient_positive + patient_negative

        alpha = torch.stack([
            1.0 + patient_positive,
            1.0 + patient_negative,
        ])

        alpha_sum = alpha.sum()

        probability = alpha / alpha_sum

        # ----------------------------------------------------
        # 4. Evidence insufficiency
        # ----------------------------------------------------
        insufficiency = 2.0 / (2.0 + total_evidence)

        # ----------------------------------------------------
        # 5. Directional conflict
        # ----------------------------------------------------
        # q_i = normalized directional evidence.
        # Zero-evidence slices receive neutral distributions.

        eps = torch.finfo(features.dtype).eps

        q_positive = torch.where(
            slice_evidence > 0,
            evidence_positive / slice_evidence.clamp_min(eps),
            torch.full_like(slice_evidence, 0.5),
        )

        q_negative = 1.0 - q_positive

        q = torch.stack(
            [q_positive, q_negative],
            dim=1,
        )

        # Evidence-aware attention weights
        weighted_evidence = attention * slice_evidence

        total_weighted_evidence = weighted_evidence.sum()

        r = weighted_evidence / total_weighted_evidence.clamp_min(eps)

        # Weighted mean directional distribution
        q_bar = torch.sum(r.unsqueeze(1) * q, dim=0)

        # Weighted Jensen-Shannon divergence
        kl_terms = torch.sum(
            q * (
                torch.log(q.clamp_min(eps))
                - torch.log(q_bar.clamp_min(eps)).unsqueeze(0)
            ),
            dim=1,
        )

        raw_jsd = torch.sum(r * kl_terms)

        # Numerical protection
        raw_jsd = raw_jsd.clamp(min=0.0, max=math.log(2.0))

        gate = (
            total_evidence
            / (total_evidence + self.kappa)
        )

        conflict = gate * raw_jsd / math.log(2.0)

        # Return diagnostics
        return {
            "probability": probability,
            "alpha": alpha,
            "alpha_sum": alpha_sum,
            "positive_evidence": patient_positive,
            "negative_evidence": patient_negative,
            "total_evidence": total_evidence,
            "insufficiency": insufficiency,
            "raw_jsd": raw_jsd,
            "conflict_gate": gate,
            "conflict": conflict,
            "attention": attention,
            "slice_evidence": evidence,
            "slice_directions": q,
            "evidence_weights": r,
        }


# ============================================================
# EVIDENTIAL LOSS
# ============================================================

def dirichlet_kl_to_uniform(alpha):
    """
    KL(Dir(alpha) || Dir(1)).
    Supports a two-class Dirichlet distribution.
    """

    alpha = alpha.clamp_min(1e-8)
    alpha_sum = alpha.sum(dim=-1, keepdim=True)

    classes = alpha.shape[-1]

    log_normalizer = (
        torch.lgamma(alpha_sum)
        - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
        - torch.lgamma(
            torch.tensor(
                float(classes),
                dtype=alpha.dtype,
                device=alpha.device,
            )
        )
    )

    uniform_log_normalizer = (
        -torch.lgamma(
            torch.tensor(
                float(classes),
                dtype=alpha.dtype,
                device=alpha.device,
            )
        )
    )

    digamma_difference = (
        torch.digamma(alpha)
        - torch.digamma(alpha_sum)
    )

    kl = (
        log_normalizer
        - uniform_log_normalizer
        + ((alpha - 1.0) * digamma_difference).sum(
            dim=-1,
            keepdim=True,
        )
    )

    return kl.squeeze(-1)


def evidential_loss(alpha, label, kl_weight=KL_WEIGHT):
    """
    Expected categorical cross-entropy plus KL regularization.

    label:
        0 = negative
        1 = positive
    """

    alpha = alpha.unsqueeze(0)
    label = torch.tensor(
        [int(label)],
        dtype=torch.long,
        device=alpha.device,
    )

    target = F.one_hot(
        label,
        num_classes=2,
    ).to(dtype=alpha.dtype)

    alpha_sum = alpha.sum(dim=-1, keepdim=True)

    expected_ce = (
        target
        * (
            torch.digamma(alpha_sum)
            - torch.digamma(alpha)
        )
    ).sum(dim=-1)

    adjusted_alpha = (
        target + (1.0 - target) * alpha
    )

    kl = dirichlet_kl_to_uniform(adjusted_alpha)

    total_loss = (
        expected_ce.mean()
        + kl_weight * kl.mean()
    )

    return {
        "total": total_loss,
        "expected_ce": expected_ce.mean(),
        "kl": kl.mean(),
    }


# ============================================================
# TEST UTILITIES
# ============================================================

results = []


def record(name, condition, detail=""):
    passed = bool(condition)

    results.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
        "detail": str(detail),
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{name}"
        + (f" | {detail}" if detail else "")
    )


def finite_tensor(tensor):
    return bool(torch.isfinite(tensor).all().item())


# ============================================================
# MAIN TESTS
# ============================================================

def main():

    print("\nECD-MIL PYTORCH IMPLEMENTATION READINESS")
    print("=" * 72)

    print(f"PyTorch version : {torch.__version__}")
    print(f"Device          : {DEVICE}")
    print(f"CUDA available  : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU             : {torch.cuda.get_device_name(0)}")

    model = ECDMIL().to(DEVICE)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Model parameters: {parameter_count:,}")

    # --------------------------------------------------------
    # TEST 1: VARIABLE-LENGTH BAGS
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("TEST 1: VARIABLE-LENGTH PATIENT BAGS")
    print("=" * 72)

    bag_lengths = [1, 8, 32, 64]

    bag_outputs = {}

    for n in bag_lengths:

        features = torch.randn(
            n,
            FEATURE_DIM,
            device=DEVICE,
        )

        output = model(features)
        bag_outputs[n] = output

        attention_sum = output["attention"].sum().item()
        probability_sum = output["probability"].sum().item()

        valid = (
            output["probability"].shape == (2,)
            and output["attention"].shape == (n,)
            and torch.all(output["slice_evidence"] >= 0)
            and finite_tensor(output["probability"])
            and finite_tensor(output["attention"])
            and finite_tensor(output["conflict"])
            and abs(attention_sum - 1.0) < 1e-5
            and abs(probability_sum - 1.0) < 1e-5
            and 0.0 <= output["insufficiency"].item() <= 1.0
            and 0.0 <= output["conflict"].item() <= 1.0
        )

        record(
            f"variable_bag_length_{n}",
            valid,
            (
                f"attention_sum={attention_sum:.6f}, "
                f"probability_sum={probability_sum:.6f}, "
                f"insufficiency={output['insufficiency'].item():.6f}, "
                f"conflict={output['conflict'].item():.6f}"
            ),
        )

    # --------------------------------------------------------
    # TEST 2: MATHEMATICAL OUTPUT VALIDITY
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("TEST 2: EVIDENCE AND UNCERTAINTY OUTPUTS")
    print("=" * 72)

    output = bag_outputs[32]

    record(
        "nonnegative_patient_evidence",
        (
            output["positive_evidence"].item() >= 0
            and output["negative_evidence"].item() >= 0
        ),
    )

    record(
        "positive_dirichlet_parameters",
        bool(torch.all(output["alpha"] >= 1.0).item()),
    )

    record(
        "valid_patient_probability",
        (
            torch.all(output["probability"] >= 0).item()
            and torch.all(output["probability"] <= 1).item()
            and abs(output["probability"].sum().item() - 1.0) < 1e-6
        ),
    )

    record(
        "valid_insufficiency_range",
        0.0 <= output["insufficiency"].item() <= 1.0,
    )

    record(
        "valid_conflict_range",
        0.0 <= output["conflict"].item() <= 1.0,
    )

    record(
        "attention_normalization",
        abs(output["attention"].sum().item() - 1.0) < 1e-6,
    )

    # --------------------------------------------------------
    # TEST 3: EVIDENTIAL LOSS
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("TEST 3: EVIDENTIAL LOSS")
    print("=" * 72)

    loss_results = []

    for label in [0, 1]:

        output = model(
            torch.randn(32, FEATURE_DIM, device=DEVICE)
        )

        losses = evidential_loss(
            output["alpha"],
            label,
            kl_weight=KL_WEIGHT,
        )

        loss_valid = (
            finite_tensor(losses["total"])
            and finite_tensor(losses["expected_ce"])
            and finite_tensor(losses["kl"])
            and losses["total"].item() >= 0
            and losses["kl"].item() >= -1e-5
        )

        record(
            f"evidential_loss_label_{label}",
            loss_valid,
            (
                f"total={losses['total'].item():.6f}, "
                f"CE={losses['expected_ce'].item():.6f}, "
                f"KL={losses['kl'].item():.6f}"
            ),
        )

        loss_results.append(losses)

    # --------------------------------------------------------
    # TEST 4: GRADIENT PROPAGATION
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("TEST 4: GRADIENT PROPAGATION")
    print("=" * 72)

    model.zero_grad(set_to_none=True)

    features = torch.randn(
        32,
        FEATURE_DIM,
        device=DEVICE,
        requires_grad=True,
    )

    output = model(features)

    losses = evidential_loss(
        output["alpha"],
        label=1,
        kl_weight=KL_WEIGHT,
    )

    losses["total"].backward()

    attention_gradients = [
        p.grad
        for p in (
            list(model.attention_v.parameters())
            + list(model.attention_u.parameters())
            + list(model.attention_w.parameters())
        )
        if p.grad is not None
    ]

    evidence_gradients = [
        p.grad
        for p in model.evidence_head.parameters()
        if p.grad is not None
    ]

    attention_grad_norm = sum(
        g.norm().item() for g in attention_gradients
    )

    evidence_grad_norm = sum(
        g.norm().item() for g in evidence_gradients
    )

    all_gradients = (
        attention_gradients + evidence_gradients
    )

    gradients_finite = all(
        finite_tensor(g) for g in all_gradients
    )

    record(
        "attention_branch_gradient",
        (
            len(attention_gradients) > 0
            and attention_grad_norm > 0
            and gradients_finite
        ),
        f"gradient_norm={attention_grad_norm:.8e}",
    )

    record(
        "evidence_branch_gradient",
        (
            len(evidence_gradients) > 0
            and evidence_grad_norm > 0
            and gradients_finite
        ),
        f"gradient_norm={evidence_grad_norm:.8e}",
    )

    record(
        "finite_input_feature_gradient",
        (
            features.grad is not None
            and finite_tensor(features.grad)
        ),
    )

    # --------------------------------------------------------
    # TEST 5: OPTIMIZER STEP
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("TEST 5: OPTIMIZER STEP")
    print("=" * 72)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)

    features = torch.randn(
        16,
        FEATURE_DIM,
        device=DEVICE,
    )

    before = model.evidence_head[-1].weight.detach().clone()

    output = model(features)

    losses = evidential_loss(
        output["alpha"],
        label=1,
        kl_weight=KL_WEIGHT,
    )

    losses["total"].backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    optimizer.step()

    after = model.evidence_head[-1].weight.detach()

    update_magnitude = torch.norm(after - before).item()

    record(
        "optimizer_step_updates_parameters",
        (
            math.isfinite(update_magnitude)
            and update_magnitude > 0
        ),
        f"parameter_update_norm={update_magnitude:.8e}",
    )

    # --------------------------------------------------------
    # TEST 6: CPU/GPU EXECUTION INFORMATION
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("TEST 6: EXECUTION AND NUMERICAL VALIDITY")
    print("=" * 72)

    record(
        "model_parameters_finite",
        all(
            finite_tensor(p)
            for p in model.parameters()
        ),
    )

    actual_device = next(model.parameters()).device

    device_valid = (
        actual_device.type == DEVICE.type
        and (
            DEVICE.index is None
            or actual_device.index == DEVICE.index
        )
    )

    record(
        "device_execution",
        device_valid,
        f"expected={DEVICE}, actual={actual_device}",
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    csv_path = OUTPUT_DIR / "readiness_test_results.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["test", "status", "detail"],
        )

        writer.writeheader()
        writer.writerows(results)

    passed = sum(
        r["status"] == "PASS" for r in results
    )

    failed = len(results) - passed

    summary = {
        "step": "19I-G",
        "architecture": "ECD-MIL",
        "test_type": "synthetic_pytorch_readiness",
        "device": str(DEVICE),
        "pytorch_version": torch.__version__,
        "parameter_count": parameter_count,
        "bag_lengths_tested": bag_lengths,
        "total_checks": len(results),
        "passed": passed,
        "failed": failed,
        "status": (
            "ALL_CHECKS_PASSED"
            if failed == 0
            else "CHECKS_FAILED"
        ),
        "results": results,
    }

    json_path = OUTPUT_DIR / "readiness_summary.json"

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)

    print(f"Total checks : {len(results)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")
    print(f"Status       : {summary['status']}")

    print(f"\nResults saved to:\n{OUTPUT_DIR}")

    if failed > 0:
        print("\nReview failed checks before proceeding.")
    else:
        print(
            "\nSynthetic PyTorch readiness checks passed. "
            "This does not establish model training performance."
        )


if __name__ == "__main__":
    main()
