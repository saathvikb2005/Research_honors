
"""
Step 19I-FB
ECD-MIL directional conflict validation.

Tests:
1. Consistent positive direction with variable evidence strength.
2. Consistent negative direction with variable evidence strength.
3. Strong contradictory directions.
4. Weak contradictory evidence.
5. Evidence-scale invariance of raw directional disagreement.
6. Attention sensitivity.
7. Class-swap invariance.
8. Permutation invariance.
9. Extreme numerical stability.

Synthetic evidence only.
"""

from pathlib import Path
import csv
import json
import numpy as np


ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step19i_fb_directional_conflict_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KAPPA = 2.0
EPS = 1e-12


def calculate_metrics(
    positive,
    negative,
    attention=None,
    kappa=KAPPA,
):

    ep = np.asarray(positive, dtype=np.float64)
    en = np.asarray(negative, dtype=np.float64)

    if ep.ndim != 1 or en.ndim != 1:
        raise ValueError("Evidence must be one-dimensional.")

    if len(ep) == 0 or len(ep) != len(en):
        raise ValueError("Invalid evidence dimensions.")

    if not np.all(np.isfinite(ep)) or not np.all(np.isfinite(en)):
        raise ValueError("Non-finite evidence.")

    if np.any(ep < 0) or np.any(en < 0):
        raise ValueError("Negative evidence is invalid.")

    if not np.isfinite(kappa) or kappa <= 0:
        raise ValueError("Kappa must be positive.")

    n = len(ep)

    if attention is None:
        a = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        a = np.asarray(attention, dtype=np.float64)

        if a.shape != (n,):
            raise ValueError("Attention shape mismatch.")

        if not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError("Invalid attention.")

        if np.sum(a) <= 0:
            raise ValueError("Attention sum must be positive.")

        a = a / np.sum(a)

    # Patient-level evidence.
    b = ep + en

    E_pos = float(np.sum(a * ep))
    E_neg = float(np.sum(a * en))

    B = E_pos + E_neg

    alpha_pos = 1.0 + E_pos
    alpha_neg = 1.0 + E_neg

    concentration = alpha_pos + alpha_neg

    p_pos = alpha_pos / concentration
    p_neg = alpha_neg / concentration

    insufficiency = 2.0 / concentration

    # Directional slice distributions.
    q = np.full((n, 2), 0.5, dtype=np.float64)

    nonzero = b > 0

    q[nonzero, 0] = ep[nonzero] / b[nonzero]
    q[nonzero, 1] = en[nonzero] / b[nonzero]

    # Evidence-aware weights.
    weighted_evidence = a * b

    if B <= 0:

        r = np.zeros(n, dtype=np.float64)
        mean_q = np.array([0.5, 0.5])
        jsd = 0.0

    else:

        r = weighted_evidence / B

        mean_q = np.sum(r[:, None] * q, axis=0)

        kl_values = []

        for i in range(n):

            if r[i] <= 0:
                kl_values.append(0.0)
                continue

            qi = q[i]

            kl = np.sum(
                qi * np.log(
                    np.maximum(qi, EPS)
                    / np.maximum(mean_q, EPS)
                )
            )

            kl_values.append(max(float(kl), 0.0))

        jsd = float(np.sum(r * np.asarray(kl_values)))

    gate = B / (B + kappa)

    raw_conflict = jsd / np.log(2.0)

    conflict = float(
        np.clip(gate * raw_conflict, 0.0, 1.0)
    )

    return {
        "total_evidence": B,
        "positive_probability": float(p_pos),
        "negative_probability": float(p_neg),
        "insufficiency": float(insufficiency),
        "evidence_gate": float(gate),
        "raw_directional_conflict": float(raw_conflict),
        "conflict": conflict,
    }


CHECKS = []
RESULTS = []


def check(name, condition, detail=""):

    passed = bool(condition)

    CHECKS.append({
        "test": name,
        "passed": passed,
        "details": detail,
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | {name}"
        + (f" | {detail}" if detail else "")
    )


def scenario(name, positive, negative, attention=None):

    result = calculate_metrics(
        positive,
        negative,
        attention,
    )

    RESULTS.append({
        "scenario": name,
        **result,
    })

    print(
        f"{name:36s} | "
        f"B={result['total_evidence']:.6f} | "
        f"U_insuff={result['insufficiency']:.6f} | "
        f"Raw conflict={result['raw_directional_conflict']:.6f} | "
        f"Conflict={result['conflict']:.6f}"
    )

    return result


def main():

    print("\nECD-MIL DIRECTIONAL CONFLICT VALIDATION")

    print("\n" + "=" * 75)
    print("TEST 1: DIRECTIONAL CONSISTENCY")
    print("=" * 75)

    positive = scenario(
        "consistent_positive_variable_strength",
        [1, 5, 10, 20],
        [0, 0, 0, 0],
    )

    negative = scenario(
        "consistent_negative_variable_strength",
        [0, 0, 0, 0],
        [1, 5, 10, 20],
    )

    check(
        "consistent_positive_zero_conflict",
        positive["conflict"] < 1e-10,
    )

    check(
        "consistent_negative_zero_conflict",
        negative["conflict"] < 1e-10,
    )

    print("\n" + "=" * 75)
    print("TEST 2: CONTRADICTORY DIRECTIONS")
    print("=" * 75)

    contradictory = scenario(
        "strong_opposing_slices",
        [10, 0, 9, 0],
        [0, 10, 0, 9],
    )

    weak = scenario(
        "weak_opposing_slices",
        [0.01, 0, 0.01, 0],
        [0, 0.01, 0, 0.01],
    )

    check(
        "strong_conflict_detected",
        contradictory["conflict"] > 0.4,
    )

    check(
        "weak_conflict_suppressed",
        weak["conflict"] < 0.1,
    )

    print("\n" + "=" * 75)
    print("TEST 3: EVIDENCE-SCALE INVARIANCE")
    print("=" * 75)

    base_positive = np.array([10, 0, 8, 0])
    base_negative = np.array([0, 10, 0, 8])

    scales = [0.001, 0.01, 0.1, 1, 10, 100, 1000]

    scale_results = []

    for scale in scales:

        result = calculate_metrics(
            base_positive * scale,
            base_negative * scale,
        )

        scale_results.append(result)

        print(
            f"Scale={scale:8.3f} | "
            f"Gate={result['evidence_gate']:.6f} | "
            f"Raw={result['raw_directional_conflict']:.6f} | "
            f"Final={result['conflict']:.6f}"
        )

    raw_values = [
        r["raw_directional_conflict"]
        for r in scale_results
    ]

    check(
        "raw_conflict_scale_invariant",
        np.allclose(
            raw_values,
            raw_values[0],
            rtol=1e-8,
            atol=1e-10,
        ),
    )

    final_values = [
        r["conflict"] for r in scale_results
    ]

    check(
        "gated_conflict_increases_with_evidence_scale",
        all(
            final_values[i] < final_values[i + 1]
            for i in range(len(final_values) - 1)
        ),
    )

    print("\n" + "=" * 75)
    print("TEST 4: ATTENTION SENSITIVITY")
    print("=" * 75)

    attention_results = {}

    attention_sets = {
        "uniform": [0.25, 0.25, 0.25, 0.25],
        "positive_focused": [0.85, 0.05, 0.05, 0.05],
        "negative_focused": [0.05, 0.85, 0.05, 0.05],
        "both_conflicts_focused": [0.45, 0.45, 0.05, 0.05],
    }

    for name, weights in attention_sets.items():

        result = scenario(
            f"attention_{name}",
            [10, 0, 0.1, 0.1],
            [0, 10, 0.1, 0.1],
            weights,
        )

        attention_results[name] = result

    check(
        "attention_changes_conflict",
        abs(
            attention_results["uniform"]["conflict"]
            - attention_results["both_conflicts_focused"]["conflict"]
        ) > 1e-5,
    )

    print("\n" + "=" * 75)
    print("TEST 5: CLASS SWAP AND PERMUTATION")
    print("=" * 75)

    ep = np.array([10, 0.1, 8, 0.2])
    en = np.array([0.1, 10, 0.2, 8])
    attention = np.array([0.2, 0.3, 0.1, 0.4])

    original = calculate_metrics(ep, en, attention)

    swapped = calculate_metrics(en, ep, attention)

    check(
        "class_swap_probability_complement",
        np.isclose(
            original["positive_probability"],
            swapped["negative_probability"],
        ),
    )

    check(
        "class_swap_insufficiency_invariant",
        np.isclose(
            original["insufficiency"],
            swapped["insufficiency"],
        ),
    )

    check(
        "class_swap_conflict_invariant",
        np.isclose(
            original["conflict"],
            swapped["conflict"],
        ),
    )

    permutation = np.array([3, 1, 0, 2])

    permuted = calculate_metrics(
        ep[permutation],
        en[permutation],
        attention[permutation],
    )

    check(
        "permutation_invariance",
        np.isclose(
            original["conflict"],
            permuted["conflict"],
        )
        and np.isclose(
            original["positive_probability"],
            permuted["positive_probability"],
        ),
    )

    print("\n" + "=" * 75)
    print("TEST 6: EXTREME NUMERICAL INPUTS")
    print("=" * 75)

    extreme_scenarios = {
        "tiny": (
            [1e-300, 1e-200, 1e-100],
            [1e-200, 1e-300, 1e-100],
        ),
        "large": (
            [1e100, 1e150, 1e200],
            [1e150, 1e100, 1e200],
        ),
        "very_large": (
            [1e250, 1e280, 1e300],
            [1e280, 1e250, 1e300],
        ),
    }

    for name, (ep_extreme, en_extreme) in extreme_scenarios.items():

        result = calculate_metrics(ep_extreme, en_extreme)

        finite = all(
            np.isfinite(value)
            for value in result.values()
        )

        check(
            f"{name}_finite_outputs",
            finite,
        )

        print(
            f"{name:20s} | "
            f"U_insuff={result['insufficiency']:.6e} | "
            f"Conflict={result['conflict']:.6f}"
        )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    with open(
        OUTPUT_DIR / "directional_conflict_results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(RESULTS[0].keys()),
        )

        writer.writeheader()
        writer.writerows(RESULTS)

    with open(
        OUTPUT_DIR / "directional_conflict_checks.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["test", "passed", "details"],
        )

        writer.writeheader()
        writer.writerows(CHECKS)

    passed = sum(c["passed"] for c in CHECKS)
    failed = len(CHECKS) - passed

    summary = {
        "experiment": "Step 19I-FB",
        "architecture": "ECD-MIL",
        "formulation": "Directional conflict v0.3 candidate",
        "total_checks": len(CHECKS),
        "passed_checks": passed,
        "failed_checks": failed,
        "status": (
            "ALL_CHECKS_PASSED"
            if failed == 0
            else "CHECKS_REQUIRE_INVESTIGATION"
        ),
        "synthetic_only": True,
    }

    with open(
        OUTPUT_DIR / "directional_conflict_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(summary, file, indent=4)

    report = [
        "# ECD-MIL Directional Conflict Validation",
        "",
        "- Synthetic evidence only.",
        "- No CT data accessed.",
        "- No model checkpoints accessed.",
        "",
        f"- Total checks: {len(CHECKS)}",
        f"- Passed: {passed}",
        f"- Failed: {failed}",
        f"- Status: {summary['status']}",
    ]

    with open(
        OUTPUT_DIR / "directional_conflict_report.md",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("\n".join(report))

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)

    print(f"Total checks : {len(CHECKS)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")
    print(f"Status       : {summary['status']}")

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
