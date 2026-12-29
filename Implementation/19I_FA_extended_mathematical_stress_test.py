
"""
Step 19I-FA
ECD-MIL v0.2 Extended Mathematical Stress Testing.

Tests:
1. Attention-weight sensitivity.
2. Evidence-scale sensitivity.
3. Asymmetric evidence distributions.
4. Extreme numerical inputs.
5. Permutation invariance.
6. Additional mathematical invariants.

Synthetic evidence only.
No CT data or existing model checkpoints are accessed.
"""

from pathlib import Path
import csv
import json
import math
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step19i_f_extended_mathematical_stress_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPSILON = 1e-12
DEFAULT_KAPPA = 2.0

# ============================================================
# CORE ECD-MIL FUNCTION
# ============================================================

def calculate_ecd_metrics(
    positive_evidence,
    negative_evidence,
    attention=None,
    kappa=DEFAULT_KAPPA,
):

    e_pos = np.asarray(positive_evidence, dtype=np.float64)
    e_neg = np.asarray(negative_evidence, dtype=np.float64)

    if e_pos.ndim != 1 or e_neg.ndim != 1:
        raise ValueError("Evidence must be one-dimensional.")

    if len(e_pos) == 0 or len(e_pos) != len(e_neg):
        raise ValueError("Evidence arrays must have equal nonzero length.")

    if not np.all(np.isfinite(e_pos)) or not np.all(np.isfinite(e_neg)):
        raise ValueError("Evidence contains non-finite values.")

    if np.any(e_pos < 0) or np.any(e_neg < 0):
        raise ValueError("Evidence must be non-negative.")

    if not np.isfinite(kappa) or kappa <= 0:
        raise ValueError("Kappa must be positive and finite.")

    n = len(e_pos)

    if attention is None:
        a = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        a = np.asarray(attention, dtype=np.float64)

        if a.shape != (n,):
            raise ValueError("Attention shape mismatch.")

        if not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError("Invalid attention weights.")

        if np.sum(a) <= EPSILON:
            raise ValueError("Attention weights must have positive sum.")

        a = a / np.sum(a)

    # --------------------------------------------------------
    # Patient-level evidence
    # --------------------------------------------------------

    b = e_pos + e_neg

    E_pos = float(np.sum(a * e_pos))
    E_neg = float(np.sum(a * e_neg))

    B = E_pos + E_neg

    alpha_pos = 1.0 + E_pos
    alpha_neg = 1.0 + E_neg

    concentration = alpha_pos + alpha_neg

    p_pos = alpha_pos / concentration
    p_neg = alpha_neg / concentration

    insufficiency = 2.0 / concentration

    # --------------------------------------------------------
    # Prior-smoothed slice distributions
    # --------------------------------------------------------

    denominator = 2.0 + b

    q_pos = (1.0 + e_pos) / denominator
    q_neg = (1.0 + e_neg) / denominator

    q = np.column_stack((q_pos, q_neg))

    # --------------------------------------------------------
    # Evidence-aware slice weights
    # --------------------------------------------------------

    weighted_evidence = a * b

    if B <= EPSILON:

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
                    np.maximum(qi, EPSILON)
                    / np.maximum(mean_q, EPSILON)
                )
            )

            kl_values.append(max(float(kl), 0.0))

        jsd = float(np.sum(r * np.asarray(kl_values)))

    # --------------------------------------------------------
    # Evidence gate and conflict
    # --------------------------------------------------------

    evidence_gate = B / (B + kappa)

    raw_conflict = jsd / np.log(2.0)

    conflict = evidence_gate * raw_conflict

    conflict = float(np.clip(conflict, 0.0, 1.0))

    return {
        "slice_count": int(n),
        "positive_evidence": E_pos,
        "negative_evidence": E_neg,
        "total_evidence": B,
        "probability_positive": float(p_pos),
        "probability_negative": float(p_neg),
        "insufficiency": float(insufficiency),
        "evidence_gate": float(evidence_gate),
        "raw_conflict": float(raw_conflict),
        "conflict": conflict,
    }

# ============================================================
# RESULT COLLECTION
# ============================================================

ALL_RESULTS = []
ALL_CHECKS = []

def record_check(name, condition, details=""):

    passed = bool(condition)

    ALL_CHECKS.append({
        "test": name,
        "passed": passed,
        "details": details,
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{name}"
        + (f" | {details}" if details else "")
    )

def record_result(test_name, scenario, result, extra=None):

    row = {
        "test": test_name,
        "scenario": scenario,
        **result,
    }

    if extra:
        row.update(extra)

    ALL_RESULTS.append(row)

# ============================================================
# TEST 1: ATTENTION-WEIGHT SENSITIVITY
# ============================================================

def test_attention_sensitivity():

    print("\n" + "=" * 75)
    print("TEST 1: ATTENTION-WEIGHT SENSITIVITY")
    print("=" * 75)

    positive = [10, 0.1, 0.1, 0.1]
    negative = [0.1, 10, 0.1, 0.1]

    attention_sets = {
        "uniform": [0.25, 0.25, 0.25, 0.25],

        "positive_slice_focused": [0.85, 0.05, 0.05, 0.05],

        "negative_slice_focused": [0.05, 0.85, 0.05, 0.05],

        "contradictory_pair_focused": [0.45, 0.45, 0.05, 0.05],
    }

    results = {}

    for name, attention in attention_sets.items():

        result = calculate_ecd_metrics(
            positive,
            negative,
            attention=attention,
        )

        results[name] = result

        record_result(
            "attention_sensitivity",
            name,
            result,
            {"attention": str(attention)},
        )

        print(
            f"{name:30s} | "
            f"P={result['probability_positive']:.6f} | "
            f"U_insuff={result['insufficiency']:.6f} | "
            f"U_conflict={result['conflict']:.6f}"
        )

    record_check(
        "attention_changes_patient_prediction",
        abs(
            results["positive_slice_focused"]["probability_positive"]
            - results["negative_slice_focused"]["probability_positive"]
        ) > 1e-4,
    )

    record_check(
        "attention_changes_conflict_when_relevant",
        abs(
            results["uniform"]["conflict"]
            - results["contradictory_pair_focused"]["conflict"]
        ) > 1e-5,
    )

# ============================================================
# TEST 2: EVIDENCE-SCALE SENSITIVITY
# ============================================================

def test_evidence_scale():

    print("\n" + "=" * 75)
    print("TEST 2: EVIDENCE-SCALE SENSITIVITY")
    print("=" * 75)

    base_positive = np.array([8, 0.1, 9, 0.2])
    base_negative = np.array([0.1, 8, 0.2, 9])

    scales = [
        0.001,
        0.01,
        0.1,
        0.5,
        1.0,
        2.0,
        10.0,
        100.0,
        1000.0,
    ]

    results = []

    for scale in scales:

        result = calculate_ecd_metrics(
            base_positive * scale,
            base_negative * scale,
        )

        record_result(
            "evidence_scale",
            f"scale_{scale}",
            result,
            {"scale": scale},
        )

        results.append(result)

        print(
            f"Scale={scale:9.3f} | "
            f"B={result['total_evidence']:.6f} | "
            f"U_insuff={result['insufficiency']:.6f} | "
            f"Raw conflict={result['raw_conflict']:.6f} | "
            f"Conflict={result['conflict']:.6f}"
        )

    # Total evidence must increase with positive scale.
    evidence_values = [
        row["total_evidence"] for row in results
    ]

    record_check(
        "evidence_increases_with_scale",
        all(
            evidence_values[i] < evidence_values[i + 1]
            for i in range(len(evidence_values) - 1)
        ),
    )

    # Insufficiency should decrease as evidence increases.
    insufficiency_values = [
        row["insufficiency"] for row in results
    ]

    record_check(
        "insufficiency_decreases_with_scale",
        all(
            insufficiency_values[i] > insufficiency_values[i + 1]
            for i in range(len(insufficiency_values) - 1)
        ),
    )

    # Probability should approach 0.5 for balanced evidence.
    record_check(
        "balanced_evidence_probability_near_half",
        all(
            abs(row["probability_positive"] - 0.5) < 0.05
            for row in results
        ),
    )

# ============================================================
# TEST 3: ASYMMETRIC EVIDENCE DISTRIBUTIONS
# ============================================================

def test_asymmetric_evidence():

    print("\n" + "=" * 75)
    print("TEST 3: ASYMMETRIC EVIDENCE DISTRIBUTIONS")
    print("=" * 75)

    scenarios = {
        "mostly_positive_slices": {
            "positive": [10, 9, 8, 7, 6],
            "negative": [0.1, 0.1, 0.1, 0.1, 0.1],
        },

        "mostly_negative_slices": {
            "positive": [0.1, 0.1, 0.1, 0.1, 0.1],
            "negative": [10, 9, 8, 7, 6],
        },

        "one_positive_four_negative": {
            "positive": [10, 0.1, 0.1, 0.1, 0.1],
            "negative": [0.1, 8, 8, 8, 8],
        },

        "four_positive_one_negative": {
            "positive": [8, 8, 8, 8, 0.1],
            "negative": [0.1, 0.1, 0.1, 0.1, 10],
        },

        "unequal_evidence_strength": {
            "positive": [100, 1, 1, 1],
            "negative": [0.1, 20, 20, 20],
        },

        "unequal_bag_attention": {
            "positive": [10, 10, 0.1, 0.1],
            "negative": [0.1, 0.1, 10, 10],
        },
    }

    for name, scenario in scenarios.items():

        result = calculate_ecd_metrics(
            scenario["positive"],
            scenario["negative"],
        )

        record_result(
            "asymmetric_evidence",
            name,
            result,
        )

        print(
            f"{name:32s} | "
            f"P={result['probability_positive']:.6f} | "
            f"U_insuff={result['insufficiency']:.6f} | "
            f"Conflict={result['conflict']:.6f}"
        )

        record_check(
            f"{name}_finite_outputs",
            all(
                np.isfinite(value)
                for value in result.values()
                if isinstance(value, (int, float))
            ),
        )

# ============================================================
# TEST 4: EXTREME NUMERICAL INPUTS
# ============================================================

def test_extreme_inputs():

    print("\n" + "=" * 75)
    print("TEST 4: EXTREME NUMERICAL INPUTS")
    print("=" * 75)

    scenarios = {
        "tiny_evidence": (
            [1e-300, 1e-200, 1e-100],
            [1e-300, 1e-200, 1e-100],
        ),

        "moderate_evidence": (
            [1, 10, 100],
            [100, 10, 1],
        ),

        "large_evidence": (
            [1e100, 1e150, 1e200],
            [1e100, 1e150, 1e200],
        ),

        "very_large_evidence": (
            [1e250, 1e280, 1e300],
            [1e250, 1e280, 1e300],
        ),

        "extreme_asymmetric_evidence": (
            [1e300, 1e-200, 1e-100],
            [1e-200, 1e300, 1e-100],
        ),
    }

    for name, (positive, negative) in scenarios.items():

        try:

            result = calculate_ecd_metrics(
                positive,
                negative,
            )

            finite = all(
                np.isfinite(value)
                for value in result.values()
                if isinstance(value, (int, float))
            )

            record_result(
                "extreme_inputs",
                name,
                result,
            )

            record_check(
                f"{name}_finite_outputs",
                finite,
            )

            print(
                f"{name:32s} | "
                f"P={result['probability_positive']:.6f} | "
                f"U_insuff={result['insufficiency']:.6e} | "
                f"Conflict={result['conflict']:.6f}"
            )

        except Exception as error:

            record_check(
                f"{name}_finite_outputs",
                False,
                str(error),
            )

# ============================================================
# TEST 5: PERMUTATION INVARIANCE
# ============================================================

def test_permutation_invariance():

    print("\n" + "=" * 75)
    print("TEST 5: PERMUTATION INVARIANCE")
    print("=" * 75)

    positive = np.array([10, 0.1, 8, 0.2, 5])
    negative = np.array([0.1, 10, 0.2, 8, 5])

    attention = np.array([0.2, 0.25, 0.15, 0.1, 0.3])

    original = calculate_ecd_metrics(
        positive,
        negative,
        attention,
    )

    permutations = [
        np.array([4, 3, 2, 1, 0]),
        np.array([2, 0, 4, 1, 3]),
        np.array([1, 3, 0, 4, 2]),
        np.array([3, 2, 1, 0, 4]),
    ]

    metrics = [
        "positive_evidence",
        "negative_evidence",
        "total_evidence",
        "probability_positive",
        "insufficiency",
        "conflict",
    ]

    all_passed = True

    for index, permutation in enumerate(permutations):

        permuted = calculate_ecd_metrics(
            positive[permutation],
            negative[permutation],
            attention[permutation],
        )

        comparison = all(
            np.isclose(
                original[key],
                permuted[key],
                rtol=1e-9,
                atol=1e-10,
            )
            for key in metrics
        )

        record_check(
            f"permutation_{index + 1}_invariance",
            comparison,
        )

        if not comparison:
            all_passed = False

    print(f"All permutations invariant: {all_passed}")

# ============================================================
# TEST 6: ADDITIONAL MATHEMATICAL INVARIANTS
# ============================================================

def test_additional_invariants():

    print("\n" + "=" * 75)
    print("TEST 6: ADDITIONAL MATHEMATICAL INVARIANTS")
    print("=" * 75)

    # Single slice must have zero conflict.
    single = calculate_ecd_metrics(
        [10],
        [0.1],
    )

    record_check(
        "single_slice_zero_conflict",
        abs(single["conflict"]) < 1e-10,
    )

    # Identical evidence distributions must have zero conflict.
    identical = calculate_ecd_metrics(
        [5, 5, 5, 5],
        [1, 1, 1, 1],
    )

    record_check(
        "identical_slice_distributions_zero_conflict",
        identical["conflict"] < 1e-10,
    )

    # Swapping positive and negative evidence must complement
    # the prediction and preserve uncertainty measures.
    original = calculate_ecd_metrics(
        [10, 0.2, 8],
        [0.2, 10, 0.1],
    )

    swapped = calculate_ecd_metrics(
        [0.2, 10, 0.1],
        [10, 0.2, 8],
    )

    record_check(
        "class_swap_complements_probability",
        np.isclose(
            original["probability_positive"],
            swapped["probability_negative"],
            atol=1e-10,
        ),
    )

    record_check(
        "class_swap_preserves_insufficiency",
        np.isclose(
            original["insufficiency"],
            swapped["insufficiency"],
            atol=1e-10,
        ),
    )

    record_check(
        "class_swap_preserves_conflict",
        np.isclose(
            original["conflict"],
            swapped["conflict"],
            atol=1e-10,
        ),
    )

    # Conflict should be zero for one class supported
    # consistently by every slice.
    positive_agreement = calculate_ecd_metrics(
        [1, 5, 10, 20],
        [0, 0, 0, 0],
    )

    negative_agreement = calculate_ecd_metrics(
        [0, 0, 0, 0],
        [1, 5, 10, 20],
    )

    record_check(
        "consistent_positive_support_low_conflict",
        positive_agreement["conflict"] < 0.01,
    )

    record_check(
        "consistent_negative_support_low_conflict",
        negative_agreement["conflict"] < 0.01,
    )

# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_csv(path, rows):

    if not rows:
        return

    fieldnames = []

    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)

def main():

    print("\nECD-MIL v0.2 EXTENDED STRESS TEST")
    print("Synthetic evidence only")
    print(f"Output: {OUTPUT_DIR}")

    test_attention_sensitivity()
    test_evidence_scale()
    test_asymmetric_evidence()
    test_extreme_inputs()
    test_permutation_invariance()
    test_additional_invariants()

    passed = sum(
        check["passed"]
        for check in ALL_CHECKS
    )

    failed = len(ALL_CHECKS) - passed

    status = (
        "ALL_CHECKS_PASSED"
        if failed == 0
        else "CHECKS_REQUIRE_INVESTIGATION"
    )

    summary = {
        "experiment": "Step 19I-FA",
        "architecture": "ECD-MIL v0.2",
        "data_type": "Synthetic evidence only",
        "total_checks": len(ALL_CHECKS),
        "passed_checks": passed,
        "failed_checks": failed,
        "status": status,
        "test_categories": [
            "attention sensitivity",
            "evidence-scale sensitivity",
            "asymmetric evidence",
            "extreme numerical inputs",
            "permutation invariance",
            "additional mathematical invariants",
        ],
    }

    save_csv(
        OUTPUT_DIR / "extended_stress_results.csv",
        ALL_RESULTS,
    )

    save_csv(
        OUTPUT_DIR / "extended_stress_checks.csv",
        ALL_CHECKS,
    )

    with open(
        OUTPUT_DIR / "extended_stress_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(summary, file, indent=4)

    report = [
        "# ECD-MIL v0.2 Extended Mathematical Stress Test",
        "",
        "## Experiment information",
        "- Synthetic evidence only.",
        "- No CT data accessed.",
        "- No model checkpoints accessed.",
        "",
        "## Results",
        f"- Total checks: {len(ALL_CHECKS)}",
        f"- Passed: {passed}",
        f"- Failed: {failed}",
        f"- Status: {status}",
        "",
        "## Test categories",
    ]

    report.extend(
        f"- {category}"
        for category in summary["test_categories"]
    )

    report.extend([
        "",
        "These results test selected mathematical properties.",
        "They do not establish clinical performance, calibration,",
        "model accuracy, or research novelty.",
    ])

    with open(
        OUTPUT_DIR / "extended_stress_report.md",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("\n".join(report))

    print("\n" + "=" * 75)
    print("FINAL EXTENDED STRESS TEST SUMMARY")
    print("=" * 75)

    print(f"Total checks : {len(ALL_CHECKS)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")
    print(f"Status       : {status}")

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file():
            print(f"  {path.name}")

    print("\nExtended stress testing completed.")

if __name__ == "__main__":
    main()