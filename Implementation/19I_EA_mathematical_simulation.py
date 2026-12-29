
"""
Step 19I-EA
ECD-MIL v0.2 mathematical simulation and stress testing.

Purpose:
1. Validate evidence insufficiency.
2. Validate evidence-gated inter-slice conflict.
3. Test controlled evidence scenarios.
4. Test bag-size invariance.
5. Test kappa sensitivity.
6. Compare float32 and float64 numerical behaviour.

This script uses synthetic evidence only.
It does not access CT datasets or model checkpoints.
"""

from pathlib import Path
import json
import csv
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step19i_e_mathematical_simulation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPSILON = 1e-12
DEFAULT_KAPPA = 2.0

np.set_printoptions(precision=8, suppress=True)


# ============================================================
# CORE MATHEMATICAL FUNCTIONS
# ============================================================

def calculate_ecd_metrics(
    positive_evidence,
    negative_evidence,
    attention=None,
    kappa=DEFAULT_KAPPA,
    dtype=np.float64,
):
    """
    Calculate ECD-MIL v0.2 mathematical outputs.

    Inputs:
        positive_evidence: positive evidence per slice
        negative_evidence: negative evidence per slice
        attention: normalized slice attention weights
        kappa: evidence-gate scale
        dtype: numerical precision

    Returns:
        Patient-level evidence and uncertainty metrics.
    """

    e_pos = np.asarray(positive_evidence, dtype=dtype)
    e_neg = np.asarray(negative_evidence, dtype=dtype)

    if e_pos.ndim != 1 or e_neg.ndim != 1:
        raise ValueError("Evidence arrays must be one-dimensional.")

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
        a = np.full(n, 1.0 / n, dtype=dtype)
    else:
        a = np.asarray(attention, dtype=dtype)

        if a.shape != (n,):
            raise ValueError("Attention shape does not match evidence.")

        if not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError("Attention must be finite and non-negative.")

        attention_sum = np.sum(a)

        if attention_sum <= EPSILON:
            raise ValueError("Attention weights must have positive sum.")

        a = a / attention_sum

    # --------------------------------------------------------
    # Patient-level weighted evidence
    # --------------------------------------------------------

    b = e_pos + e_neg

    E_pos = np.sum(a * e_pos)
    E_neg = np.sum(a * e_neg)

    B = E_pos + E_neg

    alpha_pos = 1.0 + E_pos
    alpha_neg = 1.0 + E_neg

    concentration = alpha_pos + alpha_neg

    probability_positive = alpha_pos / concentration
    probability_negative = alpha_neg / concentration

    insufficiency = 2.0 / concentration

    # --------------------------------------------------------
    # Prior-smoothed slice distributions
    # --------------------------------------------------------

    slice_denominator = 2.0 + b

    q_pos = (1.0 + e_pos) / slice_denominator
    q_neg = (1.0 + e_neg) / slice_denominator

    q = np.column_stack((q_pos, q_neg))

    # --------------------------------------------------------
    # Evidence-aware slice weights
    # --------------------------------------------------------

    weighted_evidence = a * b

    if B <= EPSILON:
        r = np.zeros(n, dtype=dtype)
        mean_q = np.array([0.5, 0.5], dtype=dtype)
        jsd = 0.0
    else:
        r = weighted_evidence / B

        mean_q = np.sum(r[:, None] * q, axis=0)

        # ----------------------------------------------------
        # Weighted Jensen-Shannon divergence
        # ----------------------------------------------------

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
    # Evidence gate
    # --------------------------------------------------------

    evidence_gate = B / (B + kappa)

    conflict_raw_normalized = jsd / np.log(2.0)

    conflict = evidence_gate * conflict_raw_normalized

    conflict = float(np.clip(conflict, 0.0, 1.0))

    return {
        "slice_count": int(n),
        "positive_evidence": float(E_pos),
        "negative_evidence": float(E_neg),
        "total_evidence": float(B),
        "alpha_positive": float(alpha_pos),
        "alpha_negative": float(alpha_neg),
        "concentration": float(concentration),
        "probability_positive": float(probability_positive),
        "probability_negative": float(probability_negative),
        "insufficiency": float(insufficiency),
        "evidence_gate": float(evidence_gate),
        "raw_jsd": float(jsd),
        "raw_conflict_normalized": float(conflict_raw_normalized),
        "conflict": float(conflict),
        "attention_sum": float(np.sum(a)),
        "evidence_weight_sum": float(np.sum(r)),
    }


# ============================================================
# SYNTHETIC SCENARIOS
# ============================================================

SCENARIOS = {
    "zero_evidence": {
        "positive": [0, 0, 0, 0],
        "negative": [0, 0, 0, 0],
        "expected": "High insufficiency, zero conflict",
    },

    "weak_consistent_evidence": {
        "positive": [0.05, 0.05, 0.05, 0.05],
        "negative": [0.02, 0.02, 0.02, 0.02],
        "expected": "High insufficiency, low conflict",
    },

    "strong_positive_agreement": {
        "positive": [8, 9, 8, 10],
        "negative": [0.2, 0.1, 0.3, 0.2],
        "expected": "Low insufficiency, low conflict",
    },

    "strong_negative_agreement": {
        "positive": [0.2, 0.1, 0.3, 0.2],
        "negative": [8, 9, 8, 10],
        "expected": "Low insufficiency, low conflict",
    },

    "strong_contradictory_evidence": {
        "positive": [10, 0.1, 9, 0.2],
        "negative": [0.1, 10, 0.2, 9],
        "expected": "Low insufficiency, high conflict",
    },

    "one_weak_outlier": {
        "positive": [8, 8, 8, 8, 0.05],
        "negative": [0.1, 0.1, 0.1, 0.1, 0.05],
        "expected": "Low conflict contribution from weak outlier",
    },

    "one_strong_contradictory_slice": {
        "positive": [8, 8, 8, 8, 0.1],
        "negative": [0.1, 0.1, 0.1, 0.1, 8],
        "expected": "Conflict increases due to strong outlier",
    },
}


# ============================================================
# TEST 1: SCENARIO SIMULATION
# ============================================================

def run_scenario_tests():

    rows = []

    print("\n" + "=" * 75)
    print("TEST 1: SYNTHETIC EVIDENCE SCENARIOS")
    print("=" * 75)

    for name, scenario in SCENARIOS.items():

        result = calculate_ecd_metrics(
            scenario["positive"],
            scenario["negative"],
            kappa=DEFAULT_KAPPA,
        )

        row = {
            "scenario": name,
            "expected_behaviour": scenario["expected"],
            **result,
        }

        rows.append(row)

        print(f"\nScenario: {name}")
        print(f"Expected: {scenario['expected']}")
        print(f"Total evidence: {result['total_evidence']:.8f}")
        print(f"Positive probability: {result['probability_positive']:.8f}")
        print(f"Insufficiency: {result['insufficiency']:.8f}")
        print(f"Evidence gate: {result['evidence_gate']:.8f}")
        print(f"Raw normalized conflict: {result['raw_conflict_normalized']:.8f}")
        print(f"Final conflict: {result['conflict']:.8f}")

    return rows


# ============================================================
# TEST 2: BAG-SIZE INVARIANCE
# ============================================================

def run_bag_size_test():

    print("\n" + "=" * 75)
    print("TEST 2: BAG-SIZE INVARIANCE")
    print("=" * 75)

    rows = []

    for n in [1, 2, 4, 8, 16, 32, 64]:

        positive = np.full(n, 5.0)
        negative = np.full(n, 0.2)

        result = calculate_ecd_metrics(
            positive,
            negative,
            kappa=DEFAULT_KAPPA,
        )

        rows.append({
            "slice_count": n,
            "total_evidence": result["total_evidence"],
            "insufficiency": result["insufficiency"],
            "conflict": result["conflict"],
        })

        print(
            f"N={n:2d} | "
            f"B={result['total_evidence']:.8f} | "
            f"U_insuff={result['insufficiency']:.8f} | "
            f"U_conflict={result['conflict']:.8f}"
        )

    values = [row["total_evidence"] for row in rows]

    assert np.allclose(values, values[0], atol=1e-10), (
        "Bag-size invariance failed for identical slices."
    )

    return rows


# ============================================================
# TEST 3: KAPPA SENSITIVITY
# ============================================================

def run_kappa_test():

    print("\n" + "=" * 75)
    print("TEST 3: KAPPA SENSITIVITY")
    print("=" * 75)

    positive = [10, 0.1, 9, 0.2]
    negative = [0.1, 10, 0.2, 9]

    rows = []

    for kappa in [0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100]:

        result = calculate_ecd_metrics(
            positive,
            negative,
            kappa=kappa,
        )

        rows.append({
            "kappa": kappa,
            "total_evidence": result["total_evidence"],
            "evidence_gate": result["evidence_gate"],
            "raw_conflict": result["raw_conflict_normalized"],
            "final_conflict": result["conflict"],
        })

        print(
            f"Kappa={kappa:7.2f} | "
            f"Gate={result['evidence_gate']:.8f} | "
            f"Raw conflict={result['raw_conflict_normalized']:.8f} | "
            f"Final conflict={result['conflict']:.8f}"
        )

    return rows


# ============================================================
# TEST 4: NUMERICAL PRECISION
# ============================================================

def run_precision_test():

    print("\n" + "=" * 75)
    print("TEST 4: FLOAT32 VS FLOAT64")
    print("=" * 75)

    positive = [0.001, 2.5, 10, 0.05, 7.5]
    negative = [0.002, 0.5, 0.1, 0.05, 8.0]

    result64 = calculate_ecd_metrics(
        positive,
        negative,
        kappa=DEFAULT_KAPPA,
        dtype=np.float64,
    )

    result32 = calculate_ecd_metrics(
        positive,
        negative,
        kappa=DEFAULT_KAPPA,
        dtype=np.float32,
    )

    keys = [
        "total_evidence",
        "probability_positive",
        "insufficiency",
        "evidence_gate",
        "raw_conflict_normalized",
        "conflict",
    ]

    rows = []

    for key in keys:

        difference = abs(result64[key] - result32[key])

        rows.append({
            "metric": key,
            "float64": result64[key],
            "float32": result32[key],
            "absolute_difference": difference,
        })

        print(
            f"{key:30s} | "
            f"float64={result64[key]:.10f} | "
            f"float32={result32[key]:.10f} | "
            f"diff={difference:.10e}"
        )

    return rows


# ============================================================
# TEST 5: MATHEMATICAL INVARIANTS
# ============================================================

def run_invariant_tests(scenario_rows):

    print("\n" + "=" * 75)
    print("TEST 5: MATHEMATICAL INVARIANTS")
    print("=" * 75)

    checks = []

    for row in scenario_rows:

        name = row["scenario"]

        checks.append({
            "test": f"{name}_probability_sum",
            "passed": abs(
                row["probability_positive"]
                + row["probability_negative"] - 1
            ) < 1e-10,
        })

        checks.append({
            "test": f"{name}_insufficiency_bounds",
            "passed": (
                0 <= row["insufficiency"] <= 1
            ),
        })

        checks.append({
            "test": f"{name}_conflict_bounds",
            "passed": (
                0 <= row["conflict"] <= 1
            ),
        })

        checks.append({
            "test": f"{name}_attention_sum",
            "passed": abs(row["attention_sum"] - 1) < 1e-10,
        })

        checks.append({
            "test": f"{name}_evidence_weight_sum",
            "passed": (
                row["total_evidence"] <= EPSILON
                or abs(row["evidence_weight_sum"] - 1) < 1e-10
            ),
        })

    for check in checks:
        print(
            f"{'PASS' if check['passed'] else 'FAIL'} | "
            f"{check['test']}"
        )

    return checks


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_csv(path, rows):

    if not rows:
        return

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    print("\nECD-MIL v0.2 MATHEMATICAL SIMULATION")
    print("Synthetic evidence only")
    print(f"Output directory: {OUTPUT_DIR}")

    scenario_rows = run_scenario_tests()

    bag_rows = run_bag_size_test()

    kappa_rows = run_kappa_test()

    precision_rows = run_precision_test()

    invariant_checks = run_invariant_tests(scenario_rows)

    # --------------------------------------------------------
    # Explicit expected-behaviour checks
    # --------------------------------------------------------

    scenario_map = {
        row["scenario"]: row
        for row in scenario_rows
    }

    zero = scenario_map["zero_evidence"]

    weak = scenario_map["weak_consistent_evidence"]

    positive = scenario_map["strong_positive_agreement"]

    negative = scenario_map["strong_negative_agreement"]

    conflict = scenario_map["strong_contradictory_evidence"]

    weak_outlier = scenario_map["one_weak_outlier"]

    strong_outlier = scenario_map[
        "one_strong_contradictory_slice"
    ]

    expected_checks = [
        {
            "test": "zero_evidence_insufficiency",
            "passed": abs(zero["insufficiency"] - 1.0) < 1e-10,
        },
        {
            "test": "zero_evidence_conflict",
            "passed": abs(zero["conflict"]) < 1e-10,
        },
        {
            "test": "weak_evidence_high_insufficiency",
            "passed": weak["insufficiency"] > 0.8,
        },
        {
            "test": "positive_agreement_low_conflict",
            "passed": positive["conflict"] < 0.1,
        },
        {
            "test": "negative_agreement_low_conflict",
            "passed": negative["conflict"] < 0.1,
        },
        {
            "test": "strong_conflict_detected",
            "passed": (
                conflict["raw_conflict_normalized"] > 0.5
                and conflict["conflict"] > 0.4
            ),
        },
        {
            "test": "strong_outlier_more_conflict_than_weak_outlier",
            "passed": (
                strong_outlier["conflict"]
                > weak_outlier["conflict"]
            ),
        },
    ]

    all_checks = invariant_checks + expected_checks

    for check in expected_checks:
        print(
            f"{'PASS' if check['passed'] else 'FAIL'} | "
            f"{check['test']}"
        )

    passed = sum(item["passed"] for item in all_checks)
    failed = len(all_checks) - passed

    # --------------------------------------------------------
    # Save CSV outputs
    # --------------------------------------------------------

    save_csv(
        OUTPUT_DIR / "scenario_results.csv",
        scenario_rows,
    )

    save_csv(
        OUTPUT_DIR / "bag_size_results.csv",
        bag_rows,
    )

    save_csv(
        OUTPUT_DIR / "kappa_sensitivity_results.csv",
        kappa_rows,
    )

    save_csv(
        OUTPUT_DIR / "precision_comparison.csv",
        precision_rows,
    )

    save_csv(
        OUTPUT_DIR / "mathematical_checks.csv",
        all_checks,
    )

    # --------------------------------------------------------
    # JSON summary
    # --------------------------------------------------------

    summary = {
        "experiment": "Step 19I-EA",
        "architecture": "ECD-MIL v0.2",
        "data_type": "Synthetic evidence only",
        "default_kappa": DEFAULT_KAPPA,
        "total_checks": len(all_checks),
        "passed_checks": passed,
        "failed_checks": failed,
        "status": (
            "ALL_CHECKS_PASSED"
            if failed == 0
            else "CHECKS_REQUIRE_INVESTIGATION"
        ),
        "scenario_count": len(scenario_rows),
        "bag_size_test_count": len(bag_rows),
        "kappa_test_count": len(kappa_rows),
        "precision_test_count": len(precision_rows),
    }

    with open(
        OUTPUT_DIR / "simulation_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # Markdown report
    # --------------------------------------------------------

    report = []

    report.append("# ECD-MIL v0.2 Mathematical Simulation")
    report.append("")
    report.append("## Experiment information")
    report.append("- Synthetic evidence only.")
    report.append("- No CT data accessed.")
    report.append("- No model checkpoints accessed.")
    report.append(f"- Default kappa: {DEFAULT_KAPPA}")
    report.append("")
    report.append("## Scenario results")
    report.append("")
    report.append(
        "| Scenario | Evidence | Insufficiency | Conflict |"
    )
    report.append("|---|---:|---:|---:|")

    for row in scenario_rows:

        report.append(
            f"| {row['scenario']} "
            f"| {row['total_evidence']:.6f} "
            f"| {row['insufficiency']:.6f} "
            f"| {row['conflict']:.6f} |"
        )

    report.append("")
    report.append("## Mathematical checks")
    report.append(f"- Total checks: {len(all_checks)}")
    report.append(f"- Passed: {passed}")
    report.append(f"- Failed: {failed}")
    report.append("")
    report.append(f"## Status: {summary['status']}")
    report.append("")
    report.append(
        "These simulations validate mathematical behaviour "
        "under selected synthetic conditions only. They do not "
        "establish clinical performance, calibration, model "
        "accuracy, or research novelty."
    )

    with open(
        OUTPUT_DIR / "simulation_report.md",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("\n".join(report))

    print("\n" + "=" * 75)
    print("FINAL SIMULATION SUMMARY")
    print("=" * 75)

    print(f"Total checks : {len(all_checks)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")
    print(f"Status       : {summary['status']}")

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file():
            print(f"  {path.name}")

    print("\nSimulation completed.")


if __name__ == "__main__":
    main()
