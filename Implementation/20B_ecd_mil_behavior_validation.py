
from pathlib import Path
import importlib.util
import json
import gc

import torch


# ============================================================
# STEP 20B
# ECD-MIL ARCHITECTURE BEHAVIOUR VALIDATION
#
# Tests:
# 1. Directional consistency
# 2. Strong and weak opposing evidence
# 3. Insufficiency/conflict separation
# 4. Attention sensitivity
# 5. Class-swap invariance
# 6. Controlled permutation invariance
# 7. Integrated ResNet-18 permutation invariance
# 8. Deterministic inference
# 9. Variable-length integrated bags
# 10. Extreme numerical stability
#
# No dataset is loaded.
# No training is performed.
# Existing checkpoint is read-only.
# ============================================================


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"

CHECKPOINT_PATH = (
    ROOT
    / "results"
    / "model_development"
    / "step20a_ecd_mil_architecture"
    / "ecd_mil_resnet18_architecture_initial.pt"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "model_development"
    / "step20b_ecd_mil_behavior_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMAGE_SIZE = 224
BAG_LENGTHS = [1, 2, 4, 8]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. LOAD STEP 20A ARCHITECTURE
# ============================================================

def load_architecture():

    if not MODEL_SCRIPT.exists():
        raise FileNotFoundError(
            f"Model script not found: {MODEL_SCRIPT}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "ecd_mil_step20a",
        MODEL_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load architecture module: {MODEL_SCRIPT}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = module.ECDMILResNet18(
        encoder_chunk_size=1
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


# ============================================================
# 3. TEST UTILITIES
# ============================================================

RESULTS = []


def record(name, passed, detail=""):

    passed = bool(passed)

    RESULTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
        "detail": str(detail),
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{name}"
        + (f" | {detail}" if detail else "")
    )


def finite(tensor):

    return bool(
        torch.isfinite(tensor).all().item()
    )


def close(a, b, tolerance=1e-5):

    return abs(float(a) - float(b)) <= tolerance


def memory_report():

    if not torch.cuda.is_available():
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
        }

    return {
        "allocated_mb": round(
            torch.cuda.memory_allocated() / (1024 ** 2),
            2,
        ),
        "reserved_mb": round(
            torch.cuda.memory_reserved() / (1024 ** 2),
            2,
        ),
        "peak_allocated_mb": round(
            torch.cuda.max_memory_allocated() / (1024 ** 2),
            2,
        ),
    }


def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 4. CONTROLLED DIRECTIONAL EVIDENCE TESTS
# ============================================================

def controlled_conflict(
    model,
    attention_values,
    positive_values,
    negative_values,
):

    attention = torch.tensor(
        attention_values,
        dtype=torch.float32,
        device=DEVICE,
    )

    positive = torch.tensor(
        positive_values,
        dtype=torch.float32,
        device=DEVICE,
    )

    negative = torch.tensor(
        negative_values,
        dtype=torch.float32,
        device=DEVICE,
    )

    return model.calculate_directional_conflict(
        attention,
        positive,
        negative,
    )


# ============================================================
# TEST 1: DIRECTIONAL CONSISTENCY
# ============================================================

def test_directional_consistency(model):

    print("\n" + "=" * 76)
    print("TEST 1: DIRECTIONAL CONSISTENCY")
    print("=" * 76)

    positive_result = controlled_conflict(
        model,
        [0.25, 0.25, 0.50],
        [1.0, 5.0, 20.0],
        [0.0, 0.0, 0.0],
    )

    negative_result = controlled_conflict(
        model,
        [0.25, 0.25, 0.50],
        [0.0, 0.0, 0.0],
        [1.0, 5.0, 20.0],
    )

    positive_conflict = (
        positive_result["conflict"].item()
    )

    negative_conflict = (
        negative_result["conflict"].item()
    )

    record(
        "consistent_positive_zero_conflict",
        positive_conflict < 1e-5,
        f"conflict={positive_conflict:.8f}",
    )

    record(
        "consistent_negative_zero_conflict",
        negative_conflict < 1e-5,
        f"conflict={negative_conflict:.8f}",
    )


# ============================================================
# TEST 2: STRONG AND WEAK OPPOSING EVIDENCE
# ============================================================

def test_opposing_evidence(model):

    print("\n" + "=" * 76)
    print("TEST 2: STRONG AND WEAK OPPOSING EVIDENCE")
    print("=" * 76)

    strong = controlled_conflict(
        model,
        [0.5, 0.5],
        [10.0, 0.0],
        [0.0, 10.0],
    )

    weak = controlled_conflict(
        model,
        [0.5, 0.5],
        [0.01, 0.0],
        [0.0, 0.01],
    )

    strong_conflict = strong["conflict"].item()
    weak_conflict = weak["conflict"].item()

    strong_raw = strong["raw_jsd"].item()
    weak_raw = weak["raw_jsd"].item()

    print(
        f"Strong: raw={strong_raw:.6f}, "
        f"final={strong_conflict:.6f}"
    )

    print(
        f"Weak: raw={weak_raw:.6f}, "
        f"final={weak_conflict:.6f}"
    )

    record(
        "strong_opposing_evidence_detected",
        strong_conflict > 0.5,
        f"conflict={strong_conflict:.6f}",
    )

    record(
        "weak_opposing_evidence_suppressed",
        weak_conflict < 0.01,
        f"conflict={weak_conflict:.6f}",
    )

    # For two classes, maximum JSD in nats is ln(2).
    # Therefore, a threshold above 0.693147 is impossible.
    max_binary_jsd = 0.6931471805599453

    record(
        "raw_directional_conflict_high_for_both",
        (
            strong_raw > max_binary_jsd - 1e-5
            and weak_raw > max_binary_jsd - 1e-5
        ),
        (
            f"strong_raw={strong_raw:.6f}, "
            f"weak_raw={weak_raw:.6f}, "
            f"maximum_binary_jsd={max_binary_jsd:.6f}"
        ),
    )


# ============================================================
# TEST 3: INSUFFICIENCY AND CONFLICT SEPARATION
# ============================================================

def test_insufficiency_separation(model):

    print("\n" + "=" * 76)
    print("TEST 3: INSUFFICIENCY AND CONFLICT SEPARATION")
    print("=" * 76)

    strong_positive = [10.0, 0.0]
    strong_negative = [0.0, 10.0]

    weak_positive = [0.01, 0.0]
    weak_negative = [0.0, 0.01]

    strong_attention = [0.5, 0.5]
    weak_attention = [0.5, 0.5]

    strong = controlled_conflict(
        model,
        strong_attention,
        strong_positive,
        strong_negative,
    )

    weak = controlled_conflict(
        model,
        weak_attention,
        weak_positive,
        weak_negative,
    )

    # Attention-weighted total evidence.
    strong_total = sum(
        a * (p + n)
        for a, p, n in zip(
            strong_attention,
            strong_positive,
            strong_negative,
        )
    )

    weak_total = sum(
        a * (p + n)
        for a, p, n in zip(
            weak_attention,
            weak_positive,
            weak_negative,
        )
    )

    # ECD-MIL insufficiency definition.
    strong_insufficiency = (
        2.0 / (2.0 + strong_total)
    )

    weak_insufficiency = (
        2.0 / (2.0 + weak_total)
    )

    strong_conflict = strong["conflict"].item()
    weak_conflict = weak["conflict"].item()

    print(
        f"Strong opposing evidence: "
        f"total={strong_total:.6f}, "
        f"insufficiency={strong_insufficiency:.6f}, "
        f"conflict={strong_conflict:.6f}"
    )

    print(
        f"Weak opposing evidence: "
        f"total={weak_total:.6f}, "
        f"insufficiency={weak_insufficiency:.6f}, "
        f"conflict={weak_conflict:.6f}"
    )

    record(
        "strong_evidence_low_insufficiency",
        strong_insufficiency < 0.5,
        f"insufficiency={strong_insufficiency:.6f}",
    )

    record(
        "weak_evidence_high_insufficiency",
        weak_insufficiency > 0.9,
        f"insufficiency={weak_insufficiency:.6f}",
    )

    record(
        "strong_and_weak_conflict_separated",
        strong_conflict > weak_conflict,
        (
            f"strong={strong_conflict:.6f}, "
            f"weak={weak_conflict:.6f}"
        ),
    )


# ============================================================
# TEST 4: ATTENTION SENSITIVITY
# ============================================================

def test_attention_sensitivity(model):

    print("\n" + "=" * 76)
    print("TEST 4: ATTENTION SENSITIVITY")
    print("=" * 76)

    positive = [10.0, 0.0]
    negative = [0.0, 10.0]

    uniform = controlled_conflict(
        model,
        [0.5, 0.5],
        positive,
        negative,
    )

    positive_focused = controlled_conflict(
        model,
        [0.99, 0.01],
        positive,
        negative,
    )

    negative_focused = controlled_conflict(
        model,
        [0.01, 0.99],
        positive,
        negative,
    )

    values = {
        "uniform": uniform["conflict"].item(),
        "positive_focused": (
            positive_focused["conflict"].item()
        ),
        "negative_focused": (
            negative_focused["conflict"].item()
        ),
    }

    for name, value in values.items():
        print(f"{name:24s}: {value:.6f}")

    record(
        "attention_changes_conflict",
        (
            values["uniform"]
            > values["positive_focused"]
        ),
    )

    record(
        "symmetric_attention_results",
        close(
            values["positive_focused"],
            values["negative_focused"],
            tolerance=1e-5,
        ),
    )


# ============================================================
# TEST 5: CLASS-SWAP INVARIANCE
# ============================================================

def test_class_swap(model):

    print("\n" + "=" * 76)
    print("TEST 5: CLASS-SWAP INVARIANCE")
    print("=" * 76)

    original = controlled_conflict(
        model,
        [0.3, 0.7],
        [8.0, 0.0],
        [0.0, 6.0],
    )

    swapped = controlled_conflict(
        model,
        [0.3, 0.7],
        [0.0, 6.0],
        [8.0, 0.0],
    )

    original_conflict = original["conflict"].item()
    swapped_conflict = swapped["conflict"].item()

    record(
        "class_swap_conflict_invariant",
        close(
            original_conflict,
            swapped_conflict,
        ),
        (
            f"original={original_conflict:.8f}, "
            f"swapped={swapped_conflict:.8f}"
        ),
    )


# ============================================================
# TEST 6: CONTROLLED PERMUTATION INVARIANCE
# ============================================================

def test_controlled_permutation(model):

    print("\n" + "=" * 76)
    print("TEST 6: CONTROLLED PERMUTATION INVARIANCE")
    print("=" * 76)

    original = controlled_conflict(
        model,
        [0.2, 0.3, 0.5],
        [10.0, 0.0, 2.0],
        [0.0, 10.0, 0.0],
    )

    # Same permutation applied to all bag-level values.
    permutation = [2, 0, 1]

    attention = [0.2, 0.3, 0.5]
    positive = [10.0, 0.0, 2.0]
    negative = [0.0, 10.0, 0.0]

    permuted = controlled_conflict(
        model,
        [attention[i] for i in permutation],
        [positive[i] for i in permutation],
        [negative[i] for i in permutation],
    )

    difference = abs(
        original["conflict"].item()
        - permuted["conflict"].item()
    )

    record(
        "controlled_permutation_invariance",
        difference < 1e-5,
        f"difference={difference:.10f}",
    )


# ============================================================
# 7. INTEGRATED RESNET-18 TESTS
# ============================================================

def test_integrated_permutation(model):

    print("\n" + "=" * 76)
    print("TEST 7: INTEGRATED RESNET-18 PERMUTATION INVARIANCE")
    print("=" * 76)

    model.eval()

    ct_bag = torch.rand(
        3,
        1,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE,
    )

    permutation = torch.tensor(
        [2, 0, 1],
        device=DEVICE,
    )

    permuted_bag = ct_bag[permutation]

    with torch.inference_mode():

        original = model(ct_bag)
        permuted = model(permuted_bag)

    probability_difference = torch.max(
        torch.abs(
            original["probability"]
            - permuted["probability"]
        )
    ).item()

    conflict_difference = abs(
        original["conflict"].item()
        - permuted["conflict"].item()
    )

    insufficiency_difference = abs(
        original["insufficiency"].item()
        - permuted["insufficiency"].item()
    )

    record(
        "integrated_probability_permutation_invariance",
        probability_difference < 1e-5,
        f"difference={probability_difference:.10f}",
    )

    record(
        "integrated_conflict_permutation_invariance",
        conflict_difference < 1e-5,
        f"difference={conflict_difference:.10f}",
    )

    record(
        "integrated_insufficiency_permutation_invariance",
        insufficiency_difference < 1e-5,
        f"difference={insufficiency_difference:.10f}",
    )


# ============================================================
# 8. DETERMINISTIC INFERENCE
# ============================================================

def test_deterministic_inference(model):

    print("\n" + "=" * 76)
    print("TEST 8: DETERMINISTIC INFERENCE")
    print("=" * 76)

    model.eval()

    ct_bag = torch.rand(
        2,
        1,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE,
    )

    with torch.inference_mode():

        first = model(ct_bag)
        second = model(ct_bag)

    difference = torch.max(
        torch.abs(
            first["probability"]
            - second["probability"]
        )
    ).item()

    record(
        "deterministic_probability",
        difference < 1e-7,
        f"difference={difference:.12f}",
    )


# ============================================================
# 9. VARIABLE-LENGTH INTEGRATED BAGS
# ============================================================

def test_variable_bag_lengths(model):

    print("\n" + "=" * 76)
    print("TEST 9: VARIABLE-LENGTH INTEGRATED BAGS")
    print("=" * 76)

    model.eval()

    bag_results = []

    for n in BAG_LENGTHS:

        clear_memory()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        ct_bag = torch.rand(
            n,
            1,
            IMAGE_SIZE,
            IMAGE_SIZE,
            device=DEVICE,
        )

        output = None

        try:

            with torch.inference_mode():
                output = model(ct_bag)

            valid = (
                output["probability"].shape == (2,)
                and output["attention"].shape == (n,)
                and finite(output["probability"])
                and finite(output["conflict"])
                and finite(output["insufficiency"])
                and abs(
                    output["attention"].sum().item() - 1.0
                ) < 1e-5
                and abs(
                    output["probability"].sum().item() - 1.0
                ) < 1e-5
            )

            record(
                f"integrated_bag_length_{n}",
                valid,
                (
                    f"conflict={output['conflict'].item():.6f}, "
                    f"insufficiency="
                    f"{output['insufficiency'].item():.6f}"
                ),
            )

            bag_results.append({
                "bag_length": n,
                "valid": valid,
                "gpu_memory": memory_report(),
            })

        except RuntimeError as error:

            record(
                f"integrated_bag_length_{n}",
                False,
                str(error),
            )

            if "out of memory" in str(error).lower():
                clear_memory()

        finally:

            del ct_bag

            if output is not None:
                del output

            clear_memory()

    return bag_results


# ============================================================
# 10. EXTREME NUMERICAL STABILITY
# ============================================================

def test_extreme_evidence(model):

    print("\n" + "=" * 76)
    print("TEST 10: EXTREME EVIDENCE NUMERICAL STABILITY")
    print("=" * 76)

    cases = [
        {
            "name": "tiny_evidence",
            "positive": [1e-20, 0.0],
            "negative": [0.0, 1e-20],
        },
        {
            "name": "large_evidence",
            "positive": [1e20, 0.0],
            "negative": [0.0, 1e20],
        },
        {
            "name": "extreme_evidence",
            "positive": [1e30, 0.0],
            "negative": [0.0, 1e30],
        },
    ]

    for case in cases:

        result = controlled_conflict(
            model,
            [0.5, 0.5],
            case["positive"],
            case["negative"],
        )

        valid = (
            finite(result["raw_jsd"])
            and finite(result["conflict"])
            and finite(result["conflict_gate"])
            and 0.0 <= result["conflict"].item() <= 1.0
        )

        record(
            case["name"],
            valid,
            (
                f"raw={result['raw_jsd'].item():.6f}, "
                f"conflict={result['conflict'].item():.6f}"
            ),
        )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("\nECD-MIL STEP 20B")
    print("ARCHITECTURE BEHAVIOUR VALIDATION")
    print("=" * 76)

    print(f"PyTorch version : {torch.__version__}")
    print(f"Device          : {DEVICE}")

    if torch.cuda.is_available():

        print(
            f"GPU             : "
            f"{torch.cuda.get_device_name(0)}"
        )

        gpu_memory_gb = (
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3)
        )

        print(
            f"GPU capacity    : {gpu_memory_gb:.2f} GB"
        )

    model, checkpoint = load_architecture()

    print("\nLoaded checkpoint:")
    print(CHECKPOINT_PATH)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Model parameters: {parameter_count:,}")

    # Controlled mathematical tests.
    test_directional_consistency(model)
    test_opposing_evidence(model)
    test_insufficiency_separation(model)
    test_attention_sensitivity(model)
    test_class_swap(model)
    test_controlled_permutation(model)

    # Integrated neural-network tests.
    test_integrated_permutation(model)
    test_deterministic_inference(model)

    bag_results = test_variable_bag_lengths(model)

    # Numerical stability.
    test_extreme_evidence(model)

    clear_memory()

    passed = sum(
        item["status"] == "PASS"
        for item in RESULTS
    )

    failed = len(RESULTS) - passed

    summary = {
        "step": "20B",
        "architecture": "ECD-MIL-ResNet18",
        "validation_type": (
            "mathematical_and_integrated_behavior"
        ),
        "synthetic_only": True,
        "training_performed": False,
        "dataset_loaded": False,
        "checkpoint_used": str(CHECKPOINT_PATH),
        "device": str(DEVICE),
        "parameter_count": parameter_count,
        "bag_results": bag_results,
        "tests": RESULTS,
        "total_checks": len(RESULTS),
        "passed": passed,
        "failed": failed,
        "status": (
            "ALL_CHECKS_PASSED"
            if failed == 0
            else "CHECKS_FAILED"
        ),
        "final_gpu_memory": memory_report(),
    }

    summary_path = (
        OUTPUT_DIR
        / "step20b_behavior_validation_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
        )

    print("\n" + "=" * 76)
    print("STEP 20B FINAL SUMMARY")
    print("=" * 76)

    print(f"Total checks : {len(RESULTS)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")

    print(
        f"Status       : {summary['status']}"
    )

    print(f"\nOutput directory:\n{OUTPUT_DIR}")
    print(f"\nSummary:\n{summary_path}")

    print(
        "\nNote: Synthetic behaviour validation does not "
        "establish trained-model performance or clinical validity."
    )


if __name__ == "__main__":
    main()
