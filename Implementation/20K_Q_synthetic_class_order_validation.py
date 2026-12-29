from pathlib import Path
import ast
import importlib.util
import math
import gc
import traceback

import torch
import torch.nn.functional as F

# ============================================================
# STEP 20K-Q
# SYNTHETIC VALIDATION OF CORRECTED ECD-MIL CLASS ORDERING
#
# Synthetic data only.
# No research dataset loaded.
# No optimizer updates.
# No historical checkpoints loaded or modified.
# No training started.
# No output files created.
# ============================================================

ROOT = Path(__file__).resolve().parent

ARCHITECTURE_SCRIPT = ROOT / "20A_ecd_mil_resnet18.py"
TRAINING_SCRIPT = ROOT / "20H_train_ecd_mil_v2_optimized.py"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 20261227
IMAGE_SIZE = 224
INPUT_CHANNELS = 1

TEST_RESULTS = []

# ============================================================
# 1. UTILITIES
# ============================================================

def record(name, passed, detail=""):

    passed = bool(passed)

    TEST_RESULTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
        "detail": str(detail),
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | {name}"
        + (f" | {detail}" if detail else "")
    )

def finite_tensor(tensor):

    return bool(
        torch.isfinite(tensor).all().item()
    )

def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def load_architecture():

    if not ARCHITECTURE_SCRIPT.exists():
        raise FileNotFoundError(ARCHITECTURE_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "ecd_mil_20kq_architecture",
        ARCHITECTURE_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load 20A architecture."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module

def load_optimized_forward():

    """
    Extract the exact forward_stable() function from 20H.

    This avoids importing the complete training script,
    creating output directories, or executing training code.
    """

    if not TRAINING_SCRIPT.exists():
        raise FileNotFoundError(TRAINING_SCRIPT)

    source = TRAINING_SCRIPT.read_text(
        encoding="utf-8"
    )

    parsed = ast.parse(source)

    function_node = None

    for node in parsed.body:

        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "forward_stable"
        ):
            function_node = node
            break

    if function_node is None:
        raise RuntimeError(
            "forward_stable() was not found in 20H."
        )

    isolated_module = ast.Module(
        body=[function_node],
        type_ignores=[],
    )

    ast.fix_missing_locations(isolated_module)

    namespace = {
        "torch": torch,
        "F": F,
        "AMP_ENABLED": True,
        "finite_tensor": finite_tensor,
    }

    exec(
        compile(
            isolated_module,
            str(TRAINING_SCRIPT),
            "exec",
        ),
        namespace,
    )

    return namespace["forward_stable"]

# ============================================================
# 2. MAIN
# ============================================================

def main():

    print("\nSTEP 20K-Q: SYNTHETIC CLASS-ORDER VALIDATION")
    print("=" * 78)

    print("PyTorch version :", torch.__version__)
    print("Device          :", DEVICE)
    print("CUDA available  :", torch.cuda.is_available())

    if DEVICE.type != "cuda":
        raise RuntimeError(
            "CUDA is unavailable. Check the configured "
            "PyTorch CUDA environment before proceeding."
        )

    print(
        "GPU             :",
        torch.cuda.get_device_name(0),
    )

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    architecture = load_architecture()
    forward_stable = load_optimized_forward()

    print("\nBoth source implementations loaded.")

    # --------------------------------------------------------
    # TEST 1: FRESH MODEL INITIALIZATION
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("TEST 1: FRESH MODEL INITIALIZATION")
    print("=" * 78)

    model = architecture.ECDMILResNet18(
        encoder_chunk_size=1
    ).to(DEVICE)

    model.eval()

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    record(
        "fresh_model_initialization",
        parameter_count > 0,
        f"parameters={parameter_count:,}",
    )

    # --------------------------------------------------------
    # SYNTHETIC CT BAG
    # --------------------------------------------------------

    ct_bag = torch.rand(
        1,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE,
    )

    record(
        "synthetic_input_shape",
        tuple(ct_bag.shape) == (1, 1, 224, 224),
        f"shape={tuple(ct_bag.shape)}",
    )

    # --------------------------------------------------------
    # TEST 2: 20A FORWARD CLASS ORDER
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("TEST 2: 20A FORWARD CLASS ORDER")
    print("=" * 78)

    with torch.no_grad():

        output_20a = model(ct_bag)

    expected_alpha_20a = torch.stack([
        1.0 + output_20a["negative_evidence"],
        1.0 + output_20a["positive_evidence"],
    ])

    alpha_order_20a = torch.allclose(
        output_20a["alpha"],
        expected_alpha_20a,
        atol=1e-6,
        rtol=1e-6,
    )

    record(
        "20A_alpha_negative_positive_order",
        alpha_order_20a,
        f"alpha={output_20a['alpha'].tolist()}",
    )

    expected_probability_20a = (
        output_20a["alpha"]
        / output_20a["alpha"].sum()
    )

    probability_valid_20a = (
        torch.allclose(
            output_20a["probability"],
            expected_probability_20a,
            atol=1e-6,
            rtol=1e-6,
        )
        and abs(
            output_20a["probability"].sum().item() - 1.0
        ) < 1e-6
    )

    record(
        "20A_probability_class_order",
        probability_valid_20a,
        f"probability={output_20a['probability'].tolist()}",
    )

    # --------------------------------------------------------
    # TEST 3: 20H OPTIMIZED FORWARD CLASS ORDER
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("TEST 3: 20H OPTIMIZED FORWARD CLASS ORDER")
    print("=" * 78)

    with torch.no_grad():

        output_20h = forward_stable(
            model,
            ct_bag,
        )

    expected_alpha_20h = torch.stack([
        1.0 + output_20h["negative_evidence"],
        1.0 + output_20h["positive_evidence"],
    ])

    alpha_order_20h = torch.allclose(
        output_20h["alpha"],
        expected_alpha_20h,
        atol=1e-6,
        rtol=1e-6,
    )

    record(
        "20H_alpha_negative_positive_order",
        alpha_order_20h,
        f"alpha={output_20h['alpha'].tolist()}",
    )

    expected_probability_20h = (
        output_20h["alpha"]
        / output_20h["alpha"].sum()
    )

    probability_valid_20h = (
        torch.allclose(
            output_20h["probability"],
            expected_probability_20h,
            atol=1e-6,
            rtol=1e-6,
        )
        and abs(
            output_20h["probability"].sum().item() - 1.0
        ) < 1e-6
    )

    record(
        "20H_probability_class_order",
        probability_valid_20h,
        f"probability={output_20h['probability'].tolist()}",
    )

    # --------------------------------------------------------
    # TEST 4: 20A AND 20H FORWARD AGREEMENT
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("TEST 4: 20A AND 20H FORWARD AGREEMENT")
    print("=" * 78)

    probability_difference = torch.max(
        torch.abs(
            output_20a["probability"]
            - output_20h["probability"]
        )
    ).item()

    alpha_difference = torch.max(
        torch.abs(
            output_20a["alpha"]
            - output_20h["alpha"]
        )
    ).item()

    record(
        "20A_20H_probability_agreement",
        probability_difference < 5e-3,
        f"max_difference={probability_difference:.8f}",
    )

    record(
        "20A_20H_alpha_agreement",
        alpha_difference < 5e-3,
        f"max_difference={alpha_difference:.8f}",
    )

    # --------------------------------------------------------
    # TEST 5: BOTH LABELS AND EVIDENTIAL LOSS
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("TEST 5: NEGATIVE AND POSITIVE LABEL LOSS")
    print("=" * 78)

    alpha = output_20a["alpha"].detach()

    for label in (0, 1):

        loss_output = architecture.evidential_loss(
            alpha,
            label,
            kl_weight=0.1,
        )

        total_loss = loss_output["total"]
        expected_ce = loss_output["expected_ce"]
        kl_loss = loss_output["kl"]

        alpha_sum = alpha.sum()

        expected_target_ce = (
            torch.digamma(alpha_sum)
            - torch.digamma(alpha[label])
        )

        ce_consistent = torch.allclose(
            expected_ce,
            expected_target_ce,
            atol=1e-6,
            rtol=1e-6,
        )

        loss_finite = all([
            finite_tensor(total_loss),
            finite_tensor(expected_ce),
            finite_tensor(kl_loss),
        ])

        record(
            f"label_{label}_loss_finite",
            loss_finite,
            f"total={total_loss.item():.8f}",
        )

        record(
            f"label_{label}_target_index_consistency",
            ce_consistent,
            f"expected_CE={expected_ce.item():.8f}",
        )

    # --------------------------------------------------------
    # TEST 6: BACKWARD AND GRADIENT VALIDATION
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("TEST 6: GRADIENT VALIDATION")
    print("=" * 78)

    for label in (0, 1):

        model.zero_grad(set_to_none=True)

        output = model(ct_bag)

        loss_output = architecture.evidential_loss(
            output["alpha"],
            label,
            kl_weight=0.1,
        )

        loss_output["total"].backward()

        gradients = [
            p.grad
            for p in model.parameters()
            if p.grad is not None
        ]

        gradients_finite = (
            bool(gradients)
            and all(
                finite_tensor(g)
                for g in gradients
            )
        )

        gradient_norm = sum(
            g.norm().item()
            for g in gradients
        )

        record(
            f"label_{label}_gradients_finite",
            gradients_finite,
        )

        record(
            f"label_{label}_gradients_nonzero",
            math.isfinite(gradient_norm)
            and gradient_norm > 0,
            f"gradient_norm={gradient_norm:.8e}",
        )

    model.zero_grad(set_to_none=True)

    # --------------------------------------------------------
    # TEST 7: IN-MEMORY CHECKPOINT COMPATIBILITY
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("TEST 7: CHECKPOINT STATE-DICT COMPATIBILITY")
    print("=" * 78)

    state_copy = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }

    reloaded_model = architecture.ECDMILResNet18(
        encoder_chunk_size=1
    ).to(DEVICE)

    load_result = reloaded_model.load_state_dict(
        state_copy,
        strict=True,
    )

    reloaded_model.eval()

    with torch.no_grad():

        original_output = model(ct_bag)

        reloaded_output = reloaded_model(ct_bag)

    reload_difference = torch.max(
        torch.abs(
            original_output["probability"]
            - reloaded_output["probability"]
        )
    ).item()

    record(
        "strict_state_dict_reload",
        len(load_result.missing_keys) == 0
        and len(load_result.unexpected_keys) == 0,
    )

    record(
        "checkpoint_probability_consistency",
        reload_difference < 1e-6,
        f"max_difference={reload_difference:.10f}",
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    passed = sum(
        item["status"] == "PASS"
        for item in TEST_RESULTS
    )

    failed = len(TEST_RESULTS) - passed

    print("\n" + "=" * 78)
    print("STEP 20K-Q FINAL SUMMARY")
    print("=" * 78)

    print("Total checks :", len(TEST_RESULTS))
    print("Passed       :", passed)
    print("Failed       :", failed)

    print(
        "Status       :",
        "ALL_CHECKS_PASSED"
        if failed == 0
        else "CHECKS_FAILED",
    )

    print("\nDETAILED RESULTS")

    for item in TEST_RESULTS:

        print(
            f"{item['status']:4} | "
            f"{item['test']} | "
            f"{item['detail']}"
        )

    print("\nIMPORTANT:")
    print("- Synthetic input only.")
    print("- No research dataset loaded.")
    print("- No optimizer step executed.")
    print("- No historical checkpoint accessed.")
    print("- No training started.")
    print("- No result files written.")

    if failed:
        raise RuntimeError(
            "Step 20K-Q validation failed. "
            "Do not proceed to corrected training."
        )

    print("\nStep 20K-Q validation completed successfully.")

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nSTEP 20K-Q FAILED")
        print(f"{type(error).__name__}: {error}")
        traceback.print_exc()

        raise