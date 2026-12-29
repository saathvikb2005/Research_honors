
from pathlib import Path
import re
import json

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

SOURCES = {
    "20H_training": ROOT / "20H_train_ecd_mil_v2_optimized.py",
    "20D_earlier_training": ROOT / "20D_train_ecd_mil_five_fold.py",
    "06_cohort_preparation": ROOT / "06_prepare_primary_cohort.py",
    "53_split_readiness": ROOT / "scripts" / "53_preprocessing_readiness_audit.py",
    "20A_model_architecture": ROOT / "20A_ecd_mil_resnet18.py",
}

PATTERNS = {
    "split_and_patient_assignment": (
        r"fold|role|train.*patient|validation.*patient|"
        r"heldout|test.*patient|train_test_split|"
        r"Stratified|GroupKFold|random_state"
    ),
    "dataset_and_labels": (
        r"Dataset|DataLoader|__getitem__|__len__|"
        r"patient_id|case_uid|cohort|label|target|"
        r"class_weight|WeightedRandomSampler|"
        r"pos_weight|sampling"
    ),
    "training_and_loss": (
        r"expected_ce|kl_weight|kl_loss|loss\s*=|"
        r"backward|optimizer|scheduler|GradScaler|"
        r"gradient|zero_grad|step\("
    ),
    "evidence_and_probability": (
        r"evidence_positive|evidence_negative|"
        r"alpha|softplus|relu|softmax|sigmoid|"
        r"probability|probs|logit|belief|uncertainty"
    ),
    "validation_and_checkpoint": (
        r"validation_loss|validation_auc|"
        r"best_validation|best_model|"
        r"early.stop|patience|checkpoint|"
        r"model.eval|no_grad|"
        r"heldout_predictions|oof"
    ),
}

CONTEXT = 9
OUTPUT_DIR = ROOT / "results" / "model_development" / "step20k_n_source_inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report = []
summary = {
    "step": "20K-N",
    "read_only": True,
    "sources": {},
}

def add(text=""):
    report.append(str(text))

def merge_ranges(ranges, total_lines):
    expanded = []
    for start, end in ranges:
        expanded.append((
            max(1, start - CONTEXT),
            min(total_lines, end + CONTEXT)
        ))

    expanded.sort()
    merged = []

    for start, end in expanded:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    return merged

add("=" * 100)
add("STEP 20K-N — TARGETED ECD-MIL SOURCE INSPECTION")
add("=" * 100)

for source_name, path in SOURCES.items():
    add()
    add("=" * 100)
    add(f"SOURCE: {source_name}")
    add(f"PATH: {path}")
    add("=" * 100)

    if not path.exists():
        add("[MISSING SOURCE FILE]")
        summary["sources"][source_name] = {
            "exists": False,
            "path": str(path),
        }
        continue

    try:
        lines = path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        ).splitlines()
    except Exception as exc:
        add(f"[READ ERROR] {exc}")
        summary["sources"][source_name] = {
            "exists": True,
            "read_error": str(exc),
        }
        continue

    all_ranges = []
    category_counts = {}

    for category, pattern in PATTERNS.items():
        matches = [
            i + 1
            for i, line in enumerate(lines)
            if re.search(pattern, line, flags=re.IGNORECASE)
        ]
        category_counts[category] = len(matches)
        all_ranges.extend((line_no, line_no) for line_no in matches)

    merged = merge_ranges(all_ranges, len(lines))

    add(f"TOTAL LINES: {len(lines)}")
    add(f"EXTRACTED SECTIONS: {len(merged)}")
    add("MATCH COUNTS:")
    for category, count in category_counts.items():
        add(f"  {category}: {count}")

    add()
    add("-" * 100)
    add("EXTRACTED SOURCE CODE")
    add("-" * 100)

    for section_index, (start, end) in enumerate(merged, 1):
        add()
        add(f"--- SECTION {section_index}: LINES {start}-{end} ---")

        for line_no in range(start, end + 1):
            add(f"{line_no:05d}: {lines[line_no - 1]}")

    summary["sources"][source_name] = {
        "exists": True,
        "total_lines": len(lines),
        "category_match_counts": category_counts,
        "extracted_sections": len(merged),
    }

report_path = OUTPUT_DIR / "step20k_n_targeted_source_excerpts.txt"
summary_path = OUTPUT_DIR / "step20k_n_source_summary.json"

report_path.write_text("\n".join(report), encoding="utf-8")
summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("=" * 100)
print("STEP 20K-N COMPLETED")
print("=" * 100)

for name, details in summary["sources"].items():
    print(f"\n{name}:")
    print(json.dumps(details, indent=2))

print("\nOUTPUT FILES:")
print(report_path)
print(summary_path)
print("\nSTATUS: READ-ONLY SOURCE EXTRACTION COMPLETED")
