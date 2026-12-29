
from pathlib import Path
import json
import re

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")
OUTPUT = ROOT / "results" / "model_development" / "step20k_m_source_discovery"
OUTPUT.mkdir(parents=True, exist_ok=True)

EXCLUDED_DIRS = {
    ".venv", "venv", "__pycache__", ".git",
    "datasets", "DATASETS", "results", "node_modules"
}

KEYWORDS = [
    "step20h_ecd_mil_v2_retraining",
    "input_fold_assignments_audit_copy",
    "primary_5fold_assignments_preserved",
    "ReduceLROnPlateau",
    "kl_weight",
    "expected_ce",
    "evidence_conflict",
    "evidence_positive",
    "evidence_negative",
    "heldout_patients",
    "validation_fraction",
    "best_validation_loss",
    "training_patients",
]

def should_skip(path):
    return any(part in EXCLUDED_DIRS for part in path.parts)

def main():
    print("=" * 90)
    print("STEP 20K-M — ECD-MIL TRAINING SOURCE DISCOVERY")
    print("=" * 90)

    python_files = []
    matches = []
    errors = []

    for path in ROOT.rglob("*.py"):
        if should_skip(path):
            continue

        try:
            relative = str(path.relative_to(ROOT))
            content = path.read_text(
                encoding="utf-8",
                errors="replace"
            )
            lines = content.splitlines()

            python_files.append({
                "file": relative,
                "size_bytes": path.stat().st_size,
                "line_count": len(lines)
            })

            file_matches = []

            for index, line in enumerate(lines):
                found = [
                    keyword for keyword in KEYWORDS
                    if keyword.lower() in line.lower()
                ]

                if found:
                    start = max(0, index - 2)
                    end = min(len(lines), index + 3)

                    file_matches.append({
                        "line_number": index + 1,
                        "keywords": found,
                        "context": "\n".join(
                            f"{i + 1}: {lines[i]}"
                            for i in range(start, end)
                        )
                    })

            if file_matches:
                matches.append({
                    "file": relative,
                    "matches": file_matches
                })

        except Exception as exc:
            errors.append({
                "file": str(path),
                "error": str(exc)
            })

    python_files.sort(key=lambda x: x["file"])
    matches.sort(key=lambda x: x["file"])

    inventory_path = OUTPUT / "step20k_m_python_inventory.json"
    matches_path = OUTPUT / "step20k_m_source_matches.json"
    summary_path = OUTPUT / "step20k_m_discovery_summary.json"

    inventory_path.write_text(
        json.dumps(python_files, indent=4),
        encoding="utf-8"
    )

    matches_path.write_text(
        json.dumps(matches, indent=4),
        encoding="utf-8"
    )

    summary = {
        "step": "20K-M",
        "read_only": True,
        "python_files_found": len(python_files),
        "files_with_keyword_matches": len(matches),
        "errors": errors,
        "matched_files": [
            item["file"] for item in matches
        ],
        "important_known_architecture": str(
            ROOT / "20A_ecd_mil_resnet18.py"
        ),
        "output_directory": str(OUTPUT)
    }

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print(f"\nPython files discovered: {len(python_files)}")
    print(f"Files with relevant matches: {len(matches)}")

    print("\nMATCHED SOURCE FILES")
    print("-" * 90)

    for item in matches:
        print(f"\n{item['file']}")

        for match in item["matches"][:12]:
            print(
                f"  Line {match['line_number']}: "
                f"{', '.join(match['keywords'])}"
            )

    print("\nOUTPUT FILES")
    print(inventory_path)
    print(matches_path)
    print(summary_path)

    print("\nSTATUS: STEP 20K-M SOURCE DISCOVERY COMPLETED")

if __name__ == "__main__":
    main()