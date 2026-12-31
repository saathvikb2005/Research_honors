
from pathlib import Path
import json
import hashlib
import re
import csv
import traceback
from datetime import datetime

import numpy as np


# ============================================================
# STEP 22A
# FROZEN CONFIGURATION VS ACTUAL IMPLEMENTATION AUDIT
# READ-ONLY: DOES NOT MODIFY EXISTING DATA OR MODEL OUTPUTS
# ============================================================

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

CONFIG_PATH = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "preprocessing_configuration_v1.json"
)

HASH_PATH = (
    ROOT / "results" / "preprocessing"
    / "script73_preprocessing_stage_closure"
    / "source_artifact_hashes.json"
)

BAG_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

STEP06_SUMMARY = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "step06_summary.json"
)

OUTPUT_DIR = (
    ROOT / "results" / "preprocessing"
    / "step22a_configuration_implementation_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_JSON = OUTPUT_DIR / "step22a_audit_summary.json"
REPORT_CSV = OUTPUT_DIR / "step22a_patient_bag_audit.csv"
REPORT_TXT = OUTPUT_DIR / "step22a_audit_report.txt"


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def locate_step06_source():
    candidates = list(ROOT.rglob("06_prepare_primary_cohort.py"))

    candidates = [
        p for p in candidates
        if "step22a_configuration_implementation_audit"
        not in str(p).lower()
    ]

    if not candidates:
        return None

    # Prefer a source file outside archived/backup directories.
    candidates.sort(
        key=lambda p: (
            any(x in str(p).lower()
                for x in ["backup", "archive", "old"]),
            len(str(p))
        )
    )
    return candidates[0]


def check(condition):
    return "PASS" if condition else "FAIL"


def safe_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------
# START
# ------------------------------------------------------------

print("=" * 75)
print("STEP 22A - CONFIGURATION IMPLEMENTATION AUDIT")
print("=" * 75)

results = []
patient_records = []
issues = []

summary = {
    "step": "22A",
    "title": "Frozen Configuration vs Actual Implementation Audit",
    "generated": datetime.now().isoformat(),
    "read_only": True,
}

# ------------------------------------------------------------
# 1. LOAD FROZEN CONFIGURATION
# ------------------------------------------------------------

print("\n[1] Loading frozen configuration...")

if not CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Frozen configuration missing: {CONFIG_PATH}"
    )

config = safe_json(CONFIG_PATH)

lower = float(config["intensity"]["lower_bound"])
upper = float(config["intensity"]["upper_bound"])
target_size = tuple(
    config["geometry"]["target_in_plane_size"]
)

expected_orientation = config["geometry"]["orientation"]
geometry_required = bool(
    config["geometry"]["preserve_patient_geometry"]
)

print("Configuration:", config["configuration_name"])
print("Status:", config["status"])
print("Intensity:", lower, "to", upper)
print("Target size:", target_size)
print("Orientation:", expected_orientation)
print("Preserve geometry:", geometry_required)

results.append({
    "check": "Frozen configuration loaded",
    "status": "PASS",
    "detail": config["configuration_name"]
})


# ------------------------------------------------------------
# 2. LOCATE AND INSPECT STEP 06 SOURCE
# ------------------------------------------------------------

print("\n[2] Locating Step 06 source...")

source_path = locate_step06_source()

if source_path is None:
    raise FileNotFoundError(
        "Could not locate 06_prepare_primary_cohort.py"
    )

source_text = source_path.read_text(
    encoding="utf-8",
    errors="replace"
)

source_hash = sha256_file(source_path)

print("Source:", source_path)
print("SHA256:", source_hash)

# Extract DICOM loader section for pathway-specific inspection.
dicom_section = ""
match = re.search(
    r"def load_dicom_ct\(.*?(?=\n# -{10,}|\ndef [a-zA-Z_]+\()",
    source_text,
    flags=re.S
)

if match:
    dicom_section = match.group(0)

checks = {
    "NIfTI RAS canonicalization":
        "nib.as_closest_canonical" in source_text,

    "NIfTI mask nearest-neighbour resampling":
        "resample_from_to" in source_text
        and "order=0" in source_text,

    "DICOM RescaleSlope":
        "RescaleSlope" in source_text,

    "DICOM RescaleIntercept":
        "RescaleIntercept" in source_text,

    "Intensity clipping":
        "np.clip" in source_text,

    "Lower-bound subtraction":
        "volume -= LOWER" in source_text,

    "Linear intensity scaling":
        "UPPER - LOWER" in source_text,

    "Linear CT slice resizing":
        "order=1" in source_text
        and "def resize_slice" in source_text,

    "Pancreas-mask slice selection":
        "get_pancreas_slice_indices" in source_text,

    "Patient bag generation":
        "np.savez_compressed" in source_text,
}

for name, passed in checks.items():
    results.append({
        "check": name,
        "status": check(passed),
        "detail": "Source-code pattern inspection"
    })
    print(f"{name}: {check(passed)}")

# Check whether DICOM branch explicitly reorients to RAS.
dicom_ras_markers = [
    "as_closest_canonical",
    "apply_orientation",
    "ornt_transform",
]

dicom_ras_present = any(
    marker in dicom_section
    for marker in dicom_ras_markers
)

results.append({
    "check": "DICOM branch explicit RAS reorientation",
    "status": check(dicom_ras_present),
    "detail": (
        "RAS-related operation found in DICOM loader"
        if dicom_ras_present
        else "No explicit RAS reorientation found in load_dicom_ct"
    )
})

print(
    "DICOM explicit RAS reorientation:",
    check(dicom_ras_present)
)


# ------------------------------------------------------------
# 3. CHECK SOURCE HASH REGISTRATION
# ------------------------------------------------------------

print("\n[3] Checking Step 73 source artifact hashes...")

registered_hashes = safe_json(HASH_PATH)

hash_values = [
    str(value).lower()
    for value in registered_hashes.values()
]

source_hash_registered = source_hash.lower() in hash_values

results.append({
    "check": "Step 06 source hash registered in Step 73",
    "status": (
        "PASS" if source_hash_registered
        else "NOT VERIFIED"
    ),
    "detail": (
        "Exact source hash found"
        if source_hash_registered
        else "Step 73 hash file does not register this source hash"
    )
})

print("Source hash registered:", source_hash_registered)


# ------------------------------------------------------------
# 4. CHECK BAG OUTPUT FIELDS AGAINST GEOMETRY REQUIREMENT
# ------------------------------------------------------------

print("\n[4] Inspecting patient bag metadata...")

bag_files = sorted(BAG_DIR.glob("*_bag.npz"))

if not bag_files:
    raise RuntimeError(f"No patient bags found in {BAG_DIR}")

geometry_fields = {
    "affine",
    "spacing",
    "voxel_spacing",
    "origin",
    "direction",
    "orientation",
    "image_position",
    "image_orientation",
}

total = 0
errors = 0
geometry_present_count = 0
shape_pass = 0
intensity_pass = 0
index_pass = 0
cohort_counts = {}
label_counts = {}
all_keys = set()

for bag_path in bag_files:
    total += 1
    record = {
        "patient_id": bag_path.stem.replace("_bag", ""),
        "file": bag_path.name,
        "status": "PASS",
        "error": "",
    }

    try:
        with np.load(
            bag_path,
            allow_pickle=False
        ) as bag:

            keys = set(bag.files)
            all_keys.update(keys)

            required = {
                "images",
                "slice_indices",
                "patient_id",
                "cohort",
                "label",
            }

            missing = required - keys

            if missing:
                raise ValueError(
                    f"Missing required fields: {sorted(missing)}"
                )

            images = bag["images"]
            indices = bag["slice_indices"]
            patient_id = str(bag["patient_id"].item())
            cohort = str(bag["cohort"].item())
            label = int(bag["label"].item())

            record["patient_id"] = patient_id
            record["cohort"] = cohort
            record["label"] = label
            record["slice_count"] = int(len(images))
            record["shape"] = str(images.shape)
            record["dtype"] = str(images.dtype)

            if images.ndim != 4:
                raise ValueError(
                    f"Expected 4D images, got {images.shape}"
                )

            if images.shape[1:] != (
                1, target_size[0], target_size[1]
            ):
                raise ValueError(
                    f"Spatial shape mismatch: {images.shape}"
                )

            if len(images) == 0:
                raise ValueError("Empty patient bag")

            shape_pass += 1

            if not np.isfinite(images).all():
                raise ValueError("Non-finite image values")

            if images.min() < 0 or images.max() > 1:
                raise ValueError(
                    "Image values outside [0,1]"
                )

            intensity_pass += 1

            if len(indices) != len(images):
                raise ValueError(
                    "Slice index count does not match image count"
                )

            if not np.all(np.diff(indices) > 0):
                raise ValueError(
                    "Slice indices are not strictly increasing"
                )

            index_pass += 1

            if patient_id != record["patient_id"]:
                raise ValueError("Patient ID mismatch")

            cohort_counts[cohort] = (
                cohort_counts.get(cohort, 0) + 1
            )
            label_counts[str(label)] = (
                label_counts.get(str(label), 0) + 1
            )

            found_geometry = (
                geometry_fields.intersection(keys)
            )

            record["geometry_fields_present"] = (
                ",".join(sorted(found_geometry))
            )

            if found_geometry:
                geometry_present_count += 1

            record["npz_keys"] = ",".join(sorted(keys))

    except Exception as exc:
        errors += 1
        record["status"] = "FAIL"
        record["error"] = str(exc)

    patient_records.append(record)

    if total % 20 == 0:
        print(f"Inspected {total}/{len(bag_files)} bags")


print("Total bags:", total)
print("Errors:", errors)
print("Cohort counts:", cohort_counts)
print("Label counts:", label_counts)
print("Geometry fields found in bags:", geometry_present_count)

results.append({
    "check": "All patient bags readable",
    "status": check(errors == 0),
    "detail": f"{total} inspected; {errors} errors"
})

results.append({
    "check": "All bag spatial dimensions match configuration",
    "status": check(shape_pass == total),
    "detail": f"{shape_pass}/{total}"
})

results.append({
    "check": "All bag intensities finite and within [0,1]",
    "status": check(intensity_pass == total),
    "detail": f"{intensity_pass}/{total}"
})

results.append({
    "check": "All slice indices valid and increasing",
    "status": check(index_pass == total),
    "detail": f"{index_pass}/{total}"
})

geometry_saved = geometry_present_count == total

results.append({
    "check": "Patient geometry retained in NPZ bags",
    "status": (
        "PASS" if geometry_saved
        else "FAIL"
    ),
    "detail": (
        f"Geometry fields present in {geometry_present_count}/{total} bags"
    )
})


# ------------------------------------------------------------
# 5. CHECK COHORT AND LABEL COUNTS
# ------------------------------------------------------------

print("\n[5] Checking cohort counts...")

expected_cohorts = {
    "CPTAC-PDA": 42,
    "TCIA-Pancreas-CT": 80,
}

cohort_match = cohort_counts == expected_cohorts
label_match = label_counts == {"0": 80, "1": 42}

results.append({
    "check": "Cohort counts",
    "status": check(cohort_match),
    "detail": str(cohort_counts)
})

results.append({
    "check": "Label counts",
    "status": check(label_match),
    "detail": str(label_counts)
})


# ------------------------------------------------------------
# 6. CONFIGURATION VS IMPLEMENTATION DECISIONS
# ------------------------------------------------------------

print("\n[6] Evaluating configuration compliance...")

geometry_compliance = (
    not geometry_required or geometry_saved
)

# The source applies RAS canonicalization to NIfTI.
# This check separately identifies explicit DICOM RAS conversion.
orientation_compliance = (
    checks["NIfTI RAS canonicalization"]
    and dicom_ras_present
)

decisions = {
    "intensity_configuration": (
        checks["Intensity clipping"]
        and checks["Lower-bound subtraction"]
        and checks["Linear intensity scaling"]
    ),
    "target_size_configuration": (
        checks["Linear CT slice resizing"]
        and shape_pass == total
    ),
    "mask_interpolation_configuration": (
        checks["NIfTI mask nearest-neighbour resampling"]
    ),
    "geometry_configuration": geometry_compliance,
    "orientation_configuration": orientation_compliance,
    "dicom_rescale_application": (
        checks["DICOM RescaleSlope"]
        and checks["DICOM RescaleIntercept"]
    ),
}

for name, passed in decisions.items():
    results.append({
        "check": f"Configuration compliance: {name}",
        "status": check(passed),
        "detail": "Implementation comparison"
    })

    print(name, ":", check(passed))


# ------------------------------------------------------------
# 7. STEP 06 SUMMARY CROSS-CHECK
# ------------------------------------------------------------

print("\n[7] Checking Step 06 summary...")

step06_summary = safe_json(STEP06_SUMMARY)

summary_match = (
    int(step06_summary.get("total_patients", -1)) == total
    and int(step06_summary.get("passed", -1)) == total
    and int(step06_summary.get("failed", -1)) == 0
    and tuple(step06_summary.get("target_size", []))
        == target_size
    and list(step06_summary.get("intensity_range", []))
        == [lower, upper]
)

results.append({
    "check": "Step 06 summary consistency",
    "status": check(summary_match),
    "detail": "Compared with actual bag count and frozen configuration"
})


# ------------------------------------------------------------
# 8. FINAL CLASSIFICATION
# ------------------------------------------------------------

critical_failures = [
    item for item in results
    if item["status"] == "FAIL"
]

not_verified = [
    item for item in results
    if item["status"] == "NOT VERIFIED"
]

summary.update({
    "source_path": str(source_path),
    "source_sha256": source_hash,
    "configuration_path": str(CONFIG_PATH),
    "total_bags": total,
    "bag_errors": errors,
    "cohort_counts": cohort_counts,
    "label_counts": label_counts,
    "npz_keys": sorted(all_keys),
    "geometry_fields_present_in_bags": geometry_present_count,
    "geometry_required_by_configuration": geometry_required,
    "geometry_compliance": geometry_compliance,
    "dicom_explicit_ras_reorientation": dicom_ras_present,
    "source_hash_registered": source_hash_registered,
    "decisions": decisions,
    "checks": results,
    "critical_failure_count": len(critical_failures),
    "not_verified_count": len(not_verified),
    "overall_status": (
        "PASS"
        if not critical_failures
        else "MISMATCHES_FOUND"
    ),
})

# ------------------------------------------------------------
# 9. SAVE REPORTS
# ------------------------------------------------------------

with open(REPORT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

if patient_records:
    with open(
        REPORT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(patient_records[0].keys())
        )
        writer.writeheader()
        writer.writerows(patient_records)

with open(REPORT_TXT, "w", encoding="utf-8") as f:
    f.write("STEP 22A - CONFIGURATION IMPLEMENTATION AUDIT\n")
    f.write("=" * 75 + "\n\n")

    f.write(f"Overall status: {summary['overall_status']}\n")
    f.write(f"Patient bags: {total}\n")
    f.write(f"Bag errors: {errors}\n")
    f.write(f"Geometry fields present: {geometry_present_count}\n")
    f.write(f"Source SHA256: {source_hash}\n\n")

    f.write("CONFIGURATION COMPLIANCE\n")
    f.write("-" * 75 + "\n")

    for name, passed in decisions.items():
        f.write(
            f"{name}: {'PASS' if passed else 'FAIL'}\n"
        )

    f.write("\nALL CHECKS\n")
    f.write("-" * 75 + "\n")

    for item in results:
        f.write(
            f"{item['status']}: {item['check']} - "
            f"{item['detail']}\n"
        )

    f.write("\nCRITICAL FAILURES\n")
    f.write("-" * 75 + "\n")

    for item in critical_failures:
        f.write(
            f"{item['check']}: {item['detail']}\n"
        )

print("\n" + "=" * 75)
print("STEP 22A COMPLETED")
print("=" * 75)
print("Overall status:", summary["overall_status"])
print("Critical failures:", len(critical_failures))
print("Not verified:", len(not_verified))
print("\nReports saved:")
print(REPORT_JSON)
print(REPORT_CSV)
print(REPORT_TXT)
print("\nNo existing patient bags or model checkpoints were modified.")
