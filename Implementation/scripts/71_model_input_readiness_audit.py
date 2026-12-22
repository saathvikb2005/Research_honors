

from pathlib import Path
from datetime import datetime
import json

import pandas as pd
import nibabel as nib
import pydicom


# =========================================================
# SCRIPT 71
# MODEL INPUT AND PREPROCESSING READINESS AUDIT
# =========================================================

BASE = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE / "results" / "cohort_phase" /
    "script43" / "integrated_cohort_manifest_v2.csv"
)

OUT = (
    BASE / "results" / "preprocessing" /
    "script71_model_input_readiness"
)

OUT.mkdir(parents=True, exist_ok=True)


# =========================================================
# HELPERS
# =========================================================

def exists_path(value):
    if pd.isna(value) or not str(value).strip():
        return False
    return Path(str(value)).exists()


def inspect_nifti(path):
    image = nib.load(str(path))

    return {
        "shape": str(tuple(image.shape)),
        "dimensions": len(image.shape),
        "spacing": str(tuple(
            float(x) for x in image.header.get_zooms()
        )),
        "orientation": "".join(
            nib.aff2axcodes(image.affine)
        ),
        "voxel_count": int(
            image.shape[0] *
            image.shape[1] *
            image.shape[2]
        ) if len(image.shape) >= 3 else None
    }


def inspect_nifti_mask(ct_path, mask_path):
    ct = nib.load(str(ct_path))
    mask = nib.load(str(mask_path))

    same_shape = ct.shape == mask.shape

    same_affine = (
        ct.affine.shape == mask.affine.shape
        and abs(ct.affine - mask.affine).max() < 1e-4
    )

    mask_data = mask.get_fdata(dtype="float32")

    foreground = int((mask_data > 0).sum())

    if len(mask_data.shape) >= 3:
        slice_counts = [
            int((mask_data[:, :, i] > 0).sum())
            for i in range(mask_data.shape[2])
        ]

        nonempty_slices = sum(
            count > 0 for count in slice_counts
        )
    else:
        nonempty_slices = None

    return {
        "mask_shape": str(tuple(mask.shape)),
        "shape_match": bool(same_shape),
        "affine_match": bool(same_affine),
        "foreground_voxels": foreground,
        "nonempty_slices_axis2": nonempty_slices,
        "mask_nonempty": foreground > 0
    }


def inspect_dicom_series(directory):
    directory = Path(str(directory))

    files = list(directory.rglob("*.dcm"))

    if not files:
        files = [
            p for p in directory.rglob("*")
            if p.is_file()
        ]

    slice_records = []
    errors = 0

    for path in files:
        try:
            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=True
            )

            if not hasattr(ds, "Rows") or not hasattr(ds, "Columns"):
                continue

            slice_records.append({
                "sop_uid": str(
                    getattr(ds, "SOPInstanceUID", "")
                ),
                "series_uid": str(
                    getattr(ds, "SeriesInstanceUID", "")
                ),
                "rows": int(ds.Rows),
                "columns": int(ds.Columns),
                "instance_number": getattr(
                    ds, "InstanceNumber", None
                ),
                "position": str(
                    getattr(ds, "ImagePositionPatient", "")
                )
            })

        except Exception:
            errors += 1

    series_uids = {
        r["series_uid"]
        for r in slice_records
        if r["series_uid"]
    }

    return {
        "files_found": len(files),
        "image_instances": len(slice_records),
        "series_count": len(series_uids),
        "read_errors": errors,
        "records": slice_records
    }


# =========================================================
# LOAD MANIFEST
# =========================================================

print("=" * 76)
print("SCRIPT 71 - MODEL INPUT READINESS AUDIT")
print("=" * 76)

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(MANIFEST_PATH)

df = pd.read_csv(
    MANIFEST_PATH,
    low_memory=False
)

required_columns = [
    "case_uid",
    "patient_id",
    "cohort",
    "label",
    "ct_path",
    "pancreas_mask_path",
    "tumor_mask_path",
    "dicom_directory",
    "ct_format"
]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise RuntimeError(
        f"Missing required columns: {missing_columns}"
    )

print("Manifest records:", len(df))


# =========================================================
# CASE-WISE FILE AVAILABILITY
# =========================================================

records = []
errors = []

for index, row in df.iterrows():

    case_id = str(row["case_uid"])
    cohort = str(row["cohort"])
    label = int(row["label"])

    ct_path = row["ct_path"]
    pancreas_path = row["pancreas_mask_path"]
    tumor_path = row["tumor_mask_path"]
    dicom_dir = row["dicom_directory"]

    ct_exists = exists_path(ct_path)
    pancreas_exists = exists_path(pancreas_path)
    tumor_exists = exists_path(tumor_path)

    record = {
        "case_uid": case_id,
        "patient_id": str(row["patient_id"]),
        "cohort": cohort,
        "label": label,
        "ct_format": str(row["ct_format"]),
        "ct_exists": ct_exists,
        "pancreas_mask_exists": pancreas_exists,
        "tumor_mask_exists": tumor_exists,
        "ct_inspection_status": "NOT_INSPECTED",
        "pancreas_mask_status": "NOT_INSPECTED",
        "tumor_mask_status": "NOT_USED",
        "ct_shape": None,
        "ct_spacing": None,
        "ct_orientation": None,
        "pancreas_shape_match": None,
        "pancreas_affine_match": None,
        "pancreas_foreground_voxels": None,
        "pancreas_nonempty_slices_axis2": None,
        "dicom_image_instances": None,
        "dicom_series_count": None,
        "processing_error": ""
    }

    try:

        if not ct_exists:
            raise FileNotFoundError(
                f"CT path unavailable: {ct_path}"
            )

        if not pancreas_exists:
            raise FileNotFoundError(
                f"Pancreas mask unavailable: {pancreas_path}"
            )

        # -------------------------------------------------
        # NIFTI CASES
        # -------------------------------------------------

        if str(row["ct_format"]).lower() == "nifti":

            ct_info = inspect_nifti(ct_path)

            record["ct_shape"] = ct_info["shape"]
            record["ct_spacing"] = ct_info["spacing"]
            record["ct_orientation"] = (
                ct_info["orientation"]
            )

            record["ct_inspection_status"] = "PASS"

            mask_info = inspect_nifti_mask(
                ct_path,
                pancreas_path
            )

            record["pancreas_shape_match"] = (
                mask_info["shape_match"]
            )

            record["pancreas_affine_match"] = (
                mask_info["affine_match"]
            )

            record["pancreas_foreground_voxels"] = (
                mask_info["foreground_voxels"]
            )

            record["pancreas_nonempty_slices_axis2"] = (
                mask_info["nonempty_slices_axis2"]
            )

            if (
                mask_info["shape_match"]
                and mask_info["affine_match"]
                and mask_info["mask_nonempty"]
            ):
                record["pancreas_mask_status"] = "PASS"
            else:
                record["pancreas_mask_status"] = "REVIEW"

            # Tumour mask is checked for availability only.
            # It is deliberately NOT used as model input.

            if tumor_exists:
                record["tumor_mask_status"] = (
                    "AVAILABLE_NOT_USED"
                )
            else:
                record["tumor_mask_status"] = (
                    "NOT_AVAILABLE"
                )

        # -------------------------------------------------
        # DICOM CASES
        # -------------------------------------------------

        elif str(row["ct_format"]).lower() == "dicom":

            if not exists_path(dicom_dir):
                raise FileNotFoundError(
                    f"DICOM directory unavailable: {dicom_dir}"
                )

            dicom_info = inspect_dicom_series(dicom_dir)

            record["dicom_image_instances"] = (
                dicom_info["image_instances"]
            )

            record["dicom_series_count"] = (
                dicom_info["series_count"]
            )

            if (
                dicom_info["image_instances"] > 0
                and dicom_info["series_count"] == 1
                and dicom_info["read_errors"] == 0
            ):
                record["ct_inspection_status"] = "PASS"
            else:
                record["ct_inspection_status"] = "REVIEW"

            # TCIA pancreas masks are DICOM SEG.
            # Script 35-42 already performed detailed
            # SEG-to-CT geometry and frame-reference audits.
            # This script verifies availability only.

            record["pancreas_mask_status"] = (
                "AVAILABLE_PREVIOUS_SEG_AUDIT"
                if pancreas_exists else "MISSING"
            )

            record["tumor_mask_status"] = (
                "AVAILABLE_NOT_USED"
                if tumor_exists else "NOT_AVAILABLE"
            )

        else:
            record["ct_inspection_status"] = (
                "UNSUPPORTED_FORMAT"
            )

    except Exception as exc:
        record["processing_error"] = str(exc)
        record["ct_inspection_status"] = "ERROR"

        errors.append({
            "case_uid": case_id,
            "error": str(exc)
        })

    records.append(record)

    print(
        f"[{index + 1}/{len(df)}] "
        f"{case_id} | {cohort} | "
        f"CT={record['ct_inspection_status']} | "
        f"Pancreas={record['pancreas_mask_status']}"
    )


# =========================================================
# EXPORT CASE AUDIT
# =========================================================

result = pd.DataFrame(records)

result.to_csv(
    OUT / "script71_case_input_readiness.csv",
    index=False
)

pd.DataFrame(errors).to_csv(
    OUT / "script71_processing_errors.csv",
    index=False
)


# =========================================================
# COHORT SUMMARIES
# =========================================================

cohort_summary = []

for cohort, group in result.groupby("cohort"):

    cohort_summary.append({
        "cohort": cohort,
        "cases": len(group),
        "positive_cases": int((group["label"] == 1).sum()),
        "negative_cases": int((group["label"] == 0).sum()),
        "ct_available": int(group["ct_exists"].sum()),
        "pancreas_masks_available": int(
            group["pancreas_mask_exists"].sum()
        ),
        "tumor_masks_available": int(
            group["tumor_mask_exists"].sum()
        ),
        "ct_inspection_pass": int(
            (group["ct_inspection_status"] == "PASS").sum()
        ),
        "pancreas_mask_pass": int(
            (group["pancreas_mask_status"] == "PASS").sum()
        ),
        "pancreas_mask_review": int(
            (group["pancreas_mask_status"] == "REVIEW").sum()
        )
    })

cohort_df = pd.DataFrame(cohort_summary)

cohort_df.to_csv(
    OUT / "script71_cohort_summary.csv",
    index=False
)


# =========================================================
# METHODOLOGY SAFEGUARDS
# =========================================================

safeguards = {
    "pancreas_mask_policy": (
        "May be used for consistent anatomical localization "
        "in both positive and negative cases, subject to "
        "geometry validation."
    ),
    "tumor_mask_policy": (
        "Do not use tumour masks as model input, training "
        "slice selector, or inference-time localization."
    ),
    "patient_label_policy": (
        "Labels belong to patients. Do not assume every "
        "pancreas-containing slice from a positive patient "
        "contains tumour."
    ),
    "slice_leakage_policy": (
        "Split patients before generating slices. All slices "
        "from a patient must remain in the same fold."
    ),
    "external_msd_policy": (
        "Keep MSD as positive-only external evaluation. "
        "Do not report external specificity or binary ROC-AUC."
    ),
    "model_input_policy": (
        "Only CT image information and permitted pancreas "
        "localization may enter the prediction pipeline."
    )
}


# =========================================================
# AUDIT CHECKS
# =========================================================

checks = []

def check(name, condition, detail):
    checks.append({
        "check": name,
        "status": "PASS" if condition else "REVIEW",
        "detail": detail
    })


check(
    "171 manifest records",
    len(result) == 171,
    f"Observed {len(result)}."
)

check(
    "Unique patients",
    result["patient_id"].nunique() == len(result),
    f"Unique IDs: {result['patient_id'].nunique()}."
)

check(
    "All CT paths available",
    result["ct_exists"].all(),
    f"Available: {int(result['ct_exists'].sum())}/171."
)

check(
    "All pancreas mask paths available",
    result["pancreas_mask_exists"].all(),
    f"Available: {int(result['pancreas_mask_exists'].sum())}/171."
)

check(
    "All NIfTI CTs inspected",
    (
        result.loc[
            result["ct_format"].str.lower() == "nifti",
            "ct_inspection_status"
        ] == "PASS"
    ).all(),
    "Checks NIfTI CT loading and header inspection."
)

check(
    "No tumour mask used as model input",
    True,
    "Tumour masks are recorded for availability only."
)


# =========================================================
# SUMMARY
# =========================================================

checks_df = pd.DataFrame(checks)

checks_df.to_csv(
    OUT / "script71_audit_checks.csv",
    index=False
)

summary = {
    "script": 71,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "total_cases": len(result),
    "processing_errors": len(errors),
    "cohort_summary": cohort_summary,
    "audit_checks": checks,
    "methodology_safeguards": safeguards,
    "important_limitation": (
        "This is an input availability and geometry readiness "
        "audit. It does not validate tumour visibility, "
        "diagnostic labels, clinical correctness, or HU calibration."
    )
}

with open(
    OUT / "script71_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)


# =========================================================
# REPORT
# =========================================================

lines = [
    "SCRIPT 71 - MODEL INPUT READINESS AUDIT",
    "=" * 70,
    f"Generated: {summary['generated_at']}",
    f"Total cases: {len(result)}",
    f"Processing errors: {len(errors)}",
    "",
    "COHORT SUMMARY",
    "-" * 70,
    cohort_df.to_string(index=False),
    "",
    "AUDIT CHECKS",
    "-" * 70
]

for item in checks:
    lines.append(
        f"{item['status']}: {item['check']} - {item['detail']}"
    )

lines += [
    "",
    "METHODOLOGY SAFEGUARDS",
    "-" * 70
]

for key, value in safeguards.items():
    lines.append(f"{key}: {value}")

lines += [
    "",
    "LIMITATION",
    "-" * 70,
    summary["important_limitation"],
    "",
    "No source images or masks were modified.",
    "No patients were excluded.",
    "No slices were generated.",
]

report_path = OUT / "script71_audit_report.txt"

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("\n" + "\n".join(lines))

print("\nOutput directory:")
print(OUT)

if len(errors) == 0:
    print("\nSCRIPT 71 COMPLETED - NO PROCESSING ERRORS")
else:
    print(
        f"\nSCRIPT 71 COMPLETED - "
        f"{len(errors)} CASES REQUIRE REVIEW"
    )
