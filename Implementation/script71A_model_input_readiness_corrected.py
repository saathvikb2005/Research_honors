
from pathlib import Path
import json
import traceback
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
import pydicom


# ============================================================
# SCRIPT 71A
# CORRECTED MODEL INPUT READINESS AUDIT
# ============================================================

BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR
    / "results"
    / "cohort_phase"
    / "script43"
    / "integrated_cohort_manifest_v2.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "preprocessing"
    / "script71A_model_input_readiness_corrected"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Do not use ct_format to determine the input type.
# Actual file paths and cohort determine the audit route.


def is_nifti(path):
    if not path:
        return False
    value = str(path).lower()
    return value.endswith(".nii") or value.endswith(".nii.gz")


def safe_path(value):
    if pd.isna(value) or not str(value).strip():
        return None
    return Path(str(value).strip().strip('"'))


def nifti_spacing(img):
    return tuple(float(x) for x in img.header.get_zooms()[:3])


def affine_close(a, b, atol=1e-4):
    return bool(np.allclose(a, b, atol=atol, rtol=0))


def inspect_nifti_case(row):
    result = {
        "ct_path_check": "NOT_CHECKED",
        "pancreas_mask_check": "NOT_CHECKED",
        "ct_shape": "",
        "pancreas_shape": "",
        "ct_spacing": "",
        "pancreas_spacing": "",
        "ct_mask_affine_match": "",
        "pancreas_mask_nonempty": "",
        "tumor_mask_status": "",
        "case_status": "REVIEW",
        "details": ""
    }

    ct_path = safe_path(row.get("ct_path"))
    pancreas_path = safe_path(row.get("pancreas_mask_path"))
    tumor_path = safe_path(row.get("tumor_mask_path"))

    problems = []

    # CT file
    if ct_path is None:
        result["ct_path_check"] = "MISSING_PATH"
        problems.append("CT path is blank")
    elif not ct_path.exists():
        result["ct_path_check"] = "FILE_NOT_FOUND"
        problems.append(f"CT file not found: {ct_path}")
    elif not is_nifti(ct_path):
        result["ct_path_check"] = "UNSUPPORTED_FILE_EXTENSION"
        problems.append(f"CT path is not NIfTI: {ct_path}")
    else:
        try:
            ct_img = nib.load(str(ct_path))
            ct_shape = tuple(int(x) for x in ct_img.shape[:3])
            ct_spacing = nifti_spacing(ct_img)

            result["ct_path_check"] = "PASS"
            result["ct_shape"] = str(ct_shape)
            result["ct_spacing"] = str(ct_spacing)
        except Exception as exc:
            ct_img = None
            result["ct_path_check"] = "LOAD_ERROR"
            problems.append(f"CT NIfTI load error: {exc}")

    # Pancreas mask
    if pancreas_path is None:
        result["pancreas_mask_check"] = "MISSING_PATH"
        problems.append("Pancreas mask path is blank")
    elif not pancreas_path.exists():
        result["pancreas_mask_check"] = "FILE_NOT_FOUND"
        problems.append(f"Pancreas mask not found: {pancreas_path}")
    elif not is_nifti(pancreas_path):
        result["pancreas_mask_check"] = "UNSUPPORTED_FILE_EXTENSION"
        problems.append("Pancreas mask is not a NIfTI file")
    else:
        try:
            mask_img = nib.load(str(pancreas_path))
            mask_data = np.asanyarray(mask_img.dataobj)

            mask_shape = tuple(int(x) for x in mask_img.shape[:3])
            mask_spacing = nifti_spacing(mask_img)
            nonempty = bool(np.any(mask_data > 0))

            result["pancreas_mask_check"] = "PASS"
            result["pancreas_shape"] = str(mask_shape)
            result["pancreas_spacing"] = str(mask_spacing)
            result["pancreas_mask_nonempty"] = nonempty

            if not nonempty:
                problems.append("Pancreas mask is empty")

            if ct_img is not None:
                same_shape = tuple(ct_img.shape[:3]) == mask_shape
                same_affine = affine_close(
                    ct_img.affine, mask_img.affine
                )

                result["ct_mask_affine_match"] = (
                    "PASS" if same_shape and same_affine else "FAIL"
                )

                if not same_shape:
                    problems.append("CT and pancreas mask shapes differ")
                if not same_affine:
                    problems.append("CT and pancreas mask affines differ")

        except Exception as exc:
            result["pancreas_mask_check"] = "LOAD_ERROR"
            problems.append(f"Pancreas mask load error: {exc}")

    # Tumour mask is recorded for inventory only.
    # It is NOT a model input.
    if tumor_path is None:
        result["tumor_mask_status"] = "NOT_PROVIDED"
    elif tumor_path.exists():
        result["tumor_mask_status"] = "AVAILABLE_NOT_USED"
    else:
        result["tumor_mask_status"] = "PATH_RECORDED_FILE_NOT_FOUND"

    if not problems:
        result["case_status"] = "PASS"
        result["details"] = "NIfTI CT and pancreas mask checks passed"
    else:
        result["case_status"] = "REVIEW"
        result["details"] = " | ".join(problems)

    return result


def inspect_tcia_case(row):
    result = {
        "ct_path_check": "NOT_CHECKED",
        "pancreas_mask_check": "NOT_CHECKED",
        "ct_shape": "",
        "pancreas_shape": "",
        "ct_spacing": "",
        "pancreas_spacing": "",
        "ct_mask_affine_match": "PREVIOUS_SEG_AUDIT",
        "pancreas_mask_nonempty": "PREVIOUS_SEG_AUDIT",
        "tumor_mask_status": "",
        "dicom_file_count_observed": 0,
        "dicom_series_count_observed": 0,
        "case_status": "REVIEW",
        "details": ""
    }

    dicom_dir = safe_path(row.get("dicom_directory"))
    seg_path = safe_path(row.get("pancreas_mask_path"))
    problems = []

    # CT DICOM directory
    if dicom_dir is None:
        result["ct_path_check"] = "MISSING_DICOM_DIRECTORY"
        problems.append("dicom_directory is blank")
    elif not dicom_dir.exists() or not dicom_dir.is_dir():
        result["ct_path_check"] = "DICOM_DIRECTORY_NOT_FOUND"
        problems.append(f"DICOM directory unavailable: {dicom_dir}")
    else:
        dicom_files = []
        series_uids = set()
        readable_count = 0

        for file_path in dicom_dir.rglob("*"):
            if not file_path.is_file():
                continue

            try:
                ds = pydicom.dcmread(
                    str(file_path),
                    stop_before_pixels=True,
                    force=True
                )

                if getattr(ds, "Modality", "") != "CT":
                    continue

                readable_count += 1
                dicom_files.append(file_path)

                uid = getattr(ds, "SeriesInstanceUID", None)
                if uid:
                    series_uids.add(str(uid))

            except Exception:
                continue

        result["dicom_file_count_observed"] = readable_count
        result["dicom_series_count_observed"] = len(series_uids)

        if readable_count == 0:
            result["ct_path_check"] = "NO_READABLE_CT_DICOM"
            problems.append("No readable CT DICOM instances found")
        elif len(series_uids) != 1:
            result["ct_path_check"] = "REVIEW_SERIES_COUNT"
            problems.append(
                f"Expected one CT series; observed {len(series_uids)}"
            )
        else:
            result["ct_path_check"] = "PASS"

    # TCIA pancreas masks are DICOM SEG.
    # Prior Scripts 35–42 performed the detailed SEG-to-CT audit.
    if seg_path is None:
        result["pancreas_mask_check"] = "MISSING_SEG_PATH"
        problems.append("Pancreas SEG path is blank")
    elif not seg_path.exists():
        result["pancreas_mask_check"] = "SEG_FILE_NOT_FOUND"
        problems.append(f"SEG file not found: {seg_path}")
    else:
        try:
            seg_ds = pydicom.dcmread(
                str(seg_path),
                stop_before_pixels=True,
                force=True
            )
            modality = str(getattr(seg_ds, "Modality", ""))

            if modality == "SEG":
                result["pancreas_mask_check"] = (
                    "AVAILABLE_PREVIOUS_SEG_AUDIT"
                )
            else:
                result["pancreas_mask_check"] = (
                    f"REVIEW_UNEXPECTED_MODALITY_{modality}"
                )
                problems.append(
                    f"Expected DICOM SEG; observed modality {modality}"
                )
        except Exception as exc:
            result["pancreas_mask_check"] = "SEG_READ_ERROR"
            problems.append(f"SEG header read error: {exc}")

    # TCIA controls have no tumour mask by design.
    if safe_path(row.get("tumor_mask_path")) is None:
        result["tumor_mask_status"] = "NOT_PROVIDED_EXPECTED_FOR_CONTROL"
    else:
        tumor_path = safe_path(row.get("tumor_mask_path"))
        result["tumor_mask_status"] = (
            "AVAILABLE_NOT_USED"
            if tumor_path.exists()
            else "PATH_RECORDED_FILE_NOT_FOUND"
        )

    # A previous SEG audit is required for the complete geometry PASS.
    # This script does not pretend to repeat that validation.
    if (
        result["ct_path_check"] == "PASS"
        and result["pancreas_mask_check"]
        == "AVAILABLE_PREVIOUS_SEG_AUDIT"
    ):
        result["case_status"] = "PASS_WITH_PRIOR_SEG_AUDIT"
        result["details"] = (
            "CT DICOM series and SEG file available; "
            "detailed SEG frame-reference and geometry validation "
            "was performed in prior Scripts 35–42"
        )
    else:
        result["case_status"] = "REVIEW"
        result["details"] = " | ".join(problems) if problems else (
            "One or more checks require review"
        )

    return result


def main():
    print("=" * 70)
    print("SCRIPT 71A - CORRECTED MODEL INPUT READINESS AUDIT")
    print("=" * 70)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    df = pd.read_csv(MANIFEST_PATH)
    print(f"Manifest records: {len(df)}")
    print(f"Manifest columns: {list(df.columns)}")

    required = [
        "case_uid",
        "patient_id",
        "cohort",
        "label",
        "ct_path",
        "pancreas_mask_path",
        "tumor_mask_path",
        "dicom_directory"
    ]

    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Required manifest columns missing: {missing_columns}"
        )

    results = []

    for index, row in df.iterrows():
        cohort = str(row["cohort"]).strip()
        case_uid = str(row["case_uid"])

        print(
            f"[{index + 1}/{len(df)}] "
            f"{case_uid} | {cohort}"
        )

        try:
            if cohort in ("CPTAC-PDA", "MSD"):
                audit = inspect_nifti_case(row)
                input_type = "NIFTI"
            elif cohort == "TCIA-Pancreas-CT":
                audit = inspect_tcia_case(row)
                input_type = "DICOM_CT_AND_SEG"
            else:
                audit = {
                    "ct_path_check": "UNKNOWN_COHORT",
                    "pancreas_mask_check": "UNKNOWN_COHORT",
                    "ct_shape": "",
                    "pancreas_shape": "",
                    "ct_spacing": "",
                    "pancreas_spacing": "",
                    "ct_mask_affine_match": "",
                    "pancreas_mask_nonempty": "",
                    "tumor_mask_status": "",
                    "case_status": "REVIEW",
                    "details": f"Unrecognized cohort: {cohort}"
                }
                input_type = "UNKNOWN"

            record = {
                "case_uid": case_uid,
                "patient_id": row["patient_id"],
                "cohort": cohort,
                "label": row["label"],
                "input_type": input_type,
                "ct_path": row["ct_path"],
                "dicom_directory": row["dicom_directory"],
                "pancreas_mask_path": row["pancreas_mask_path"],
                "tumor_mask_path": row["tumor_mask_path"],
                "manifest_ct_format_ignored": row.get("ct_format", ""),
                **audit
            }

            results.append(record)

        except Exception as exc:
            results.append({
                "case_uid": case_uid,
                "patient_id": row.get("patient_id", ""),
                "cohort": cohort,
                "label": row.get("label", ""),
                "input_type": "ERROR",
                "case_status": "ERROR",
                "details": str(exc),
                "traceback": traceback.format_exc()
            })

    result_df = pd.DataFrame(results)

    case_csv = OUTPUT_DIR / "script71A_case_readiness.csv"
    result_df.to_csv(case_csv, index=False)

    # Cohort summary
    summary_rows = []

    for cohort, group in result_df.groupby("cohort", dropna=False):
        summary_rows.append({
            "cohort": cohort,
            "records": len(group),
            "pass": int(
                group["case_status"].astype(str).str.startswith("PASS").sum()
            ),
            "review": int((group["case_status"] == "REVIEW").sum()),
            "errors": int((group["case_status"] == "ERROR").sum()),
            "ct_pass": int((group["ct_path_check"] == "PASS").sum()),
            "pancreas_mask_pass": int(
                group["pancreas_mask_check"].astype(str).str.startswith(
                    ("PASS", "AVAILABLE_PREVIOUS")
                ).sum()
            )
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        OUTPUT_DIR / "script71A_cohort_summary.csv",
        index=False
    )

    # Duplicate and missing-ID checks
    duplicate_ids = int(result_df["patient_id"].duplicated().sum())
    missing_ids = int(result_df["patient_id"].isna().sum())

    status_counts = (
        result_df["case_status"]
        .value_counts(dropna=False)
        .to_dict()
    )

    summary = {
        "script": "71A",
        "audit": "Corrected model input readiness",
        "manifest_path": str(MANIFEST_PATH),
        "output_directory": str(OUTPUT_DIR),
        "total_records": int(len(result_df)),
        "unique_patient_ids": int(result_df["patient_id"].nunique()),
        "duplicate_patient_id_rows": duplicate_ids,
        "missing_patient_ids": missing_ids,
        "case_status_counts": {
            str(k): int(v) for k, v in status_counts.items()
        },
        "tumor_masks_are_model_inputs": False,
        "source_data_modified": False,
        "patients_excluded": 0,
        "slices_generated": 0,
        "important_note": (
            "TCIA SEG geometry and frame-reference validation relies "
            "on the previously completed Scripts 35-42. "
            "This script checks current CT directory and SEG availability; "
            "it does not repeat the complete SEG geometry audit."
        )
    }

    with open(
        OUTPUT_DIR / "script71A_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    # Human-readable report
    report_path = OUTPUT_DIR / "script71A_audit_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("SCRIPT 71A - CORRECTED MODEL INPUT READINESS AUDIT\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Total records: {len(result_df)}\n")
        f.write(f"Unique patients: {result_df['patient_id'].nunique()}\n")
        f.write(f"Duplicate patient ID rows: {duplicate_ids}\n")
        f.write(f"Missing patient IDs: {missing_ids}\n\n")

        f.write("CASE STATUS COUNTS\n")
        for status, count in status_counts.items():
            f.write(f"{status}: {count}\n")

        f.write("\nCOHORT SUMMARY\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n\nIMPORTANT INTERPRETATION\n")
        f.write(
            "1. NIfTI input type is detected from the actual file path, "
            "not ct_format.\n"
        )
        f.write(
            "2. TCIA CT availability is checked through dicom_directory, "
            "not ct_path.\n"
        )
        f.write(
            "3. TCIA SEG detailed geometry validation relies on prior "
            "Scripts 35-42.\n"
        )
        f.write(
            "4. Tumour masks are recorded for inventory only and are "
            "not model inputs.\n"
        )
        f.write(
            "5. No images or masks were modified; no patients were "
            "excluded; no slices were generated.\n"
        )

    print("\n" + "=" * 70)
    print("SCRIPT 71A COMPLETED")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("\nCase CSV:", case_csv)
    print("Cohort summary:", OUTPUT_DIR / "script71A_cohort_summary.csv")
    print("Summary JSON:", OUTPUT_DIR / "script71A_summary.json")
    print("Audit report:", report_path)


if __name__ == "__main__":
    main()
