"""
SCRIPT 51
Manual Annotation Adjudication Register

Purpose:
    Create a reproducible manual-review register for all 91
    positive cases using Script 50 QC results.

Important:
    - No cases are automatically excluded.
    - Visual screening is not expert clinical adjudication.
    - Final decisions remain pending until manually entered.
"""

from pathlib import Path
from datetime import datetime
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

BASE = Path(
    r"D:\RESEARCH HONORS\Implementation\results\cohort_phase"
)

INPUT = BASE / "script50" / "script50_final_91_case_qc.csv"

OUT = BASE / "script51"
OUT.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT}")


# ============================================================
# 2. LOAD SCRIPT 50
# ============================================================

print("=" * 65)
print("SCRIPT 51 - MANUAL ANNOTATION ADJUDICATION")
print("=" * 65)

df = pd.read_csv(INPUT)

if len(df) != 91:
    raise ValueError(f"Expected 91 cases, found {len(df)}")

if df["patient_id"].duplicated().any():
    raise ValueError("Duplicate patient IDs found.")

print(f"[PASS] Loaded {len(df)} unique cases.")


# ============================================================
# 3. DEFINE VISUAL SCREENING OBSERVATIONS
# ============================================================

# These are preliminary observations from the submitted
# Script 49 overlay images, not expert clinical conclusions.

visual_observations = {
    "pancreas_053": {
        "screening_status": "VISUAL_SCREENED_PENDING_ADJUDICATION",
        "observation": (
            "Five overlays reviewed. Tumour and pancreas contours "
            "are close but show limited overlap in several slices."
        ),
        "review_priority": "HIGH",
    },

    "pancreas_306": {
        "screening_status": "VISUAL_SCREENED_PENDING_ADJUDICATION",
        "observation": (
            "Thirteen overlays reviewed. Distinct contour separation "
            "in early slices and partial overlap in later slices."
        ),
        "review_priority": "VERY_HIGH",
    },

    "pancreas_185": {
        "screening_status": "VISUAL_SCREENED_PENDING_ADJUDICATION",
        "observation": (
            "Twelve overlays reviewed. Variable overlap and "
            "tumour-only contours in some later slices."
        ),
        "review_priority": "VERY_HIGH",
    },

    "Pancreas_272": {
        "screening_status": "VISUAL_SCREENED_PENDING_ADJUDICATION",
        "observation": (
            "Twenty overlays reviewed. Partial overlap across "
            "several slices, followed by more pronounced separation."
        ),
        "review_priority": "HIGH",
    },

    "C3N_02998": {
        "screening_status": "VISUAL_SCREENED_PENDING_ADJUDICATION",
        "observation": (
            "Thirty-nine overlays reviewed. Generally stronger "
            "overlap, with some separated or additional pancreas "
            "mask components."
        ),
        "review_priority": "MODERATE",
    },
}


# ============================================================
# 4. CREATE MASTER REGISTER
# ============================================================

print("\n[1/5] Building master register...")

register = df.copy()

register["visual_screening_status"] = "NOT_VISUALLY_SCREENED"
register["visual_screening_observation"] = ""
register["manual_review_priority"] = "NOT_ASSIGNED"

for patient_id, details in visual_observations.items():

    mask = register["patient_id"] == patient_id

    if not mask.any():
        raise ValueError(
            f"Visually reviewed case missing from Script 50: {patient_id}"
        )

    register.loc[mask, "visual_screening_status"] = (
        details["screening_status"]
    )

    register.loc[mask, "visual_screening_observation"] = (
        details["observation"]
    )

    register.loc[mask, "manual_review_priority"] = (
        details["review_priority"]
    )


# ============================================================
# 5. ADD MANUAL ADJUDICATION FIELDS
# ============================================================

print("[2/5] Adding adjudication fields...")

register["manual_adjudication_category"] = "PENDING"

register["manual_adjudication_decision"] = "PENDING"

register["reviewer_name_or_id"] = ""

register["review_date"] = ""

register["review_evidence_reference"] = ""

register["reviewer_comments"] = ""

register["expert_review_required"] = "NOT_ASSESSED"

register["final_inclusion_status"] = "PROVISIONAL_RETAIN"

register["exclusion_reason"] = ""

register["adjudication_completed"] = False


# ============================================================
# 6. DEFINE REVIEW CATEGORIES
# ============================================================

review_categories = [
    "ANATOMICAL_OVERLAP_ACCEPTABLE",
    "POSSIBLE_TUMOUR_EXTENSION",
    "ANNOTATION_BOUNDARY_DIFFERENCE",
    "POSSIBLE_ANNOTATION_INCONSISTENCY",
    "INCONCLUSIVE_REQUIRES_EXPERT_REVIEW",
]

register["allowed_review_categories"] = (
    " | ".join(review_categories)
)


# ============================================================
# 7. CREATE REVIEW SHORTLIST
# ============================================================

print("[3/5] Creating review shortlist...")

shortlist = register[
    register["review_required"].astype(str).str.lower() == "true"
].copy()

shortlist = shortlist.sort_values(
    by=[
        "manual_review_priority",
        "cohort",
        "patient_id",
    ],
    ascending=[True, True, True]
)


# ============================================================
# 8. CREATE SUMMARY
# ============================================================

print("[4/5] Creating summary...")

summary = pd.DataFrame([
    {
        "metric": "Total positive cases",
        "value": len(register),
    },
    {
        "metric": "Cases requiring manual review",
        "value": len(shortlist),
    },
    {
        "metric": "Cases visually screened",
        "value": len(visual_observations),
    },
    {
        "metric": "Cases awaiting visual screening",
        "value": len(register) - len(visual_observations),
    },
    {
        "metric": "Cases with completed adjudication",
        "value": int(register["adjudication_completed"].sum()),
    },
    {
        "metric": "Cases excluded",
        "value": int(
            (register["final_inclusion_status"] == "EXCLUDE").sum()
        ),
    },
])

cohort_summary = (
    register.groupby("cohort")
    .agg(
        total_cases=("patient_id", "count"),
        review_cases=("review_required", "sum"),
        visually_screened=("visual_screening_status",
                           lambda x: (x != "NOT_VISUALLY_SCREENED").sum()),
    )
    .reset_index()
)


# ============================================================
# 9. EXPORT
# ============================================================

print("[5/5] Exporting files...")

timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

master_path = OUT / "script51_master_adjudication_register.csv"

shortlist_path = OUT / "script51_manual_review_shortlist.csv"

summary_path = OUT / "script51_adjudication_summary.csv"

cohort_path = OUT / "script51_cohort_review_summary.csv"

report_path = OUT / "script51_readme.txt"

register.to_csv(master_path, index=False)

shortlist.to_csv(shortlist_path, index=False)

summary.to_csv(summary_path, index=False)

cohort_summary.to_csv(cohort_path, index=False)


# ============================================================
# 10. HUMAN-READABLE REPORT
# ============================================================

report = f"""
SCRIPT 51 - MANUAL ANNOTATION ADJUDICATION REGISTER
===================================================

Generated: {timestamp}

INPUT
-----
{INPUT}

COHORT
------
Total positive cases: {len(register)}
Cases requiring review: {len(shortlist)}
Cases visually screened: {len(visual_observations)}

VISUAL SCREENING
----------------
"""

for patient_id, details in visual_observations.items():
    report += (
        f"\n{patient_id}\n"
        f"Status: {details['screening_status']}\n"
        f"Priority: {details['review_priority']}\n"
        f"Observation: {details['observation']}\n"
    )

report += """

ADJUDICATION CATEGORIES
-----------------------
"""

for category in review_categories:
    report += f"- {category}\n"

report += """

IMPORTANT
---------
1. Visual screening is preliminary.
2. Automated containment is not a clinical exclusion criterion.
3. No patient has been automatically excluded.
4. All final decisions require documented manual adjudication.
5. Expert review should be obtained where annotation validity
   cannot be established from the available evidence.

OUTPUT FILES
------------
"""

for path in [
    master_path,
    shortlist_path,
    summary_path,
    cohort_path,
]:
    report += f"{path}\n"

report_path.write_text(report, encoding="utf-8")


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("SCRIPT 51 COMPLETED")
print("=" * 65)

print(f"Total cases: {len(register)}")
print(f"Cases requiring review: {len(shortlist)}")
print(f"Cases visually screened: {len(visual_observations)}")
print("Cases excluded: 0")

print("\nCOHORT SUMMARY")
print(cohort_summary.to_string(index=False))

print("\nOUTPUT DIRECTORY:")
print(OUT) 