
SCRIPT 51 - MANUAL ANNOTATION ADJUDICATION REGISTER
===================================================

Generated: 2026-12-08 12:02:22

INPUT
-----
D:\RESEARCH HONORS\Implementation\results\cohort_phase\script50\script50_final_91_case_qc.csv

COHORT
------
Total positive cases: 91
Cases requiring review: 18
Cases visually screened: 5

VISUAL SCREENING
----------------

pancreas_053
Status: VISUAL_SCREENED_PENDING_ADJUDICATION
Priority: HIGH
Observation: Five overlays reviewed. Tumour and pancreas contours are close but show limited overlap in several slices.

pancreas_306
Status: VISUAL_SCREENED_PENDING_ADJUDICATION
Priority: VERY_HIGH
Observation: Thirteen overlays reviewed. Distinct contour separation in early slices and partial overlap in later slices.

pancreas_185
Status: VISUAL_SCREENED_PENDING_ADJUDICATION
Priority: VERY_HIGH
Observation: Twelve overlays reviewed. Variable overlap and tumour-only contours in some later slices.

Pancreas_272
Status: VISUAL_SCREENED_PENDING_ADJUDICATION
Priority: HIGH
Observation: Twenty overlays reviewed. Partial overlap across several slices, followed by more pronounced separation.

C3N_02998
Status: VISUAL_SCREENED_PENDING_ADJUDICATION
Priority: MODERATE
Observation: Thirty-nine overlays reviewed. Generally stronger overlap, with some separated or additional pancreas mask components.


ADJUDICATION CATEGORIES
-----------------------
- ANATOMICAL_OVERLAP_ACCEPTABLE
- POSSIBLE_TUMOUR_EXTENSION
- ANNOTATION_BOUNDARY_DIFFERENCE
- POSSIBLE_ANNOTATION_INCONSISTENCY
- INCONCLUSIVE_REQUIRES_EXPERT_REVIEW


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
D:\RESEARCH HONORS\Implementation\results\cohort_phase\script51\script51_master_adjudication_register.csv
D:\RESEARCH HONORS\Implementation\results\cohort_phase\script51\script51_manual_review_shortlist.csv
D:\RESEARCH HONORS\Implementation\results\cohort_phase\script51\script51_adjudication_summary.csv
D:\RESEARCH HONORS\Implementation\results\cohort_phase\script51\script51_cohort_review_summary.csv
