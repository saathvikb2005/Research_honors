
"""
SCRIPT 63 - NIFTI HEADER, ENCODING AND EXTREME-VALUE PROVENANCE AUDIT

Purpose
-------
Investigate the origin and representation of extreme CT values across
the 91 NIfTI cases (42 CPTAC-PDA + 49 MSD).

This script examines:

1. NIfTI header metadata.
2. Stored datatype and bit depth.
3. Raw stored voxel values versus scaled voxel values.
4. Effective scl_slope and scl_inter.
5. Header scaling metadata.
6. Exact frequencies of -3024, -2048, -1024 and other extreme values.
7. Raw values corresponding to scaled values below -1024.
8. Spatial distribution of extreme voxels along each array axis.
9. Extreme-value bounding boxes and boundary concentration.
10. qform/sform codes and affine consistency.

No source images or masks are modified.
No patient is excluded.
No clipping or normalization is performed.

Run from:
D:\\RESEARCH HONORS\\Implementation

Command:
python .\\scripts\\63_nifti_header_encoding_provenance_audit.py
"""

from pathlib import Path
import re
import json
import warnings

import numpy as np
import pandas as pd
import nibabel as nib


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MANIFEST_PATH = (
    BASE_DIR
    / "results"
    / "cohort_phase"
    / "script53_corrected"
    / "preprocessing_manifest.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "preprocessing"
    / "script63_nifti_header_encoding_provenance_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTREME_THRESHOLD = -1024.0

EXACT_VALUES_TO_CHECK = [
    -3024.0,
    -2048.0,
    -1024.0,
    -1218.0,
    -1114.0,
]

BOUNDARY_WIDTHS = [1, 5, 10]

PRIORITY_CASES = [
    "C3L_00395",
    "C3L_04848",
    "C3N_01382",
    "C3L_03123",
    "pancreas_053",
    "pancreas_136",
]

FLOAT_ATOL = 1e-5
FLOAT_RTOL = 1e-6


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df, aliases, required=True):

    lookup = {
        normalize_name(col): col
        for col in df.columns
    }

    for alias in aliases:

        key = normalize_name(alias)

        if key in lookup:
            return lookup[key]

    if required:
        raise ValueError(
            f"Required column not found.\n"
            f"Aliases: {aliases}\n"
            f"Available: {list(df.columns)}"
        )

    return None


def safe_path(value):

    if value is None or pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() in {
        "nan", "none", "null"
    }:
        return None

    return Path(value)


def is_nifti(path):

    if path is None:
        return False

    name = path.name.lower()

    return (
        name.endswith(".nii")
        or name.endswith(".nii.gz")
    )


def json_safe(value):

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, tuple):
        return [json_safe(x) for x in value]

    return value


def get_effective_scaling(image):

    """
    NiBabel ArrayProxy stores effective scaling.

    The header scaling fields may appear as NaN after the scaling
    information has been consumed into the ArrayProxy.

    Therefore, inspect both:
      - header.get_slope_inter()
      - image.dataobj.slope / image.dataobj.inter
    """

    proxy = image.dataobj

    slope = getattr(proxy, "slope", None)
    intercept = getattr(proxy, "inter", None)

    if slope is None or not np.isfinite(slope):
        slope = 1.0

    if intercept is None or not np.isfinite(intercept):
        intercept = 0.0

    return float(slope), float(intercept)


def calculate_percentiles(array):

    finite = array[np.isfinite(array)]

    if finite.size == 0:
        return {
            "p01": np.nan,
            "p05": np.nan,
            "p50": np.nan,
            "p95": np.nan,
            "p99": np.nan,
        }

    values = np.percentile(
        finite,
        [1, 5, 50, 95, 99]
    )

    return {
        "p01": float(values[0]),
        "p05": float(values[1]),
        "p50": float(values[2]),
        "p95": float(values[3]),
        "p99": float(values[4]),
    }


# ============================================================
# 3. HEADER INSPECTION
# ============================================================

def inspect_header(image):

    header = image.header

    proxy_slope = getattr(
        image.dataobj,
        "slope",
        None
    )

    proxy_intercept = getattr(
        image.dataobj,
        "inter",
        None
    )

    try:
        header_slope, header_intercept = (
            header.get_slope_inter()
        )
    except Exception:
        header_slope = None
        header_intercept = None

    try:
        spatial_units, temporal_units = (
            header.get_xyzt_units()
        )
    except Exception:
        spatial_units = None
        temporal_units = None

    try:
        qform, qform_code = image.get_qform(
            coded=True
        )
    except Exception:
        qform = None
        qform_code = None

    try:
        sform, sform_code = image.get_sform(
            coded=True
        )
    except Exception:
        sform = None
        sform_code = None

    qform_sform_equal = None

    if qform is not None and sform is not None:

        qform_sform_equal = bool(
            np.allclose(
                qform,
                sform,
                atol=1e-5,
                rtol=0
            )
        )

    affine = image.affine

    try:
        orientation = nib.aff2axcodes(affine)
    except Exception:
        orientation = None

    try:
        header_dtype = str(header.get_data_dtype())
    except Exception:
        header_dtype = None

    try:
        bitpix = int(header["bitpix"])
    except Exception:
        bitpix = None

    try:
        dim_info = header.get_dim_info()
    except Exception:
        dim_info = None

    try:
        intent_code = int(header["intent_code"])
    except Exception:
        intent_code = None

    try:
        calibration_min = float(header["cal_min"])
        calibration_max = float(header["cal_max"])
    except Exception:
        calibration_min = None
        calibration_max = None

    return {
        "nifti_class": type(image).__name__,
        "nifti_version": (
            "NIfTI-2"
            if isinstance(image, nib.Nifti2Image)
            else "NIfTI-1"
        ),
        "shape": str(image.shape),
        "ndim": int(len(image.shape)),
        "dtype": header_dtype,
        "bitpix": bitpix,
        "dim_info": str(dim_info),
        "spatial_units": spatial_units,
        "temporal_units": temporal_units,
        "header_scl_slope": (
            float(header_slope)
            if header_slope is not None
            and np.isfinite(header_slope)
            else None
        ),
        "header_scl_inter": (
            float(header_intercept)
            if header_intercept is not None
            and np.isfinite(header_intercept)
            else None
        ),
        "proxy_scl_slope": (
            float(proxy_slope)
            if proxy_slope is not None
            and np.isfinite(proxy_slope)
            else None
        ),
        "proxy_scl_inter": (
            float(proxy_intercept)
            if proxy_intercept is not None
            and np.isfinite(proxy_intercept)
            else None
        ),
        "qform_code": (
            int(qform_code)
            if qform_code is not None
            else None
        ),
        "sform_code": (
            int(sform_code)
            if sform_code is not None
            else None
        ),
        "qform_sform_equal": qform_sform_equal,
        "orientation": str(orientation),
        "voxel_spacing": str(
            nib.affines.voxel_sizes(affine)
        ),
        "affine": json.dumps(
            affine.tolist()
        ),
        "qform": (
            json.dumps(qform.tolist())
            if qform is not None
            else None
        ),
        "sform": (
            json.dumps(sform.tolist())
            if sform is not None
            else None
        ),
        "cal_min": calibration_min,
        "cal_max": calibration_max,
        "intent_code": intent_code,
    }


# ============================================================
# 4. RAW AND SCALED ARRAY COMPARISON
# ============================================================

def load_raw_and_scaled(image):

    """
    Return:
      raw: unscaled stored array
      scaled: NIfTI proxy-scaled array

    The raw array retains the stored datatype.
    The scaled array is converted to float32 for analysis.
    """

    proxy = image.dataobj

    if not hasattr(proxy, "get_unscaled"):
        raise TypeError(
            "NIfTI image proxy does not expose get_unscaled()."
        )

    raw = np.asarray(
        proxy.get_unscaled()
    )

    scaled = np.asarray(
        proxy,
        dtype=np.float32
    )

    if raw.shape != scaled.shape:
        raise ValueError(
            "Raw and scaled arrays have different shapes."
        )

    return raw, scaled


def compare_scaling(raw, scaled, slope, intercept):

    """
    Compare the actual scaled array against the expected
    raw * slope + intercept transformation.

    This is a numerical consistency check, not proof that
    the source intensities are clinically calibrated HU.
    """

    predicted = (
        raw.astype(np.float64)
        * float(slope)
        + float(intercept)
    )

    actual = scaled.astype(np.float64)

    difference = np.abs(predicted - actual)

    finite = (
        np.isfinite(predicted)
        & np.isfinite(actual)
    )

    if not finite.any():

        return {
            "scaling_match": False,
            "scaling_max_absolute_difference": np.nan,
            "scaling_mean_absolute_difference": np.nan,
            "scaling_mismatch_voxels": None,
            "scaling_checked_voxels": 0,
        }

    mismatch = ~np.isclose(
        predicted[finite],
        actual[finite],
        atol=FLOAT_ATOL,
        rtol=FLOAT_RTOL
    )

    return {
        "scaling_match": bool(not mismatch.any()),
        "scaling_max_absolute_difference": float(
            difference[finite].max()
        ),
        "scaling_mean_absolute_difference": float(
            difference[finite].mean()
        ),
        "scaling_mismatch_voxels": int(
            mismatch.sum()
        ),
        "scaling_checked_voxels": int(
            finite.sum()
        ),
    }


# ============================================================
# 5. VALUE DISTRIBUTION
# ============================================================

def value_distribution(
    case_id,
    cohort,
    raw,
    scaled,
    extreme_mask
):

    records = []

    if not extreme_mask.any():
        return records

    raw_extreme = raw[extreme_mask]
    scaled_extreme = scaled[extreme_mask]

    # Raw values corresponding to scaled extreme voxels.
    raw_values, raw_counts = np.unique(
        raw_extreme,
        return_counts=True
    )

    for value, count in zip(raw_values, raw_counts):

        records.append({
            "case_id": case_id,
            "cohort": cohort,
            "value_type": "raw_stored_value",
            "intensity_value": float(value),
            "voxel_count": int(count),
            "fraction_of_scaled_extreme_voxels": (
                float(count) / len(scaled_extreme)
            ),
        })

    # Scaled extreme-value distribution.
    scaled_values, scaled_counts = np.unique(
        scaled_extreme,
        return_counts=True
    )

    for value, count in zip(
        scaled_values,
        scaled_counts
    ):

        records.append({
            "case_id": case_id,
            "cohort": cohort,
            "value_type": "scaled_value",
            "intensity_value": float(value),
            "voxel_count": int(count),
            "fraction_of_scaled_extreme_voxels": (
                float(count) / len(scaled_extreme)
            ),
        })

    return records


# ============================================================
# 6. SPATIAL EXTENT AND BOUNDARY ANALYSIS
# ============================================================


def spatial_analysis(case_id, cohort, extreme_mask):
    """
    Efficiently calculate the spatial distribution of extreme voxels.

    Uses axis-wise projections instead of np.where() to avoid
    allocating large coordinate arrays for the entire 3D volume.

    Spatial positions are array-axis indices, not anatomical coordinates.
    """

    records = []

    # Calculate this only once.
    total_extreme = int(np.count_nonzero(extreme_mask))

    if total_extreme == 0:
        return records, {}

    spatial_summary = {}

    axis_names = ["axis_0", "axis_1", "axis_2"]

    for axis_index, axis_name in enumerate(axis_names):

        dimension_size = extreme_mask.shape[axis_index]

        # Count extreme voxels along the selected axis.
        # This reduces the 3D mask to a 1D projection.
        reduction_axes = tuple(
            i for i in range(extreme_mask.ndim)
            if i != axis_index
        )

        axis_counts = np.count_nonzero(
            extreme_mask,
            axis=reduction_axes
        )

        axis_counts = np.asarray(
            axis_counts,
            dtype=np.int64
        )

        # Record only positions containing extreme voxels.
        nonzero_positions = np.flatnonzero(axis_counts)

        for position in nonzero_positions:

            count = int(axis_counts[position])

            records.append({
                "case_id": case_id,
                "cohort": cohort,
                "axis": axis_name,
                "axis_index": int(position),
                "extreme_voxels": count,
                "fraction_of_case_extreme_voxels": (
                    float(count) / total_extreme
                )
            })

        if nonzero_positions.size == 0:
            continue

        # Spatial extent along this array axis.
        axis_min = int(nonzero_positions.min())
        axis_max = int(nonzero_positions.max())

        spatial_summary[f"{axis_name}_min"] = axis_min
        spatial_summary[f"{axis_name}_max"] = axis_max
        spatial_summary[f"{axis_name}_extent"] = (
            axis_max - axis_min + 1
        )

        # Boundary slab analysis.
        for width in BOUNDARY_WIDTHS:

            actual_width = min(
                int(width),
                dimension_size
            )

            low_count = int(
                axis_counts[:actual_width].sum()
            )

            high_count = int(
                axis_counts[-actual_width:].sum()
            )

            spatial_summary[
                f"{axis_name}_first_{width}_voxels"
            ] = low_count

            spatial_summary[
                f"{axis_name}_last_{width}_voxels"
            ] = high_count

            spatial_summary[
                f"{axis_name}_first_{width}_fraction"
            ] = (
                float(low_count) / total_extreme
            )

            spatial_summary[
                f"{axis_name}_last_{width}_fraction"
            ] = (
                float(high_count) / total_extreme
            )

    return records, spatial_summary



# ============================================================
# 7. EXACT VALUE CHECKS
# ============================================================

def exact_value_counts(
    case_id,
    cohort,
    raw,
    scaled
):

    records = []

    for value in EXACT_VALUES_TO_CHECK:

        raw_count = int(
            np.count_nonzero(raw == value)
        )

        scaled_count = int(
            np.count_nonzero(scaled == value)
        )

        records.append({
            "case_id": case_id,
            "cohort": cohort,
            "target_value": value,
            "raw_exact_count": raw_count,
            "scaled_exact_count": scaled_count,
        })

    return records


# ============================================================
# 8. PROCESS ONE CASE
# ============================================================

def process_case(row, columns):

    case_id = str(
        row[columns["case_id"]]
    ).strip()

    cohort = str(
        row[columns["cohort"]]
    ).strip()

    ct_path = safe_path(
        row[columns["ct_path"]]
    )

    if ct_path is None or not ct_path.exists():
        return {
            "error": {
                "case_id": case_id,
                "cohort": cohort,
                "error": "CT path missing or file not found.",
            }
        }

    if not is_nifti(ct_path):
        return None

    print(f"\nProcessing {case_id} | {cohort}")

    try:

        image = nib.load(str(ct_path))

        if len(image.shape) != 3:
            raise ValueError(
                f"Expected 3D NIfTI; got {image.shape}"
            )

        # ----------------------------------------------------
        # Header
        # ----------------------------------------------------

        header_info = inspect_header(image)

        # ----------------------------------------------------
        # Raw and scaled values
        # ----------------------------------------------------

        raw, scaled = load_raw_and_scaled(image)

        finite_mask = np.isfinite(scaled)

        extreme_mask = (
            finite_mask
            & (scaled < EXTREME_THRESHOLD)
        )

        total_finite = int(finite_mask.sum())
        extreme_count = int(extreme_mask.sum())

        slope, intercept = get_effective_scaling(
            image
        )

        scaling_comparison = compare_scaling(
            raw,
            scaled,
            slope,
            intercept
        )

        # ----------------------------------------------------
        # Summary statistics
        # ----------------------------------------------------

        raw_finite = raw[
            np.isfinite(raw)
        ]

        scaled_finite = scaled[
            finite_mask
        ]

        raw_percentiles = calculate_percentiles(
            raw.astype(np.float64)
        )

        scaled_percentiles = calculate_percentiles(
            scaled
        )

        summary = {
            "case_id": case_id,
            "cohort": cohort,
            "ct_path": str(ct_path),
            **header_info,
            "effective_slope": slope,
            "effective_intercept": intercept,
            "total_voxels": int(scaled.size),
            "finite_voxels": total_finite,
            "raw_minimum": (
                float(raw_finite.min())
                if raw_finite.size else np.nan
            ),
            "raw_maximum": (
                float(raw_finite.max())
                if raw_finite.size else np.nan
            ),
            "scaled_minimum": (
                float(scaled_finite.min())
                if scaled_finite.size else np.nan
            ),
            "scaled_maximum": (
                float(scaled_finite.max())
                if scaled_finite.size else np.nan
            ),
            "extreme_voxels_scaled": extreme_count,
            "extreme_fraction_scaled": (
                extreme_count / total_finite
                if total_finite else np.nan
            ),
            "raw_values_below_minus_1024": int(
                np.count_nonzero(
                    raw.astype(np.float64)
                    < EXTREME_THRESHOLD
                )
            ),
            "raw_values_below_minus_2000": int(
                np.count_nonzero(
                    raw.astype(np.float64) < -2000
                )
            ),
            "raw_exact_minus_3024": int(
                np.count_nonzero(raw == -3024)
            ),
            "raw_exact_minus_2048": int(
                np.count_nonzero(raw == -2048)
            ),
            "scaled_exact_minus_3024": int(
                np.count_nonzero(scaled == -3024)
            ),
            "scaled_exact_minus_2048": int(
                np.count_nonzero(scaled == -2048)
            ),
            "scaled_exact_minus_1024": int(
                np.count_nonzero(scaled == -1024)
            ),
            "priority_case": (
                case_id in PRIORITY_CASES
            ),
            **scaling_comparison,
        }

        for key, value in raw_percentiles.items():
            summary[f"raw_{key}"] = value

        for key, value in scaled_percentiles.items():
            summary[f"scaled_{key}"] = value

        # ----------------------------------------------------
        # Exact value distribution
        # ----------------------------------------------------

        value_records = value_distribution(
            case_id,
            cohort,
            raw,
            scaled,
            extreme_mask
        )

        # ----------------------------------------------------
        # Spatial distribution
        # ----------------------------------------------------

        spatial_records, spatial_summary = (
            spatial_analysis(
                case_id,
                cohort,
                extreme_mask
            )
        )

        summary.update(spatial_summary)

        # ----------------------------------------------------
        # Exact-value checks
        # ----------------------------------------------------

        exact_records = exact_value_counts(
            case_id,
            cohort,
            raw,
            scaled
        )

        print(f"  Shape: {image.shape}")
        print(f"  Datatype: {header_info['dtype']}")
        print(f"  Bitpix: {header_info['bitpix']}")
        print(f"  Effective slope: {slope}")
        print(f"  Effective intercept: {intercept}")
        print(f"  Scaled extreme voxels: {extreme_count:,}")
        print(
            f"  Scaled extreme fraction: "
            f"{summary['extreme_fraction_scaled']:.6%}"
        )
        print(
            f"  Raw -3024: "
            f"{summary['raw_exact_minus_3024']:,}"
        )
        print(
            f"  Raw -2048: "
            f"{summary['raw_exact_minus_2048']:,}"
        )
        print(
            f"  Scaling match: "
            f"{scaling_comparison['scaling_match']}"
        )

        # ----------------------------------------------------
        # Save priority-case raw/scaled diagnostics
        # ----------------------------------------------------

        if case_id in PRIORITY_CASES:

            priority_dir = (
                OUTPUT_DIR
                / "priority_cases"
                / case_id
            )

            priority_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            pd.DataFrame(
                value_records
            ).to_csv(
                priority_dir
                / "raw_scaled_extreme_value_distribution.csv",
                index=False
            )

            pd.DataFrame(
                spatial_records
            ).to_csv(
                priority_dir
                / "spatial_axis_projection.csv",
                index=False
            )

            pd.DataFrame(
                exact_records
            ).to_csv(
                priority_dir
                / "exact_value_checks.csv",
                index=False
            )

            with open(
                priority_dir / "header_details.json",
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    {
                        **header_info,
                        "effective_slope": slope,
                        "effective_intercept": intercept,
                        "scaling_comparison": (
                            scaling_comparison
                        ),
                    },
                    file,
                    indent=2
                )

        return {
            "summary": summary,
            "value_records": value_records,
            "spatial_records": spatial_records,
            "exact_records": exact_records,
        }

    except Exception as exc:

        print(
            f"  ERROR: {type(exc).__name__}: {exc}"
        )

        return {
            "error": {
                "case_id": case_id,
                "cohort": cohort,
                "error": (
                    f"{type(exc).__name__}: {exc}"
                ),
            }
        }


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 76)
    print("SCRIPT 63 - NIFTI HEADER AND ENCODING PROVENANCE AUDIT")
    print("=" * 76)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    columns = {
        "case_id": find_column(
            manifest,
            [
                "patient_id",
                "case_id",
                "subject_id",
                "PatientID",
            ]
        ),
        "cohort": find_column(
            manifest,
            ["cohort", "dataset", "source"]
        ),
        "ct_path": find_column(
            manifest,
            [
                "ct_path",
                "image_path",
                "ct_nifti_path",
                "volume_path",
            ]
        ),
    }

    print(f"\nManifest rows: {len(manifest)}")

    print("\nResolved columns:")

    for key, value in columns.items():
        print(f"  {key}: {value}")

    # --------------------------------------------------------
    # Select all existing NIfTI CT cases
    # --------------------------------------------------------

    selected_rows = []

    for _, row in manifest.iterrows():

        path = safe_path(
            row[columns["ct_path"]]
        )

        if is_nifti(path) and path.exists():
            selected_rows.append(row)

    print(
        f"\nExisting NIfTI cases selected: "
        f"{len(selected_rows)}"
    )

    # --------------------------------------------------------
    # Process cases
    # --------------------------------------------------------

    summaries = []
    all_values = []
    all_spatial = []
    all_exact = []
    errors = []

    for row in selected_rows:

        result = process_case(
            row,
            columns
        )

        if result is None:
            continue

        if "error" in result:
            errors.append(result["error"])
            continue

        summaries.append(
            result["summary"]
        )

        all_values.extend(
            result["value_records"]
        )

        all_spatial.extend(
            result["spatial_records"]
        )

        all_exact.extend(
            result["exact_records"]
        )

    summary_df = pd.DataFrame(
        summaries
    )

    values_df = pd.DataFrame(
        all_values
    )

    spatial_df = pd.DataFrame(
        all_spatial
    )

    exact_df = pd.DataFrame(
        all_exact
    )

    # --------------------------------------------------------
    # Save complete summaries
    # --------------------------------------------------------

    summary_df.to_csv(
        OUTPUT_DIR
        / "script63_header_encoding_case_summary.csv",
        index=False
    )

    values_df.to_csv(
        OUTPUT_DIR
        / "script63_raw_scaled_value_distribution.csv",
        index=False
    )

    spatial_df.to_csv(
        OUTPUT_DIR
        / "script63_spatial_axis_projection.csv",
        index=False
    )

    exact_df.to_csv(
        OUTPUT_DIR
        / "script63_exact_value_checks.csv",
        index=False
    )

    pd.DataFrame(errors).to_csv(
        OUTPUT_DIR
        / "script63_processing_errors.csv",
        index=False
    )

    # --------------------------------------------------------
    # Flagged cases only
    # --------------------------------------------------------

    if not summary_df.empty:

        flagged_df = summary_df[
            summary_df["extreme_voxels_scaled"] > 0
        ].copy()

        flagged_df.to_csv(
            OUTPUT_DIR
            / "script63_flagged_cases.csv",
            index=False
        )

        # ----------------------------------------------------
        # Cohort summary
        # ----------------------------------------------------

        cohort_summary = (
            summary_df
            .groupby("cohort", dropna=False)
            .agg(
                case_count=("case_id", "count"),
                flagged_cases=(
                    "extreme_voxels_scaled",
                    lambda x: int((x > 0).sum())
                ),
                total_scaled_extreme_voxels=(
                    "extreme_voxels_scaled",
                    "sum"
                ),
                cases_with_nonidentity_scaling=(
                    "scaling_match",
                    lambda x: int((~x.astype(bool)).sum())
                ),
                cases_with_raw_minus_3024=(
                    "raw_exact_minus_3024",
                    lambda x: int((x > 0).sum())
                ),
                cases_with_raw_minus_2048=(
                    "raw_exact_minus_2048",
                    lambda x: int((x > 0).sum())
                ),
                mean_extreme_fraction=(
                    "extreme_fraction_scaled",
                    "mean"
                ),
            )
            .reset_index()
        )

        cohort_summary.to_csv(
            OUTPUT_DIR
            / "script63_cohort_summary.csv",
            index=False
        )

    # --------------------------------------------------------
    # Scaling status summary
    # --------------------------------------------------------

    if not summary_df.empty:

        scaling_summary = (
            summary_df
            .groupby(
                [
                    "cohort",
                    "effective_slope",
                    "effective_intercept",
                    "dtype",
                    "bitpix",
                ],
                dropna=False
            )
            .agg(
                cases=("case_id", "count"),
                cases_with_extremes=(
                    "extreme_voxels_scaled",
                    lambda x: int((x > 0).sum())
                ),
                scaling_matches=(
                    "scaling_match",
                    "sum"
                ),
            )
            .reset_index()
        )

        scaling_summary.to_csv(
            OUTPUT_DIR
            / "script63_scaling_group_summary.csv",
            index=False
        )

    # --------------------------------------------------------
    # Audit report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR
        / "script63_audit_report.txt"
    )

    flagged_count = (
        int(
            (summary_df["extreme_voxels_scaled"] > 0).sum()
        )
        if not summary_df.empty
        else 0
    )

    scaling_mismatch_count = (
        int(
            (~summary_df["scaling_match"].astype(bool)).sum()
        )
        if not summary_df.empty
        else 0
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SCRIPT 63 - NIFTI HEADER AND ENCODING PROVENANCE AUDIT\n"
        )

        file.write("=" * 76 + "\n\n")

        file.write(
            f"Manifest: {MANIFEST_PATH}\n"
        )

        file.write(
            f"Output: {OUTPUT_DIR}\n\n"
        )

        file.write(
            f"NIfTI cases selected: {len(selected_rows)}\n"
        )

        file.write(
            f"Cases processed: {len(summary_df)}\n"
        )

        file.write(
            f"Cases with scaled extreme values: {flagged_count}\n"
        )

        file.write(
            f"Processing errors: {len(errors)}\n"
        )

        file.write(
            f"Scaling mismatches: {scaling_mismatch_count}\n\n"
        )

        file.write("PRIORITY CASES\n")
        file.write("-" * 76 + "\n")

        for case_id in PRIORITY_CASES:

            row_match = (
                summary_df[
                    summary_df["case_id"] == case_id
                ]
                if not summary_df.empty
                else pd.DataFrame()
            )

            if row_match.empty:

                file.write(
                    f"{case_id}: NOT FOUND OR PROCESSING ERROR\n"
                )

            else:

                record = row_match.iloc[0]

                file.write(
                    f"{case_id}: "
                    f"extreme_voxels="
                    f"{int(record['extreme_voxels_scaled']):,}, "
                    f"dtype={record['dtype']}, "
                    f"slope={record['effective_slope']}, "
                    f"intercept={record['effective_intercept']}, "
                    f"scaling_match={record['scaling_match']}\n"
                )

        file.write("\nMETHOD AND LIMITATIONS\n")
        file.write("-" * 76 + "\n")

        file.write(
            "1. Raw values are obtained using the NIfTI image proxy "
            "get_unscaled() method.\n"
        )

        file.write(
            "2. Scaled values are obtained through the NIfTI image "
            "proxy, which applies the effective NIfTI scaling.\n"
        )

        file.write(
            "3. Header scaling fields and proxy scaling fields are "
            "reported separately because NiBabel may consume scaling "
            "metadata into the proxy.\n"
        )

        file.write(
            "4. A numerical scaling match verifies consistency of "
            "the stored-to-scaled transformation; it does not prove "
            "that values are clinically calibrated HU.\n"
        )

        file.write(
            "5. Spatial projections use array-axis indices, not "
            "patient anatomical coordinates.\n"
        )

        file.write(
            "6. Boundary concentration does not independently prove "
            "that values are padding.\n"
        )

        file.write(
            "7. NIfTI header metadata alone cannot establish the "
            "complete original DICOM conversion history.\n"
        )

        file.write(
            "8. No source images or masks were modified.\n"
        )

        file.write(
            "9. No clipping, normalization, replacement or "
            "patient exclusion was performed.\n"
        )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("SCRIPT 63 COMPLETED")
    print("=" * 76)

    print(f"NIfTI cases processed: {len(summary_df)}")
    print(f"Flagged cases: {flagged_count}")
    print(f"Processing errors: {len(errors)}")
    print(f"Scaling mismatches: {scaling_mismatch_count}")

    if not summary_df.empty:

        print("\nCohort-level header and scaling summary:")

        print(
            summary_df.groupby(
                [
                    "cohort",
                    "dtype",
                    "bitpix",
                    "effective_slope",
                    "effective_intercept",
                ],
                dropna=False
            ).agg(
                cases=("case_id", "count"),
                flagged_cases=(
                    "extreme_voxels_scaled",
                    lambda x: int((x > 0).sum())
                ),
            ).to_string()
        )

        print("\nPriority cases:")

        print(
            summary_df[
                summary_df["case_id"].isin(PRIORITY_CASES)
            ][
                [
                    "case_id",
                    "dtype",
                    "bitpix",
                    "effective_slope",
                    "effective_intercept",
                    "raw_exact_minus_3024",
                    "raw_exact_minus_2048",
                    "extreme_voxels_scaled",
                    "scaling_match",
                ]
            ].to_string(index=False)
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nMain files:")
    print("  script63_header_encoding_case_summary.csv")
    print("  script63_flagged_cases.csv")
    print("  script63_cohort_summary.csv")
    print("  script63_scaling_group_summary.csv")
    print("  script63_raw_scaled_value_distribution.csv")
    print("  script63_spatial_axis_projection.csv")
    print("  script63_exact_value_checks.csv")
    print("  script63_processing_errors.csv")
    print("  script63_audit_report.txt")

    print("\nIMPORTANT:")
    print(
        "A matching scaling transformation does not establish "
        "that the source values are HU."
    )

    print(
        "Do not alter the original CT volumes based on this "
        "audit alone."
    )


if __name__ == "__main__":
    main()
