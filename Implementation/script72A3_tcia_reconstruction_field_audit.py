
from pathlib import Path
from collections import Counter
import json
import traceback

import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt


# ============================================================
# SCRIPT 72A3
# TCIA RECONSTRUCTION-FIELD BACKGROUND CHARACTERIZATION
#
# Scope:
#   All 80 TCIA-Pancreas-CT control patients.
#
# Comparison:
#   9 flagged patients vs 71 remaining patients.
#
# Analysis:
#   1. Extreme-value counts and percentages.
#   2. Exact transformed pixel-value frequencies.
#   3. Radial distribution of extreme pixels.
#   4. Slice-level extreme-value distribution.
#   5. Patient-level comparison.
#
# No source images or masks are modified.
# ============================================================


BASE_DIR = Path(r"D:\RESEARCH HONORS\Implementation")

MAPPING_PATH = (
    BASE_DIR / "results" / "cohort_phase" / "script43"
    / "tcia_annotation_mapping_audit.csv"
)

SCRIPT72A1_PATH = (
    BASE_DIR / "results" / "preprocessing"
    / "script72A1_corrected_roi_extreme_audit"
    / "script72A1_case_roi_intensity.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "preprocessing"
    / "script72A3_tcia_reconstruction_field_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------

EXTREME_THRESHOLD = -1024.0

# Radial distance is measured from the image centre.
# Bins are expressed as a fraction of the maximum
# centre-to-corner distance.
RADIAL_BIN_COUNT = 20

# Exact value frequencies to report separately.
SPECIAL_VALUES = [
    -4096,
    -3072,
    -3024,
    -2048,
    -1536,
    -1024,
]

# Number of most frequent exact values to save per patient.
TOP_VALUE_COUNT = 20

FLAGGED_PATIENTS = {
    "PANCREAS_0009",
    "PANCREAS_0020",
    "PANCREAS_0043",
    "PANCREAS_0008",
    "PANCREAS_0034",
    "PANCREAS_0005",
    "PANCREAS_0072",
    "PANCREAS_0038",
    "PANCREAS_0046",
}


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def percentage(numerator, denominator):

    if denominator <= 0:
        return np.nan

    return float(
        numerator / denominator * 100.0
    )


def get_patient_id_from_path(path):

    return Path(path).name


def radial_bin_indices(height, width, bin_count):

    y, x = np.indices(
        (height, width),
        dtype=np.float32
    )

    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0

    distance = np.sqrt(
        (x - center_x) ** 2
        + (y - center_y) ** 2
    )

    max_distance = np.sqrt(
        center_x ** 2
        + center_y ** 2
    )

    normalized = distance / max_distance

    indices = np.floor(
        normalized * bin_count
    ).astype(np.int32)

    indices = np.clip(
        indices,
        0,
        bin_count - 1
    )

    return indices


def get_ct_instances(directory):

    """
    Index CT DICOM instances by SOP Instance UID.

    Non-CT files and unreadable files are ignored.
    Duplicate CT SOP UIDs are treated as an error.
    """

    uid_to_path = {}

    unreadable_count = 0
    non_ct_count = 0

    for path in directory.rglob("*"):

        if not path.is_file():
            continue

        try:

            ds = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=True
            )

            modality = str(
                getattr(ds, "Modality", "")
            ).upper()

            if modality != "CT":

                non_ct_count += 1
                continue

            uid = getattr(
                ds,
                "SOPInstanceUID",
                None
            )

            if not uid:
                continue

            uid = str(uid)

            if uid in uid_to_path:

                raise ValueError(
                    f"Duplicate CT SOP Instance UID: {uid}"
                )

            uid_to_path[uid] = path

        except ValueError:
            raise

        except Exception:

            unreadable_count += 1

    return (
        uid_to_path,
        unreadable_count,
        non_ct_count
    )


def read_scaled_ct(path):

    ds = pydicom.dcmread(
        str(path),
        force=True
    )

    if str(
        getattr(ds, "Modality", "")
    ).upper() != "CT":

        raise ValueError(
            "DICOM instance is not CT"
        )

    pixels = ds.pixel_array.astype(
        np.float32
    )

    slope = float(
        getattr(ds, "RescaleSlope", 1.0)
    )

    intercept = float(
        getattr(ds, "RescaleIntercept", 0.0)
    )

    scaled = (
        pixels * slope + intercept
    )

    return ds, scaled, slope, intercept


# ------------------------------------------------------------
# Patient-level analysis
# ------------------------------------------------------------

def inspect_patient(patient_id, ct_directory):

    print(
        f"\nProcessing {patient_id}"
    )

    if not ct_directory.exists():

        raise FileNotFoundError(
            f"CT directory missing: {ct_directory}"
        )

    (
        uid_to_path,
        unreadable_count,
        non_ct_count
    ) = get_ct_instances(
        ct_directory
    )

    if not uid_to_path:

        raise ValueError(
            "No CT DICOM instances found"
        )

    # Sort deterministically by SOP UID.
    # This is not an anatomical slice-order assumption.
    ordered_instances = sorted(
        uid_to_path.items(),
        key=lambda item: item[0]
    )

    total_pixels = 0
    finite_pixels = 0
    extreme_pixels = 0

    patient_value_counter = Counter()

    special_value_counts = {
        str(value): 0
        for value in SPECIAL_VALUES
    }

    radial_total = np.zeros(
        RADIAL_BIN_COUNT,
        dtype=np.int64
    )

    radial_extreme = np.zeros(
        RADIAL_BIN_COUNT,
        dtype=np.int64
    )

    slice_records = []

    shape_counts = Counter()

    slope_values = set()
    intercept_values = set()

    for index, (sop_uid, ct_path) in enumerate(
        ordered_instances,
        start=1
    ):

        try:

            ds, ct, slope, intercept = read_scaled_ct(
                ct_path
            )

            if ct.ndim != 2:

                raise ValueError(
                    f"Unexpected CT shape: {ct.shape}"
                )

            height, width = ct.shape

            shape_counts[str(ct.shape)] += 1

            slope_values.add(slope)
            intercept_values.add(intercept)

            finite = np.isfinite(ct)

            extreme = (
                finite
                & (ct < EXTREME_THRESHOLD)
            )

            finite_count = int(
                np.count_nonzero(finite)
            )

            extreme_count = int(
                np.count_nonzero(extreme)
            )

            total_count = int(
                ct.size
            )

            total_pixels += total_count
            finite_pixels += finite_count
            extreme_pixels += extreme_count

            # Exact transformed values.
            values, counts = np.unique(
                ct[finite],
                return_counts=True
            )

            patient_value_counter.update({
                float(value): int(count)
                for value, count in zip(
                    values,
                    counts
                )
            })

            for special_value in SPECIAL_VALUES:

                special_value_counts[
                    str(special_value)
                ] += int(
                    np.count_nonzero(
                        finite & (ct == special_value)
                    )
                )

            # Radial distribution.
            radial_indices = radial_bin_indices(
                height,
                width,
                RADIAL_BIN_COUNT
            )

            total_by_radius = np.bincount(
                radial_indices[finite].ravel(),
                minlength=RADIAL_BIN_COUNT
            )

            extreme_by_radius = np.bincount(
                radial_indices[extreme].ravel(),
                minlength=RADIAL_BIN_COUNT
            )

            radial_total += total_by_radius
            radial_extreme += extreme_by_radius

            # DICOM geometric metadata.
            image_position = getattr(
                ds,
                "ImagePositionPatient",
                None
            )

            image_orientation = getattr(
                ds,
                "ImageOrientationPatient",
                None
            )

            slice_location = getattr(
                ds,
                "SliceLocation",
                None
            )

            if image_position is not None:

                position_z = float(
                    image_position[2]
                )

            else:

                position_z = np.nan

            slice_records.append({

                "patient_id": patient_id,

                "sop_instance_uid": sop_uid,

                "ct_filename": ct_path.name,

                "height": height,

                "width": width,

                "total_pixels": total_count,

                "finite_pixels": finite_count,

                "extreme_pixels": extreme_count,

                "extreme_pixel_pct": percentage(
                    extreme_count,
                    finite_count
                ),

                "slice_location": (
                    float(slice_location)
                    if slice_location is not None
                    else np.nan
                ),

                "image_position_z": position_z,

                "has_image_orientation": (
                    image_orientation is not None
                ),

                "rescale_slope": slope,

                "rescale_intercept": intercept,

                "status": "PASS",

                "error": "",

            })

        except Exception as exc:

            slice_records.append({

                "patient_id": patient_id,

                "sop_instance_uid": sop_uid,

                "ct_filename": ct_path.name,

                "status": "ERROR",

                "error": str(exc),

            })

        if index % 20 == 0:

            print(
                f"  Processed {index}/{len(ordered_instances)}"
            )

    successful_slices = [
        record
        for record in slice_records
        if record.get("status") == "PASS"
    ]

    failed_slices = [
        record
        for record in slice_records
        if record.get("status") != "PASS"
    ]

    if finite_pixels == 0:

        raise ValueError(
            "No finite CT pixels processed"
        )

    # Radial percentage is calculated from all finite
    # pixels within each radial bin.
    radial_records = []

    for bin_index in range(RADIAL_BIN_COUNT):

        lower = (
            bin_index / RADIAL_BIN_COUNT
        )

        upper = (
            (bin_index + 1) / RADIAL_BIN_COUNT
        )

        radial_records.append({

            "patient_id": patient_id,

            "radial_bin": bin_index,

            "normalized_radius_lower": lower,

            "normalized_radius_upper": upper,

            "finite_pixel_count": int(
                radial_total[bin_index]
            ),

            "extreme_pixel_count": int(
                radial_extreme[bin_index]
            ),

            "extreme_pixel_pct": percentage(
                radial_extreme[bin_index],
                radial_total[bin_index]
            ),

        })

    top_values = (
        patient_value_counter.most_common(
            TOP_VALUE_COUNT
        )
    )

    summary = {

        "patient_id": patient_id,

        "group": (
            "FLAGGED_9"
            if patient_id in FLAGGED_PATIENTS
            else "REMAINING_71"
        ),

        "ct_directory": str(ct_directory),

        "ct_instances_found": len(
            ordered_instances
        ),

        "successful_slices": len(
            successful_slices
        ),

        "failed_slices": len(
            failed_slices
        ),

        "unreadable_files": unreadable_count,

        "non_ct_files": non_ct_count,

        "total_pixels": total_pixels,

        "finite_pixels": finite_pixels,

        "extreme_pixels": extreme_pixels,

        "extreme_pixel_pct": percentage(
            extreme_pixels,
            finite_pixels
        ),

        "unique_transformed_values": len(
            patient_value_counter
        ),

        "minimum_value": float(
            min(patient_value_counter)
        ),

        "maximum_value": float(
            max(patient_value_counter)
        ),

        "special_value_counts_json": json.dumps(
            special_value_counts
        ),

        "top_values_json": json.dumps(
            [
                {
                    "value": float(value),
                    "count": int(count)
                }
                for value, count in top_values
            ]
        ),

        "radial_bin_counts_json": json.dumps(
            radial_total.tolist()
        ),

        "radial_extreme_counts_json": json.dumps(
            radial_extreme.tolist()
        ),

        "shape_counts_json": json.dumps(
            dict(shape_counts)
        ),

        "rescale_slopes": json.dumps(
            sorted(slope_values)
        ),

        "rescale_intercepts": json.dumps(
            sorted(intercept_values)
        ),

        "status": (
            "PASS"
            if not failed_slices
            else "PARTIAL"
        ),

    }

    return (
        summary,
        slice_records,
        radial_records,
        special_value_counts,
        top_values,
        failed_slices
    )


# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------

def create_group_radial_plot(radial_df):

    groups = [
        "FLAGGED_9",
        "REMAINING_71"
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for group in groups:

        subset = radial_df[
            radial_df["group"] == group
        ]

        grouped = subset.groupby(
            "radial_bin"
        ).agg({

            "extreme_pixel_count": "sum",

            "finite_pixel_count": "sum",

        }).reset_index()

        grouped["percentage"] = (
            grouped["extreme_pixel_count"]
            / grouped["finite_pixel_count"].replace(
                0,
                np.nan
            )
            * 100
        )

        x = (
            grouped["radial_bin"] + 0.5
        ) / RADIAL_BIN_COUNT

        ax.plot(
            x,
            grouped["percentage"],
            marker="o",
            label=group
        )

    ax.set_xlabel(
        "Normalized radial distance from image centre"
    )

    ax.set_ylabel(
        "Extreme pixels (%)"
    )

    ax.set_title(
        "Radial distribution of CT pixels below -1024"
    )

    ax.legend()

    ax.grid(
        True,
        alpha=0.3
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "script72A3_group_radial_distribution.png"
    )

    fig.savefig(
        output,
        dpi=180
    )

    plt.close(fig)

    return output


def create_patient_percentage_plot(patient_df):

    sorted_df = patient_df.sort_values(
        "extreme_pixel_pct",
        ascending=False
    )

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    x = np.arange(
        len(sorted_df)
    )

    ax.bar(
        x,
        sorted_df["extreme_pixel_pct"]
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        sorted_df["patient_id"],
        rotation=90,
        fontsize=7
    )

    ax.set_ylabel(
        "Extreme pixels (%)"
    )

    ax.set_title(
        "Patient-level CT extreme-value percentages"
    )

    ax.axhline(
        EXTREME_THRESHOLD * 0,
        linewidth=0.5
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "script72A3_patient_extreme_percentages.png"
    )

    fig.savefig(
        output,
        dpi=180
    )

    plt.close(fig)

    return output



def create_slice_distribution_plot(slice_df):

    valid = slice_df[
        slice_df["status"] == "PASS"
    ].copy()

    fig, ax = plt.subplots(figsize=(10, 6))

    groups = [
        "FLAGGED_9",
        "REMAINING_71"
    ]

    data = [
        valid.loc[
            valid["group"] == group,
            "extreme_pixel_pct"
        ].dropna().values
        for group in groups
    ]

    # Use set_xticks and set_xticklabels separately
    # for compatibility across Matplotlib versions.
    ax.boxplot(
        data,
        showfliers=False
    )

    ax.set_xticks(
        range(1, len(groups) + 1)
    )

    ax.set_xticklabels(groups)

    ax.set_ylabel(
        "Extreme pixels per slice (%)"
    )

    ax.set_title(
        "Slice-level extreme-value distribution"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "script72A3_slice_distribution.png"
    )

    fig.savefig(
        output,
        dpi=180
    )

    plt.close(fig)

    return output



# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("=" * 72)

    print(
        "SCRIPT 72A3 - TCIA RECONSTRUCTION-FIELD "
        "BACKGROUND CHARACTERIZATION"
    )

    print("=" * 72)

    if not MAPPING_PATH.exists():

        raise FileNotFoundError(
            MAPPING_PATH
        )

    if not SCRIPT72A1_PATH.exists():

        raise FileNotFoundError(
            SCRIPT72A1_PATH
        )

    mapping_df = pd.read_csv(
        MAPPING_PATH
    )

    previous_df = pd.read_csv(
        SCRIPT72A1_PATH
    )

    required_mapping_columns = {
        "patient_id",
        "ct_directory",
        "status"
    }

    missing = (
        required_mapping_columns
        - set(mapping_df.columns)
    )

    if missing:

        raise ValueError(
            f"Missing mapping columns: {sorted(missing)}"
        )

    mapping_df["patient_id"] = (
        mapping_df["patient_id"].astype(str)
    )

    if mapping_df["patient_id"].duplicated().any():

        raise ValueError(
            "Duplicate patient IDs in TCIA mapping"
        )

    mapping_df = mapping_df[
        mapping_df["patient_id"].isin(
            previous_df["patient_id"].astype(str)
        )
    ].copy()

    previous_tcia = previous_df[
        previous_df["cohort"] == "TCIA-Pancreas-CT"
    ].copy()

    expected_ids = set(
        previous_tcia["patient_id"].astype(str)
    )

    mapping_ids = set(
        mapping_df["patient_id"].astype(str)
    )

    if len(expected_ids) != 80:

        raise ValueError(
            f"Expected 80 TCIA cases; found {len(expected_ids)}"
        )

    if expected_ids != mapping_ids:

        raise ValueError(
            "Patient IDs differ between Script 72A1 and mapping"
        )

    if len(FLAGGED_PATIENTS) != 9:

        raise ValueError(
            "Expected exactly nine flagged patients"
        )

    if not FLAGGED_PATIENTS.issubset(expected_ids):

        raise ValueError(
            "One or more flagged IDs are absent from TCIA cohort"
        )

    print(
        "\nTCIA patients:",
        len(mapping_df)
    )

    print(
        "Flagged patients:",
        len(FLAGGED_PATIENTS)
    )

    print(
        "Remaining patients:",
        len(mapping_df) - len(FLAGGED_PATIENTS)
    )

    patient_records = []
    slice_records = []
    radial_records = []
    value_records = []
    error_records = []

    for index, row in enumerate(
        mapping_df.sort_values(
            "patient_id"
        ).itertuples(index=False),
        start=1
    ):

        patient_id = str(
            row.patient_id
        )

        ct_directory = Path(
            str(row.ct_directory)
        )

        print(
            f"\n[{index}/80] {patient_id}"
        )

        if str(row.status).upper() != "PASS":

            raise ValueError(
                f"Mapping audit is not PASS for {patient_id}"
            )

        try:

            (
                summary,
                slices,
                radial,
                special_values,
                top_values,
                errors
            ) = inspect_patient(
                patient_id,
                ct_directory
            )

            patient_records.append(
                summary
            )

            slice_records.extend(
                slices
            )

            radial_records.extend(
                radial
            )

            for value, count in top_values:

                value_records.append({

                    "patient_id": patient_id,

                    "group": summary["group"],

                    "pixel_value": float(value),

                    "pixel_count": int(count),

                })

            for error in errors:

                error_records.append({

                    "patient_id": patient_id,

                    "error": error.get("error", ""),

                    "ct_filename": error.get(
                        "ct_filename",
                        ""
                    ),

                    "sop_instance_uid": error.get(
                        "sop_instance_uid",
                        ""
                    ),

                })

            print(
                "  CT instances:",
                summary["ct_instances_found"]
            )

            print(
                "  Successful slices:",
                summary["successful_slices"]
            )

            print(
                "  Extreme percentage:",
                f"{summary['extreme_pixel_pct']:.6f}%"
            )

            print(
                "  Status:",
                summary["status"]
            )

        except Exception as exc:

            print(
                "  ERROR:",
                str(exc)
            )

            error_records.append({

                "patient_id": patient_id,

                "error": str(exc),

                "traceback": traceback.format_exc(),

            })

    patient_df = pd.DataFrame(
        patient_records
    )

    slice_df = pd.DataFrame(
        slice_records
    )

    radial_df = pd.DataFrame(
        radial_records
    )

    value_df = pd.DataFrame(
        value_records
    )

    error_df = pd.DataFrame(
        error_records
    )

    if patient_df.empty:

        raise RuntimeError(
            "No patient results were produced"
        )

    # Add patient group to slice and radial data.
    group_lookup = dict(
        zip(
            patient_df["patient_id"],
            patient_df["group"]
        )
    )

    slice_df["group"] = (
        slice_df["patient_id"].map(
            group_lookup
        )
    )

    radial_df["group"] = (
        radial_df["patient_id"].map(
            group_lookup
        )
    )

    # --------------------------------------------------------
    # Patient group summary
    # --------------------------------------------------------

    group_summary = (
        patient_df.groupby("group")
        .agg(

            patient_count=(
                "patient_id",
                "nunique"
            ),

            total_pixels=(
                "total_pixels",
                "sum"
            ),

            finite_pixels=(
                "finite_pixels",
                "sum"
            ),

            extreme_pixels=(
                "extreme_pixels",
                "sum"
            ),

            mean_patient_extreme_pct=(
                "extreme_pixel_pct",
                "mean"
            ),

            median_patient_extreme_pct=(
                "extreme_pixel_pct",
                "median"
            ),

            minimum_patient_extreme_pct=(
                "extreme_pixel_pct",
                "min"
            ),

            maximum_patient_extreme_pct=(
                "extreme_pixel_pct",
                "max"
            ),

        )
        .reset_index()
    )

    group_summary["pooled_extreme_pixel_pct"] = (
        group_summary["extreme_pixels"]
        / group_summary["finite_pixels"]
        * 100
    )

    # --------------------------------------------------------
    # Special exact-value totals
    # --------------------------------------------------------

    special_records = []

    for patient in patient_records:

        counts = json.loads(
            patient["special_value_counts_json"]
        )

        for value, count in counts.items():

            special_records.append({

                "patient_id": patient["patient_id"],

                "group": patient["group"],

                "pixel_value": float(value),

                "pixel_count": int(count),

            })

    special_df = pd.DataFrame(
        special_records
    )

    special_group_summary = (
        special_df.groupby(
            ["group", "pixel_value"]
        )["pixel_count"]
        .sum()
        .reset_index()
    )

    # --------------------------------------------------------
    # Output CSV files
    # --------------------------------------------------------

    outputs = {

        "patient_summary": (
            patient_df,
            "script72A3_patient_summary.csv"
        ),

        "slice_summary": (
            slice_df,
            "script72A3_slice_level_results.csv"
        ),

        "radial_distribution": (
            radial_df,
            "script72A3_radial_distribution.csv"
        ),

        "group_summary": (
            group_summary,
            "script72A3_group_comparison.csv"
        ),

        "top_pixel_values": (
            value_df,
            "script72A3_top_pixel_values.csv"
        ),

        "special_pixel_values": (
            special_df,
            "script72A3_special_value_counts.csv"
        ),

        "special_group_summary": (
            special_group_summary,
            "script72A3_special_value_group_summary.csv"
        ),

        "errors": (
            error_df,
            "script72A3_errors.csv"
        ),

    }

    for key, (dataframe, filename) in outputs.items():

        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    radial_plot = create_group_radial_plot(
        radial_df
    )

    patient_plot = create_patient_percentage_plot(
        patient_df
    )

    slice_plot = create_slice_distribution_plot(
        slice_df
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    checks = []

    def add_check(name, condition, detail):

        checks.append({

            "check": name,

            "status": (
                "PASS" if condition else "FAIL"
            ),

            "detail": detail,

        })

    add_check(
        "All 80 patients represented",
        patient_df["patient_id"].nunique() == 80,
        f"Unique patients={patient_df['patient_id'].nunique()}"
    )

    add_check(
        "Nine flagged patients represented",
        (
            patient_df[
                patient_df["group"] == "FLAGGED_9"
            ]["patient_id"].nunique() == 9
        ),
        "Expected nine flagged patients"
    )

    add_check(
        "Remaining 71 patients represented",
        (
            patient_df[
                patient_df["group"] == "REMAINING_71"
            ]["patient_id"].nunique() == 71
        ),
        "Expected 71 remaining patients"
    )

    add_check(
        "No duplicate patient summaries",
        not patient_df["patient_id"].duplicated().any(),
        "One summary row per patient"
    )

    add_check(
        "No invalid extreme percentages",
        patient_df["extreme_pixel_pct"].dropna().between(
            0, 100
        ).all(),
        "Percentages lie between 0 and 100"
    )

    add_check(
        "All patient processing complete",
        patient_df["status"].eq("PASS").all(),
        f"PASS={(patient_df['status'] == 'PASS').sum()}"
    )

    add_check(
        "No processing errors",
        len(error_df) == 0,
        f"Errors={len(error_df)}"
    )

    add_check(
        "Radial data available",
        len(radial_df) == 80 * RADIAL_BIN_COUNT,
        f"Radial rows={len(radial_df)}"
    )

    validation_df = pd.DataFrame(
        checks
    )

    validation_df.to_csv(
        OUTPUT_DIR / "script72A3_validation_checks.csv",
        index=False
    )

    # --------------------------------------------------------
    # JSON summary
    # --------------------------------------------------------

    json_summary = {

        "script": "72A3",

        "title": (
            "TCIA Reconstruction-Field Background "
            "Characterization"
        ),

        "patients_processed": int(
            len(patient_df)
        ),

        "flagged_patient_count": int(
            (
                patient_df["group"] == "FLAGGED_9"
            ).sum()
        ),

        "remaining_patient_count": int(
            (
                patient_df["group"] == "REMAINING_71"
            ).sum()
        ),

        "slice_records": int(
            len(slice_df)
        ),

        "radial_bins_per_patient": RADIAL_BIN_COUNT,

        "extreme_threshold": EXTREME_THRESHOLD,

        "special_values": SPECIAL_VALUES,

        "validation_passed": int(
            (
                validation_df["status"] == "PASS"
            ).sum()
        ),

        "validation_failed": int(
            (
                validation_df["status"] == "FAIL"
            ).sum()
        ),

        "errors": int(
            len(error_df)
        ),

        "source_images_modified": False,

        "source_masks_modified": False,

        "patients_excluded": 0,

        "interpretation_limitations": [

            "Radial distribution is relative to the image centre.",

            "Radial patterns do not independently prove padding.",

            "Values below -1024 are not automatically classified "
            "as invalid.",

            "DICOM rescale slope and intercept are applied.",

            "The audit does not establish pathology or HU provenance.",

            "The analysis is descriptive and does not select "
            "the final preprocessing window.",

        ],

    }

    with open(
        OUTPUT_DIR / "script72A3_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_summary,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Text report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR
        / "script72A3_audit_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SCRIPT 72A3 - TCIA RECONSTRUCTION-FIELD "
            "BACKGROUND CHARACTERIZATION\n"
        )

        file.write("=" * 72 + "\n\n")

        file.write(
            f"Patients processed: {len(patient_df)}\n"
        )

        file.write(
            f"Flagged patients: "
            f"{(patient_df['group'] == 'FLAGGED_9').sum()}\n"
        )

        file.write(
            f"Remaining patients: "
            f"{(patient_df['group'] == 'REMAINING_71').sum()}\n"
        )

        file.write(
            f"Slice records: {len(slice_df)}\n"
        )

        file.write(
            f"Errors: {len(error_df)}\n\n"
        )

        file.write("GROUP COMPARISON\n")
        file.write("-" * 72 + "\n")

        file.write(
            group_summary.to_string(index=False)
        )

        file.write("\n\nSPECIAL VALUE SUMMARY\n")
        file.write("-" * 72 + "\n")

        file.write(
            special_group_summary.to_string(index=False)
        )

        file.write("\n\nPATIENT SUMMARY\n")
        file.write("-" * 72 + "\n")

        file.write(
            patient_df[
                [
                    "patient_id",
                    "group",
                    "successful_slices",
                    "extreme_pixel_pct",
                    "minimum_value",
                    "maximum_value",
                    "status"
                ]
            ].to_string(index=False)
        )

        file.write("\n\nVALIDATION\n")
        file.write("-" * 72 + "\n")

        file.write(
            validation_df.to_string(index=False)
        )

        file.write("\n\nLIMITATIONS\n")

        file.write(
            "Radial position is measured relative to the "
            "image centre. This is descriptive and does not "
            "independently establish padding or invalid data.\n"
        )

        file.write(
            "DICOM rescale slope and intercept are applied. "
            "No global clipping or replacement is performed.\n"
        )

        file.write(
            "No source CT images or segmentation masks were modified.\n"
        )

    # --------------------------------------------------------
    # Final console summary
    # --------------------------------------------------------

    print("\n" + "=" * 72)

    print(
        "SCRIPT 72A3 COMPLETED"
    )

    print("=" * 72)

    print("\nGROUP COMPARISON")

    print(
        group_summary.to_string(index=False)
    )

    print("\nSPECIAL VALUE COUNTS")

    print(
        special_group_summary.to_string(index=False)
    )

    print("\nVALIDATION")

    print(
        validation_df.to_string(index=False)
    )

    print("\nOUTPUT DIRECTORY:")

    print(OUTPUT_DIR)

    print("\nKEY OUTPUT FILES:")

    for filename in [
        "script72A3_patient_summary.csv",
        "script72A3_slice_level_results.csv",
        "script72A3_radial_distribution.csv",
        "script72A3_group_comparison.csv",
        "script72A3_special_value_counts.csv",
        "script72A3_special_value_group_summary.csv",
        "script72A3_validation_checks.csv",
        "script72A3_summary.json",
        "script72A3_audit_report.txt",
    ]:

        print(
            OUTPUT_DIR / filename
        )

    print("\nPLOTS:")

    print(radial_plot)
    print(patient_plot)
    print(slice_plot)


if __name__ == "__main__":
    main()
