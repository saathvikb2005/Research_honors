
from pathlib import Path
import numpy as np
import json

ROOT = Path(__file__).resolve().parent

PRIMARY_DIR = (
    ROOT / "results" / "model_development"
    / "step06_primary_cohort_v2" / "patient_bags"
)

MSD_DIR = (
    ROOT / "results" / "model_development"
    / "step13a_msd_external_preparation"
)

print("=" * 75)
print("STEP 17E: ANATOMICAL INPUT FILE INSPECTION")
print("=" * 75)


def inspect_npz(path, cohort_name):

    print("\n" + "-" * 75)
    print("COHORT:", cohort_name)
    print("FILE:", path.name)

    try:
        with np.load(path, allow_pickle=False) as data:

            print("\nAvailable keys:")

            for key in data.files:

                array = data[key]

                print(
                    f"{key:25s} "
                    f"shape={array.shape} "
                    f"dtype={array.dtype}"
                )

                if array.size > 0 and array.dtype.kind in "fiub":
                    print(
                        " " * 27,
                        f"min={np.min(array):.5f}",
                        f"max={np.max(array):.5f}"
                    )

    except Exception as exc:

        print("ERROR:", repr(exc))


# ------------------------------------------------------------
# 1. PRIMARY COHORT
# ------------------------------------------------------------

print("\n========== PRIMARY COHORT ==========")

primary_files = sorted(PRIMARY_DIR.glob("*.npz"))

print("Total primary NPZ files:", len(primary_files))

for path in primary_files[:3]:

    inspect_npz(path, "PRIMARY")


# ------------------------------------------------------------
# 2. MSD EXTERNAL COHORT
# ------------------------------------------------------------

print("\n========== MSD EXTERNAL COHORT ==========")

msd_files = sorted(MSD_DIR.rglob("*.npz"))

print("Total MSD NPZ files:", len(msd_files))

for path in msd_files[:3]:

    inspect_npz(path, "MSD")


# ------------------------------------------------------------
# 3. SUMMARY
# ------------------------------------------------------------

summary = {

    "primary_npz_count": len(primary_files),

    "msd_npz_count": len(msd_files),

    "primary_samples_inspected": min(3, len(primary_files)),

    "msd_samples_inspected": min(3, len(msd_files)),

    "inspection_only": True,

    "original_files_modified": False

}

print("\n========== SUMMARY ==========")
print(json.dumps(summary, indent=4))

print("\nSTEP 17E INSPECTION COMPLETED")
