
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

BAG_DIR = ROOT / "results" / "model_development" / "step06_primary_cohort_v2" / "patient_bags"

OUT = ROOT / "results" / "model_development" / "step21_aam_mil" / "step21b_image_quality_audit"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
errors = []

for i, path in enumerate(sorted(BAG_DIR.glob("*.npz")), 1):
    print(f"[{i}/122] {path.name}")

    try:
        with np.load(path, allow_pickle=False) as d:
            images = np.asarray(d["images"], dtype=np.float32)
            indices = np.asarray(d["slice_indices"])
            patient = str(d["patient_id"].item())
            cohort = str(d["cohort"].item())
            label = int(d["label"].item())

        finite = np.isfinite(images)
        finite_values = images[finite]

        if finite_values.size == 0:
            raise ValueError("No finite image values")

        unique_sample = np.unique(
            finite_values[::max(1, finite_values.size // 100000)]
        )

        per_slice_std = images.reshape(images.shape[0], -1).std(axis=1)
        per_slice_mean = images.reshape(images.shape[0], -1).mean(axis=1)

        sorted_indices = np.sort(indices)
        index_differences = np.diff(indices)

        rows.append({
            "patient_id": patient,
            "cohort": cohort,
            "label": label,
            "file": path.name,
            "num_slices": int(images.shape[0]),
            "image_shape": str(images.shape),
            "dtype": str(images.dtype),
            "total_pixels": int(images.size),
            "nonfinite_pixels": int((~finite).sum()),
            "nonfinite_fraction": float((~finite).mean()),
            "min": float(finite_values.min()),
            "max": float(finite_values.max()),
            "mean": float(finite_values.mean()),
            "std": float(finite_values.std()),
            "p01": float(np.percentile(finite_values, 1)),
            "p05": float(np.percentile(finite_values, 5)),
            "p25": float(np.percentile(finite_values, 25)),
            "median": float(np.percentile(finite_values, 50)),
            "p75": float(np.percentile(finite_values, 75)),
            "p95": float(np.percentile(finite_values, 95)),
            "p99": float(np.percentile(finite_values, 99)),
            "sampled_unique_values": int(len(unique_sample)),
            "constant_slice_count": int((per_slice_std < 1e-8).sum()),
            "mean_slice_std": float(per_slice_std.mean()),
            "mean_slice_intensity": float(per_slice_mean.mean()),
            "slice_index_min": int(indices.min()),
            "slice_index_max": int(indices.max()),
            "duplicate_slice_indices": int(
                len(indices) - len(np.unique(indices))
            ),
            "indices_monotonic": bool(
                np.all(index_differences >= 0)
            ),
            "index_step_min": (
                int(index_differences.min())
                if len(index_differences) else None
            ),
            "index_step_max": (
                int(index_differences.max())
                if len(index_differences) else None
            )
        })

    except Exception as e:
        errors.append({"file": path.name, "error": str(e)})
        print(f"  ERROR: {e}")

df = pd.DataFrame(rows)

csv_path = OUT / "step21b_patient_image_statistics.csv"
json_path = OUT / "step21b_audit_summary.json"

df.to_csv(csv_path, index=False)

cohort_summary = {}

if not df.empty:
    for cohort, group in df.groupby("cohort"):
        cohort_summary[str(cohort)] = {
            "patients": int(len(group)),
            "labels": {
                str(k): int(v)
                for k, v in group["label"].value_counts().items()
            },
            "mean_pixels_per_patient": float(group["total_pixels"].mean()),
            "mean_intensity": float(group["mean"].mean()),
            "mean_std": float(group["std"].mean()),
            "mean_min": float(group["min"].mean()),
            "mean_max": float(group["max"].mean()),
            "mean_p01": float(group["p01"].mean()),
            "mean_p99": float(group["p99"].mean()),
            "mean_slice_count": float(group["num_slices"].mean()),
            "patients_with_nonfinite": int(
                (group["nonfinite_pixels"] > 0).sum()
            ),
            "patients_with_duplicate_indices": int(
                (group["duplicate_slice_indices"] > 0).sum()
            )
        }

summary = {
    "step": "21B",
    "status": "COMPLETED",
    "patients_inspected": int(len(df)),
    "failed_files": len(errors),
    "errors": errors,
    "cohort_summary": cohort_summary,
    "global_checks": {
        "all_images_finite": bool(
            not df.empty and (df["nonfinite_pixels"] == 0).all()
        ),
        "all_patients_have_slices": bool(
            not df.empty and (df["num_slices"] > 0).all()
        ),
        "duplicate_slice_index_patients": int(
            (df["duplicate_slice_indices"] > 0).sum()
        ),
        "non_monotonic_index_patients": int(
            (~df["indices_monotonic"]).sum()
        ),
        "constant_slice_patients": int(
            (df["constant_slice_count"] > 0).sum()
        ),
        "intensity_range_global": [
            float(df["min"].min()) if not df.empty else None,
            float(df["max"].max()) if not df.empty else None
        ]
    },
    "interpretation_warning": (
        "Intensity statistics alone cannot establish HU calibration, "
        "windowing, anatomical alignment, or absence of source confounding."
    )
}

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 65)
print("STEP 21B SUMMARY")
print("=" * 65)
print(f"Patients inspected: {len(df)}")
print(f"Failed files: {len(errors)}")
print("\nGLOBAL CHECKS")
print(json.dumps(summary["global_checks"], indent=4))
print("\nCOHORT SUMMARY")
print(json.dumps(cohort_summary, indent=4))
print("\nOUTPUTS")
print(csv_path)
print(json_path)
print("\nSTEP 21B COMPLETED")
