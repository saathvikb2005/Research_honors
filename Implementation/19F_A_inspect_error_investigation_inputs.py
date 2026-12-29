from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(r"D:\RESEARCH HONORS\Implementation")

FILES = {
    "Model 1 OOF": (
        ROOT / "results/model_development/step10_oof_audit"
        / "all_122_oof_predictions.csv"
    ),
    "Model 2 OOF": (
        ROOT / "results/model_development/step19d_model2_training"
        / "all_122_oof_predictions.csv"
    ),
    "Model 2 patient index": (
        ROOT / "results/model_development/step19c_model2_dataset_index"
        / "model2_patient_dataset_index.csv"
    ),
    "Model 2 fold index": (
        ROOT / "results/model_development/step19c_model2_dataset_index"
        / "model2_five_fold_dataset_index.csv"
    ),
    "Step 19E patient comparison": (
        ROOT / "results/model_development/step19e_model2_oof_audit"
        / "patient_level_model_comparison.csv"
    ),
}

print("=" * 75)
print("STEP 19F-A — INPUT SCHEMA INSPECTION")
print("=" * 75)

for name, path in FILES.items():

    print("\n" + "=" * 75)
    print(name)
    print("Path:", path)

    if not path.exists():
        print("STATUS: FILE NOT FOUND")
        continue

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

    if "status" in df.columns:
        print("\nStatus counts:")
        print(df["status"].value_counts(dropna=False).to_string())

print("\n" + "=" * 75)
print("ANATOMICAL BAG INSPECTION")
print("=" * 75)

index_path = FILES["Model 2 patient index"]

if index_path.exists():

    index = pd.read_csv(index_path)

    valid = index[
        index["status"].astype(str).str.contains(
            "PASS", case=False, na=False
        )
    ]

    if len(valid):

        row = valid.iloc[0]
        bag_path = Path(row["bag_path"])

        print("Patient:", row["patient_id"])
        print("Bag path:", bag_path)

        if bag_path.exists():

            with np.load(bag_path) as data:

                print("NPZ keys:", list(data.files))

                for key in data.files:

                    arr = data[key]

                    print(
                        key,
                        "| shape:", arr.shape,
                        "| dtype:", arr.dtype
                    )

                images = data["images"]

                if images.ndim == 4 and images.shape[1] == 2:

                    ct = images[:, 0]
                    mask = images[:, 1]

                    print("\nCT channel:")
                    print("Min:", float(ct.min()))
                    print("Max:", float(ct.max()))

                    print("\nPancreas mask channel:")
                    print("Unique values:", np.unique(mask))
                    print(
                        "Mean mask coverage:",
                        float(mask.mean())
                    )
                    print(
                        "Mean mask area per slice:",
                        float(mask.sum(axis=(1, 2)).mean())
                    )

                else:
                    print("WARNING: Unexpected anatomical bag shape.")

        else:
            print("ERROR: Bag path does not exist.")

print("\nSTEP 19F-A INSPECTION COMPLETE")