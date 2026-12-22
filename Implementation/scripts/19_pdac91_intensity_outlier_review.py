
from pathlib import Path
import pandas as pd

CSV = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\ct_intensity_audit\pdac91_intensity_distribution_audit.csv"
)

df = pd.read_csv(CSV)

columns = [
    "case_id",
    "source",
    "pct_below_minus_1024",
    "pct_below_minus_1500",
    "pct_below_minus_2000",
    "body_pct_below_minus_1024",
    "whole_min",
    "whole_p01",
    "body_median",
    "pancreas_median",
    "tumor_median",
]

print("\n========== TOP 15 LOW-INTENSITY CASES ==========")

print(
    df.sort_values(
        "pct_below_minus_1500",
        ascending=False
    )[columns].head(15).to_string(index=False)
)

print("\n========== TOP 10 EXTREME MINIMUM VALUES ==========")

print(
    df.sort_values(
        "whole_min",
        ascending=True
    )[columns].head(10).to_string(index=False)
)

print("\n========== SOURCE-SPECIFIC CASE COUNTS ==========")

for source, group in df.groupby("source"):
    print(f"\n{source}: {len(group)} cases")
    print(
        "Cases with >1% voxels below -1500:",
        int((group["pct_below_minus_1500"] > 1).sum())
    )
    print(
        "Cases with >5% voxels below -1500:",
        int((group["pct_below_minus_1500"] > 5).sum())
    )

print("\n========== REVIEW COMPLETE ==========")
