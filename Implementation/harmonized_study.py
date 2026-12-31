"""Spacing-harmonized 2.5D MIL study. Needs final_study.py in the same folder.

1. Resamples every saved bag to the same physical slice spacing.
2. Trains attention_mil (control) and context_mil (new) on those bags.

    python harmonized_study.py
Rerun the same command to resume.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import final_study as fs

TARGET_MM = 2.5
ROOT = Path(__file__).resolve().parent
NEW_BAGS = ROOT / "results/harmonized_bags_2p5mm"
OUT = ROOT / "results/harmonized_study"


def slice_spacing(row):
    """Distance in mm between axial slices, read from the raw scan."""
    if isinstance(row.ct_path, str) and row.ct_path.strip():
        import nibabel as nib
        return float(nib.as_closest_canonical(nib.load(row.ct_path)).header.get_zooms()[2])
    import pydicom
    z = []
    for f in Path(row.dicom_directory).rglob("*"):
        if f.is_file():
            try:
                d = pydicom.dcmread(f, stop_before_pixels=True)
                if d.Modality == "CT":
                    z.append(float(d.ImagePositionPatient[2]))
            except (pydicom.errors.InvalidDicomError, AttributeError):
                pass
    z = np.unique(np.round(z, 3))
    if len(z) < 2:
        raise RuntimeError(f"{row.patient_id}: cannot read slice spacing")
    return float(np.median(np.diff(z)))


def resample(images, indices, dz, target=TARGET_MM):
    z = indices.astype(float) * dz
    new = np.arange(z[0], z[-1] + 1e-6, target)
    hi = np.clip(np.searchsorted(z, new, side="right"), 1, len(z) - 1) if len(z) > 1 else np.zeros(len(new), int)
    lo = np.maximum(hi - 1, 0)
    w = np.clip((new - z[lo]) / np.maximum(z[hi] - z[lo], 1e-6), 0, 1)[:, None, None, None]
    return (images[lo] * (1 - w) + images[hi] * w).astype(np.float32)


def harmonize(folds_csv, bags, new_bags):
    new_bags.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(folds_csv, dtype={"patient_id": str})
    rows = f[f.role.str.strip().str.lower() == "test"]
    log = []
    for r in rows.itertuples():
        with np.load(bags / f"{r.patient_id}_bag.npz") as d:
            x, idx = d["images"], d["slice_indices"]
        dz = slice_spacing(r)
        y = resample(x, idx, dz)
        np.savez_compressed(new_bags / f"{r.patient_id}_bag.npz", images=y)
        log.append(dict(cohort=r.cohort, spacing_mm=dz, slices_before=len(x), slices_after=len(y)))
    log = pd.DataFrame(log)
    print("\nMean per cohort (check this before trusting results):")
    print(log.groupby("cohort").mean().round(2).to_string(), "\n")


class ContextMIL(fs.MIL):
    """Each slice is seen with its two neighbours; attention and max pooling are combined."""

    def __init__(self, kind, dim=128, chunk=8):
        super().__init__(kind, dim, chunk)
        self.encoder[0] = fs.block(3, 16)
        self.head = nn.Linear(2 * dim, 2)

    def forward(self, x, pos):
        x = torch.cat([torch.cat([x[:1], x[:-1]]), x, torch.cat([x[1:], x[-1:]])], 1)
        parts = []
        for i in range(0, len(x), self.chunk):
            c = x[i:i + self.chunk]
            parts.append(checkpoint(self.encode, c, use_reentrant=False)
                         if self.training else self.encode(c))
        h = self.norm(torch.cat(parts).float() + self.pos(pos[:, None]).float())
        a = torch.softmax(self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h)))[:, 0], 0)
        z = torch.cat([(a[:, None] * h).sum(0), h.amax(0)])
        return self.head(self.drop(z)).float(), a


Original = fs.MIL


def build(kind, *a, **k):
    return (ContextMIL if kind == "context_mil" else Original)(kind, *a, **k)


def main():
    fs.MIL = build
    fs.MODELS = ["attention_mil", "context_mil"]
    smoke = "--smoke" in sys.argv
    if not smoke:
        harmonize(fs.FOLDS, fs.BAGS, NEW_BAGS)
        # 64 keeps neighbouring slices adjacent for almost every patient
        sys.argv += ["--bags", str(NEW_BAGS), "--out", str(OUT), "--max-train-slices", "64",
                     "--ecd-oof", str(OUT / "not_used.csv")]
    fs.main()


if __name__ == "__main__":
    main()
