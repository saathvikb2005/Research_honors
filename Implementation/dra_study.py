"""Dual-Region Audit MIL (DRA-MIL). Keep final_study.py and harmonized_study.py alongside.

Run from the Implementation folder:
    python dra_study.py --build-only    # rebuild bags, then LOOK AT preview.png
    python dra_study.py                 # train and report (rerun to resume)

Rebuilds bags from the raw scans with one orientation for both sources, 1.5 mm
pixels and 2.5 mm slice spacing, then trains attention_mil (control) and dra_mil.
"""
import ast, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import (binary_dilation, binary_fill_holes, binary_opening, label,
                           zoom)
from sklearn.metrics import roc_auc_score

import final_study as fs
from harmonized_study import resample, slice_spacing

ROOT = Path(__file__).resolve().parent
PIXEL_MM, SIZE, MARGIN_MM = 1.5, 224, 10
NEW_BAGS = ROOT / "results/dra_bags_v3"
OUT = ROOT / "results/dra_study_v3"


# ---------------------------------------------------------------- data preparation
def loaders(root):
    """Reuse your step 06 loading functions without re-running that script."""
    tree = ast.parse((root / "06_prepare_primary_cohort.py").read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body
                 if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    ns = {}
    exec(compile(tree, "step06", "exec"), ns)
    cfg = json.loads((root / "results/preprocessing/script73_preprocessing_stage_closure/"
                      "preprocessing_configuration_v1.json").read_text(encoding="utf-8"))
    ns["LOWER"] = float(cfg["intensity"]["lower_bound"])
    ns["UPPER"] = float(cfg["intensity"]["upper_bound"])
    return ns


def first_ct(directory):
    for f in Path(directory).iterdir():
        if f.is_file():
            try:
                d = pydicom.dcmread(f, stop_before_pixels=True)
                if d.Modality == "CT":
                    return d
            except (pydicom.errors.InvalidDicomError, AttributeError):
                pass
    raise RuntimeError(f"No CT file in {directory}")


def seg_axes(path):
    s = pydicom.dcmread(path, stop_before_pixels=True)
    for seq in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        g = getattr(s, seq, None)
        if g and "PlaneOrientationSequence" in g[0]:
            o = g[0].PlaneOrientationSequence[0].ImageOrientationPatient
            return float(o[0]), float(o[4])
    raise RuntimeError(f"{path}: SEG has no orientation")


def body_only(ct):
    """Blank the scanner table, pads and air: keep the largest tissue region per slice."""
    out = np.zeros_like(ct)
    for z, img in enumerate(ct):
        lab, n = label(binary_opening(img > 0.05, iterations=3))
        if n:
            keep = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
            keep = binary_fill_holes(binary_dilation(keep, iterations=3))
            out[z] = img * keep
    return out


def load_oriented(row, ns):
    """Return ct, mask as [z, row, col]: rows go posterior, columns go to patient left."""
    if row["cohort"] == "CPTAC-PDA":
        import nibabel as nib
        ct, mask = ns["load_nifti"](row)            # RAS: rows anterior, columns right
        zooms = nib.as_closest_canonical(nib.load(row["ct_path"])).header.get_zooms()
        dx, dy = float(zooms[0]), float(zooms[1])
        ct, mask = ct[:, ::-1, ::-1], mask[:, ::-1, ::-1]
    else:
        ct, mask, _ = ns["load_tcia"](row)
        d = first_ct(row["dicom_directory"])
        o = [float(v) for v in d.ImageOrientationPatient]
        dy, dx = (float(v) for v in d.PixelSpacing)
        sx, sy = seg_axes(row["pancreas_mask_path"])
        if sx * o[0] < 0:                           # bring SEG onto the CT pixel grid
            mask = mask[:, :, ::-1]
        if sy * o[4] < 0:
            mask = mask[:, ::-1, :]
        if o[0] < 0:
            ct, mask = ct[:, :, ::-1], mask[:, :, ::-1]
        if o[4] < 0:
            ct, mask = ct[:, ::-1, :], mask[:, ::-1, :]
        # step 06 sorts slices along the image normal; make them run inferior to superior
        if o[0] * o[4] < 0:
            ct, mask = ct[::-1], mask[::-1]
    return body_only(ct), mask, dy, dx


def to_grid(img, dy, dx, order):
    z = zoom(img, (dy / PIXEL_MM, dx / PIXEL_MM), order=order, prefilter=False)
    out = np.zeros((SIZE, SIZE), np.float32)        # centre crop or pad
    h, w = min(z.shape[0], SIZE), min(z.shape[1], SIZE)
    y0, x0 = (z.shape[0] - h) // 2, (z.shape[1] - w) // 2
    out[(SIZE - h) // 2:(SIZE - h) // 2 + h, (SIZE - w) // 2:(SIZE - w) // 2 + w] = \
        z[y0:y0 + h, x0:x0 + w]
    return out


def build_bags(root, out):
    out.mkdir(parents=True, exist_ok=True)
    ns = loaders(root)
    cp = root / "results/cohort_phase/script43"
    man = pd.read_csv(cp / "integrated_cohort_manifest_v2.csv", dtype={"patient_id": str})
    man = man[man.cohort.isin(["CPTAC-PDA", "TCIA-Pancreas-CT"])]
    mapping = pd.read_csv(cp / "tcia_annotation_mapping_audit.csv", dtype={"patient_id": str})
    ns["mapping_lookup"] = {r["patient_id"]: r for _, r in mapping.iterrows()}
    iters = int(round(MARGIN_MM / PIXEL_MM))
    previews = {}
    for i, (_, row) in enumerate(man.iterrows(), 1):
        pid, path = row["patient_id"], out / f"{row['patient_id']}_bag.npz"
        if not path.exists() or previews.get(row["cohort"]) is None:
            ct, mask, dy, dx = load_oriented(row, ns)
            idx = ns["get_pancreas_slice_indices"](mask)
            stack = np.stack([np.stack([to_grid(ct[z], dy, dx, 1),
                                        to_grid(mask[z], dy, dx, 0)]) for z in idx])
            stack = resample(stack, idx, slice_spacing(row))
            stack[:, 1] = [binary_dilation(m > 0.5, iterations=iters) for m in stack[:, 1]]
            np.savez_compressed(path, images=stack)
            previews[row["cohort"]] = stack[len(stack) // 2]
            print(f"[{i}/{len(man)}] {pid}: {len(stack)} slices", flush=True)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(previews), figsize=(5 * len(previews), 5), squeeze=False)
    for a, (name, s) in zip(ax[0], previews.items()):
        a.imshow(s[0], cmap="gray"); a.contour(s[1], [0.5], colors="red")
        a.set_title(name); a.axis("off")
    plt.tight_layout(); plt.savefig(out / "preview.png", dpi=150); plt.close()
    print(f"\nCHECK {out / 'preview.png'}: spine at the BOTTOM in both, outline on the pancreas.")


# ---------------------------------------------------------------- model
class DRAMIL(fs.MIL):
    """Shared encoder; separate attention heads for pancreas and for everything else."""

    def __init__(self, kind, dim=128, chunk=8):
        super().__init__(kind, dim, chunk)
        if kind == "dra_mil":
            self.v2, self.u2, self.w2 = nn.Linear(dim, 64), nn.Linear(dim, 64), nn.Linear(64, 1)
            self.head_context = nn.Linear(dim, 2)

    def features(self, x, pos):
        parts = [checkpoint_or_call(self, x[i:i + self.chunk]) for i in range(0, len(x), self.chunk)]
        return self.norm(torch.cat(parts).float() + self.pos(pos[:, None]).float())

    @staticmethod
    def pool(h, v, u, w):
        a = torch.softmax(w(torch.tanh(v(h)) * torch.sigmoid(u(h)))[:, 0], 0)
        return (a[:, None] * h).sum(0), a

    def forward(self, x, pos):
        image, mask = x[:, :1], (x[:, 1:] > 0.5).to(x.dtype)
        if self.kind != "dra_mil":                   # control: whole slice
            z, a = self.pool(self.features(image, pos), self.v, self.u, self.w)
            return self.head(self.drop(z)).float(), a
        z, a = self.pool(self.features(image * mask, pos), self.v, self.u, self.w)
        c, _ = self.pool(self.features(image * (1 - mask), pos), self.v2, self.u2, self.w2)
        inside = self.head(self.drop(z)).float()
        context = self.head_context(self.drop(c)).float()
        return torch.stack([inside, context]), a


def checkpoint_or_call(model, c):
    if model.training:
        return torch.utils.checkpoint.checkpoint(model.encode, c, use_reentrant=False)
    return model.encode(c)


_loss, _unc, _predict = fs.loss_fn, fs.probs_and_unc, fs.predict


def loss_fn(kind, logits, y, weight, epoch):
    if logits.ndim == 2:
        return sum(_loss("attention_mil", l, y, weight, epoch) for l in logits)
    return _loss(kind, logits, y, weight, epoch)


def probs_and_unc(kind, logits):
    if logits.ndim != 2:
        return _unc(kind, logits)
    p, q = torch.softmax(logits[0], 0), torch.softmax(logits[1], 0)
    # audit score: trust the answer less when the surroundings alone are already decisive
    trust = float(p.max()) * (1 - abs(2 * float(q[1]) - 1))
    return p, 1 - trust


@torch.no_grad()
def predict(model, rows, bags, max_slices=None, mc=0):
    res = _predict(model, rows, bags, max_slices, mc)
    if model.kind == "dra_mil":
        context = []
        for r in rows.itertuples():
            x, pos = fs.load_bag(bags / f"{r.patient_id}_bag.npz", max_slices)
            with fs.amp():
                logits, _ = model(x, pos)
            context.append(float(torch.softmax(logits[1], 0)[1]))
        res["prob_context_only"] = context
    return res


def main():
    fs.MIL, fs.MODELS = DRAMIL, ["attention_mil", "dra_mil"]
    fs.loss_fn, fs.probs_and_unc, fs.predict = loss_fn, probs_and_unc, predict
    if "--smoke" in sys.argv:
        return fs.main()
    build_only = "--build-only" in sys.argv
    if build_only:
        sys.argv.remove("--build-only")
    build_bags(ROOT, NEW_BAGS)
    if build_only:
        return
    sys.argv += ["--bags", str(NEW_BAGS), "--out", str(OUT), "--max-train-slices", "48",
                 "--ecd-oof", str(OUT / "not_used.csv")]
    fs.main()
    d = pd.read_csv(OUT / "oof_dra_mil.csv")
    line = (f"\nContext-only branch (pancreas removed) AUC: "
            f"{roc_auc_score(d.label, d.prob_context_only):.3f}\n"
            "In table_selective.csv, dra_mil 'model_uncertainty' is the audit score.")
    with open(OUT / "RESULTS.md", "a") as f:
        f.write("\n" + line)
    print(line)


if __name__ == "__main__":
    main()
