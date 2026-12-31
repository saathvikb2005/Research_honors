"""High-resolution pancreas-ROI model with a pretrained encoder.

Keep next to final_study.py, harmonized_study.py and dra_study.py.
    python roi_study.py --build-only   # then check results/roi_bags_v3/preview.png
    python roi_study.py                # train and report (rerun to resume)

Compared with dra_study: 1 mm pixels, a crop centred on the pancreas,
soft-tissue window, everything outside the pancreas + 10 mm set to zero,
2.5D input and an ImageNet-pretrained ResNet-18.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import binary_dilation, zoom

import dra_study as dra
import final_study as fs
from harmonized_study import resample, slice_spacing

ROOT = Path(__file__).resolve().parent
NEW_BAGS = ROOT / "results/roi_bags_v3"
OUT = ROOT / "results/roi_study_v3"
SIZE, PIXEL_MM, MARGIN_MM = 160, 1.0, 10
PRETRAINED = True


# ---------------------------------------------------------------- data
def crop(img, cy, cx):
    pad = np.pad(img, SIZE)                       # zero padding keeps the crop in bounds
    y, x = int(round(cy)) + SIZE // 2, int(round(cx)) + SIZE // 2
    return pad[y:y + SIZE, x:x + SIZE]


def build_bags(root, out):
    out.mkdir(parents=True, exist_ok=True)
    ns = dra.loaders(root)
    cfg = json.loads((root / "results/preprocessing/script73_preprocessing_stage_closure/"
                      "preprocessing_configuration_v1.json").read_text(encoding="utf-8"))
    lo, hi = cfg["intensity"]["lower_bound"], cfg["intensity"]["upper_bound"]
    cp = root / "results/cohort_phase/script43"
    man = pd.read_csv(cp / "integrated_cohort_manifest_v2.csv", dtype={"patient_id": str})
    man = man[man.cohort.isin(["CPTAC-PDA", "TCIA-Pancreas-CT"])]
    mapping = pd.read_csv(cp / "tcia_annotation_mapping_audit.csv", dtype={"patient_id": str})
    ns["mapping_lookup"] = {r["patient_id"]: r for _, r in mapping.iterrows()}
    previews = {}
    for i, (_, row) in enumerate(man.iterrows(), 1):
        pid, path = row["patient_id"], out / f"{row['patient_id']}_bag.npz"
        if path.exists() and row["cohort"] in previews:
            continue
        ct, mask, dy, dx = dra.load_oriented(row, ns)
        idx = ns["get_pancreas_slice_indices"](mask)
        s = (dy / PIXEL_MM, dx / PIXEL_MM)
        img = [zoom(np.clip((ct[z] * (hi - lo) + lo + 100) / 340, 0, 1), s, order=1,
                    prefilter=False) for z in idx]
        msk = [zoom(mask[z], s, order=0, prefilter=False) > 0 for z in idx]
        cy, cx = np.argwhere(np.stack(msk))[:, 1:].mean(0)
        stack = np.stack([np.stack([crop(a, cy, cx), crop(m.astype(np.float32), cy, cx)])
                          for a, m in zip(img, msk)]).astype(np.float32)
        stack = resample(stack, idx, slice_spacing(row))
        keep = np.stack([binary_dilation(m > 0.5, iterations=int(MARGIN_MM / PIXEL_MM))
                         for m in stack[:, 1]])
        stack = (stack[:, :1] * keep[:, None]).astype(np.float32)
        np.savez_compressed(path, images=stack)
        previews[row["cohort"]] = stack[len(stack) // 2, 0]
        print(f"[{i}/{len(man)}] {pid}: {len(stack)} slices", flush=True)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(previews), figsize=(5 * len(previews), 5), squeeze=False)
    for a, (name, img) in zip(ax[0], previews.items()):
        a.imshow(img, cmap="gray"); a.set_title(name); a.axis("off")
    plt.tight_layout(); plt.savefig(out / "preview.png", dpi=150); plt.close()
    print(f"\nCHECK {out / 'preview.png'}: similar scale and orientation in both cohorts.")


# ---------------------------------------------------------------- model
class ROIMIL(fs.MIL):
    def __init__(self, kind, dim=128, chunk=8):
        super().__init__(kind, dim, chunk)
        from torchvision.models import ResNet18_Weights, resnet18
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if PRETRAINED else None)
        self.encoder = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1,
                                     r.layer2, r.layer3, r.layer4, nn.Conv2d(512, dim, 1))
        for m in self.encoder[:5]:                # freeze the generic early layers
            m.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def train(self, mode=True):
        super().train(mode)
        for m in self.encoder.modules():          # keep pretrained BatchNorm statistics
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x, pos):
        x = torch.cat([torch.cat([x[:1], x[:-1]]), x, torch.cat([x[1:], x[-1:]])], 1)
        return super().forward((x - self.mean) / self.std, pos)


def main():
    global PRETRAINED
    fs.MIL, fs.MODELS = ROIMIL, ["attention_mil"]
    if "--smoke" in sys.argv:
        PRETRAINED = False
        return fs.main()
    build_only = "--build-only" in sys.argv
    if build_only:
        sys.argv.remove("--build-only")
    build_bags(ROOT, NEW_BAGS)
    if build_only:
        return
    sys.argv += ["--bags", str(NEW_BAGS), "--out", str(OUT), "--max-train-slices", "32",
                 "--lr", "5e-5", "--ecd-oof", str(OUT / "not_used.csv")]
    fs.main()


if __name__ == "__main__":
    main()
