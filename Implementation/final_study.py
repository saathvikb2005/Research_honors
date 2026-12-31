"""Final study: train, evaluate and report in one run. Built for a 2 GB GPU.

Put this file in the Implementation folder.
    python final_study.py --smoke     # quick self-test on fake data, do this first
    python final_study.py             # full run; rerun the same command to resume

Test folds are never used for early stopping, temperature or threshold.
"""
import argparse, json, math, platform, random, tempfile, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent
BAGS = ROOT / "results/model_development/step06_primary_cohort_v2/patient_bags"
FOLDS = ROOT / "results/cohort_phase/script53_corrected/primary_5fold_assignments_preserved.csv"
ECD_OOF = ROOT / ("results/model_development/step20k_r_corrected_ecd_mil_v2_retraining/"
                  "ecd_mil_v2_oof_predictions.csv")
OUT = ROOT / "results/final_study"
MODELS = ["mean_mil", "attention_mil", "evidential_mil"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------------------------------------------------------------- model
def block(i, o):
    # GroupNorm: batches here are slices of ONE patient, so BatchNorm statistics are unreliable
    return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.GroupNorm(8, o), nn.SiLU())


class MIL(nn.Module):
    def __init__(self, kind, dim=128, chunk=8):
        super().__init__()
        self.kind, self.chunk = kind, chunk
        self.encoder = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, dim))
        self.pos = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, dim))
        self.norm = nn.LayerNorm(dim)
        self.v, self.u, self.w = nn.Linear(dim, 64), nn.Linear(dim, 64), nn.Linear(64, 1)
        self.drop, self.head = nn.Dropout(0.25), nn.Linear(dim, 2)

    def encode(self, x):
        f = self.encoder(x).flatten(2)              # [n, dim, positions]
        return 0.5 * (f.mean(2) + f.amax(2))        # max part keeps small focal signal

    def forward(self, x, pos):
        parts = []
        for i in range(0, len(x), self.chunk):
            c = x[i:i + self.chunk]
            parts.append(checkpoint(self.encode, c, use_reentrant=False)
                         if self.training else self.encode(c))
        h = self.norm(torch.cat(parts).float() + self.pos(pos[:, None]).float())
        if self.kind == "mean_mil":
            a = torch.full((len(h),), 1 / len(h), device=h.device)
        else:
            a = torch.softmax(self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h)))[:, 0], 0)
        return self.head(self.drop((a[:, None] * h).sum(0))).float(), a


def probs_and_unc(kind, logits):
    if kind == "evidential_mil":                     # Dirichlet evidence
        alpha = F.softplus(logits) + 1
        p = alpha / alpha.sum()
        return p, float(2 / alpha.sum())
    p = torch.softmax(logits, 0)
    return p, float(-(p * p.clamp_min(1e-8).log()).sum() / math.log(2))


def loss_fn(kind, logits, y, weight, epoch):
    if kind != "evidential_mil":
        return F.cross_entropy(logits[None], torch.tensor([y], device=logits.device),
                               weight=weight, reduction="sum")
    alpha = F.softplus(logits) + 1
    t = F.one_hot(torch.tensor(y, device=logits.device), 2).float()
    nll = (t * (alpha.sum().log() - alpha.log())).sum()
    a = t + (1 - t) * alpha                          # evidence for the wrong class only
    s = a.sum()
    kl = (torch.lgamma(s) - torch.lgamma(a).sum()
          + ((a - 1) * (torch.digamma(a) - torch.digamma(s))).sum())
    return weight[y] * (nll + min(1.0, epoch / 10) * 0.1 * kl)


# ---------------------------------------------------------------- data
def load_bag(path, max_slices=None, train=False):
    with np.load(path, allow_pickle=False) as d:
        x = d["images"]
    n = len(x)
    idx = np.arange(n)
    if max_slices and n > max_slices:
        if train:                                    # one random slice per equal segment
            e = np.linspace(0, n, max_slices + 1).astype(int)
            idx = np.array([np.random.randint(a, b) for a, b in zip(e[:-1], e[1:])])
        else:
            idx = np.linspace(0, n - 1, max_slices).round().astype(int)
    pos = torch.tensor(idx / max(n - 1, 1), dtype=torch.float32)
    x = torch.from_numpy(x[idx].astype(np.float32))
    if train:                                        # mild shift and intensity jitter
        dy, dx = np.random.randint(-12, 13, 2)
        x = torch.roll(x, (int(dy), int(dx)), (2, 3))
        x = (x * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05)).clamp(0, 1)
    return x.to(DEVICE), pos.to(DEVICE)


def amp():
    return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda")


@torch.no_grad()
def predict(model, rows, bags, max_slices=None, mc=0):
    out = []
    for r in rows.itertuples():
        model.eval()
        x, pos = load_bag(bags / f"{r.patient_id}_bag.npz", max_slices)
        with amp():
            logits, att = model(x, pos)
        p, unc = probs_and_unc(model.kind, logits)
        rec = dict(patient_id=r.patient_id, label=int(r.label), slices=len(x),
                   logit=float(p[1].clamp(1e-6, 1 - 1e-6).logit()),
                   prob=float(p[1]), uncertainty=unc,
                   top_slice=int(att.argmax()))
        if mc:                                       # dropout only sits before the head
            model.drop.train()
            h = []
            hook = model.drop.register_forward_pre_hook(lambda m, i: h.append(i[0]))
            with amp():
                model(x, pos)
            hook.remove()
            s = [float(probs_and_unc(model.kind, model.head(model.drop(h[0])).float())[0][1])
                 for _ in range(mc)]
            rec["mc_std"] = float(np.std(s))
        out.append(rec)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- training
def train_fold(kind, fold, train, val, test, bags, out, args):
    d = out / kind / f"fold_{fold}"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "done").exists():
        print(f"[{kind} fold {fold}] already complete, skipping")
        return
    seed_all(args.seed + fold)
    model = MIL(kind, chunk=args.chunk).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    counts = train.label.value_counts()
    weight = torch.tensor([len(train) / (2 * counts[c]) for c in (0, 1)],
                          dtype=torch.float32, device=DEVICE)
    start, best, bad, hist = 1, float("inf"), 0, []
    if (d / "last.pt").exists():
        s = torch.load(d / "last.pt", map_location=DEVICE, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sch.load_state_dict(s["sch"]); scaler.load_state_dict(s["scaler"])
        start, best, bad, hist = s["epoch"] + 1, s["best"], s["bad"], s["hist"]

    for epoch in range(start, args.epochs + 1):
        if bad >= args.patience:
            break
        seed_all(args.seed * 1000 + fold * 100 + epoch)
        t0 = time.time()
        model.train()
        opt.zero_grad()
        total = 0.0
        order = train.sample(frac=1).reset_index(drop=True)
        for i, r in enumerate(order.itertuples(), 1):
            x, pos = load_bag(bags / f"{r.patient_id}_bag.npz", args.max_train_slices, True)
            with amp():
                logits, _ = model(x, pos)
            loss = loss_fn(kind, logits, int(r.label), weight, epoch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: {kind} fold {fold} {r.patient_id}")
            scaler.scale(loss / 4).backward()        # accumulate 4 patients
            total += loss.item()
            if i % 4 == 0 or i == len(order):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad()
        v = predict(model, val, bags)
        w = np.where(v.label == 1, float(weight[1]), float(weight[0]))
        vloss = log_loss(v.label, v.prob, sample_weight=w, labels=[0, 1])
        sch.step(vloss)
        hist.append(dict(epoch=epoch, train_loss=total / len(order), val_loss=vloss))
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            torch.save(model.state_dict(), d / "best.pt")
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, best=best, bad=bad, hist=hist),
                   d / "last.tmp")
        (d / "last.tmp").replace(d / "last.pt")
        print(f"[{kind} fold {fold}] epoch {epoch}: train {total/len(order):.4f} "
              f"val {vloss:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)

    model.load_state_dict(torch.load(d / "best.pt", map_location=DEVICE, weights_only=True))
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)

    # temperature and threshold come from validation patients only
    v = predict(model, val, bags)
    T = math.exp(minimize_scalar(
        lambda t: log_loss(v.label, 1 / (1 + np.exp(-v.logit / math.exp(t))), labels=[0, 1]),
        bounds=(-2, 2), method="bounded").x)
    pv = 1 / (1 + np.exp(-v.logit / T))
    fpr, tpr, thr = roc_curve(v.label, pv)
    threshold = float(np.clip(thr[1:][np.argmax((tpr - fpr)[1:])], 0.01, 0.99))

    res = predict(model, test, bags, mc=30)
    res["prob_cal"] = 1 / (1 + np.exp(-res.logit / T))
    res["threshold"], res["temperature"], res["fold"] = threshold, T, fold
    res["prob_fixed32"] = predict(model, test, bags, max_slices=32).prob
    res.to_csv(d / "test.csv", index=False)
    if args.external:
        ids = [p.name[:-len("_bag.npz")] for p in sorted(args.external.glob("*_bag.npz"))]
        if not ids:
            raise FileNotFoundError(f"No *_bag.npz in {args.external}")
        ext = pd.DataFrame(dict(patient_id=ids, label=1))     # positive-only cohort
        e = predict(model, ext, args.external)
        e["detected"] = (1 / (1 + np.exp(-e.logit / T))) >= threshold
        e.to_csv(d / "external.csv", index=False)
    (d / "done").touch()


# ---------------------------------------------------------------- analysis
def ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean()
               for i in range(bins) if (b == i).any())


def metrics(y, p, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                accuracy=(tp + tn) / len(y), balanced_accuracy=(sens + spec) / 2,
                sensitivity=sens, specificity=spec,
                f1=2 * tp / max(2 * tp + fp + fn, 1),
                brier=brier_score_loss(y, p), ece=ece(y, p), tp=tp, fp=fp, tn=tn, fn=fn)


def boot(y, fn, n=2000):
    rng = np.random.default_rng(0)
    vals = []
    while len(vals) < n:
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(fn(i))
    return np.percentile(vals, [2.5, 97.5])


def risk_coverage(y, pred, confidence):
    err = (pred != y)[np.argsort(-confidence, kind="stable")]
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    return np.arange(1, len(err) + 1) / len(err), risk


def confound_probe(test, bags):
    feats = {"corners": [], "slice_count": [], "global_intensity": []}
    for pid in test.patient_id:
        with np.load(bags / f"{pid}_bag.npz") as d:
            x = d["images"][:, 0].astype(np.float32)
        c = np.concatenate([x[:, :24, :24], x[:, :24, -24:], x[:, -24:, :24], x[:, -24:, -24:]], 2)
        feats["corners"].append([c.mean(), c.std(), (c <= .001).mean(), (c >= .999).mean()])
        feats["slice_count"].append([len(x)])
        feats["global_intensity"].append([x.mean(), x.std(), (x <= .001).mean(),
                                          *np.percentile(x, [25, 50, 75])])
    y, fold, out = test.label.to_numpy(), test.fold.to_numpy(), {}
    for name, X in feats.items():
        X, p = np.array(X), np.zeros(len(y))
        for k in np.unique(fold):
            m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
            m.fit(X[fold != k], y[fold != k])
            p[fold == k] = m.predict_proba(X[fold == k])[:, 1]
        out["probe_" + name] = p
    return out


def report(test, bags, out, args):
    test = test.sort_values("patient_id").reset_index(drop=True)
    y = test.label.to_numpy()
    preds, extra = {}, {}
    for kind in args.models:
        df = pd.concat(pd.read_csv(out / kind / f"fold_{k}" / "test.csv",
                                   dtype={"patient_id": str}) for k in sorted(test.fold.unique()))
        df = df.set_index("patient_id").loc[test.patient_id].reset_index()
        df.to_csv(out / f"oof_{kind}.csv", index=False)
        preds[kind] = (df.prob_cal.to_numpy(), (df.prob_cal >= df.threshold).astype(int).to_numpy())
        extra[kind] = df
    if args.ecd_oof.exists():
        e = pd.read_csv(args.ecd_oof, dtype={"patient_id": str}).set_index("patient_id")
        e = e.loc[test.patient_id]
        if not np.array_equal(e.label.to_numpy(), y):
            raise RuntimeError("ECD-MIL labels do not match the fold file")
        p = e.probability_positive.to_numpy()
        preds["ecd_mil_v2"] = (p, (p >= 0.5).astype(int))
    else:
        print("WARNING: ECD-MIL v2 predictions not found; it is left out of the tables")
    for name, p in confound_probe(test, bags).items():
        preds[name] = (p, (p >= 0.5).astype(int))

    rows, sel = [], []
    for name, (p, hard) in preds.items():
        m = metrics(y, p, hard)
        lo, hi = boot(y, lambda i: roc_auc_score(y[i], p[i]))
        m.update(model=name, auc_ci_low=lo, auc_ci_high=hi,
                 sensitivity_at_0p5=((p >= .5) & (y == 1)).sum() / y.sum())
        if name in extra:
            d = extra[name]
            m["auc_uncalibrated"] = roc_auc_score(y, d.prob)
            m["brier_uncalibrated"] = brier_score_loss(y, d.prob)
            m["auc_32_slices"] = roc_auc_score(y, d.prob_fixed32)
            m["auc_fold_mean"] = np.mean([roc_auc_score(g.label, g.prob) for _, g in d.groupby("fold")])
        rows.append(m)
        if not name.startswith("probe_"):
            scores = {"confidence": np.where(hard == 1, p, 1 - p)}
            if name in extra:
                scores["model_uncertainty"] = -extra[name].uncertainty.to_numpy()
                scores["mc_dropout"] = -extra[name].mc_std.to_numpy()
            for s, c in scores.items():
                cov, risk = risk_coverage(y, hard, c)
                sel.append(dict(model=name, score=s, aurc=risk.mean(),
                                **{f"error_at_{int(q*100)}pct": risk[int(math.ceil(q*len(y)))-1]
                                   for q in (.5, .7, .8, .9, 1.0)}))
    table = pd.DataFrame(rows).set_index("model").reset_index()
    table.to_csv(out / "table_metrics.csv", index=False)
    pd.DataFrame(sel).to_csv(out / "table_selective.csv", index=False)

    names = [n for n in preds if not n.startswith("probe_")]
    comp = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (pa, ha), (pb, hb) = preds[a], preds[b]
            lo, hi = boot(y, lambda j: roc_auc_score(y[j], pa[j]) - roc_auc_score(y[j], pb[j]))
            x, z = int(((ha == y) & (hb != y)).sum()), int(((ha != y) & (hb == y)).sum())
            comp.append(dict(a=a, b=b, auc_diff=roc_auc_score(y, pa) - roc_auc_score(y, pb),
                             ci_low=lo, ci_high=hi,
                             mcnemar_p=binomtest(x, x + z).pvalue if x + z else 1.0))
    comp = pd.DataFrame(comp)
    if len(comp):                                    # Holm correction
        order = comp.mcnemar_p.sort_values().index
        adj = np.maximum.accumulate(comp.mcnemar_p[order].to_numpy() * np.arange(len(comp), 0, -1))
        comp.loc[order, "mcnemar_p_holm"] = np.minimum(adj, 1)
    comp.to_csv(out / "table_comparisons.csv", index=False)

    for fname, title in [("fig_roc", "ROC"), ("fig_pr", "Precision-recall"),
                         ("fig_calibration", "Calibration"), ("fig_risk_coverage", "Risk-coverage")]:
        plt.figure(figsize=(6, 5))
        for n in names:
            p, hard = preds[n]
            if title == "ROC":
                f, t, _ = roc_curve(y, p); plt.plot(f, t, label=n)
            elif title == "Precision-recall":
                pr, rc, _ = precision_recall_curve(y, p); plt.plot(rc, pr, label=n)
            elif title == "Calibration":
                b = np.minimum((p * 5).astype(int), 4)
                pts = [(p[b == k].mean(), y[b == k].mean()) for k in range(5) if (b == k).any()]
                plt.plot(*zip(*pts), "o-", label=n)
            else:
                plt.plot(*risk_coverage(y, hard, np.where(hard == 1, p, 1 - p)), label=n)
        if title in ("ROC", "Calibration"):
            plt.plot([0, 1], [0, 1], "k--", lw=.8)
        labels = {"ROC": ("False positive rate", "True positive rate"),
                  "Precision-recall": ("Recall", "Precision"),
                  "Calibration": ("Predicted probability", "Observed frequency"),
                  "Risk-coverage": ("Coverage", "Error rate")}[title]
        plt.xlabel(labels[0]); plt.ylabel(labels[1]); plt.title(title); plt.legend()
        plt.tight_layout(); plt.savefig(out / f"{fname}.png", dpi=300); plt.close()

    ext_lines = []
    if args.external:
        for kind in args.models:
            e = pd.concat(pd.read_csv(out / kind / f"fold_{k}" / "external.csv")
                          for k in sorted(test.fold.unique()))
            g = e.groupby("patient_id")[["prob", "uncertainty", "detected"]].mean()
            g.to_csv(out / f"external_{kind}.csv")
            ext_lines.append(f"- {kind}: mean sensitivity across fold models "
                             f"{g.detected.mean():.3f} on {len(g)} positive-only cases")

    env = dict(python=platform.python_version(), torch=torch.__version__,
               device=torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
               args={k: str(v) for k, v in vars(args).items()})
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    cols = ["model", "auc", "auc_ci_low", "auc_ci_high", "sensitivity", "specificity",
            "balanced_accuracy", "f1", "brier", "ece"]
    lines = ["# Results", "", f"{len(y)} patients, {int(y.sum())} positive.", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table[cols].itertuples(index=False):
        lines.append("| " + " | ".join(v if isinstance(v, str) else f"{v:.3f}" for v in r) + " |")
    lines += ["", "Caveats to state in the paper:",
              "- Label and data source are fully confounded. Compare each model with the probe_ rows.",
              "- Thresholds and temperature come from small validation sets.",
              "- Intervals resample patients only, not training randomness.",
              "- ecd_mil_v2 uses its saved predictions at threshold 0.5, without temperature scaling.",
              *(["", "External:", *ext_lines] if ext_lines else [])]
    (out / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bags", type=Path, default=BAGS)
    ap.add_argument("--folds", type=Path, default=FOLDS)
    ap.add_argument("--ecd-oof", type=Path, default=ECD_OOF)
    ap.add_argument("--external", type=Path, help="folder of MSD *_bag.npz files (all positive)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-train-slices", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=8, help="lower this if CUDA runs out of memory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        tmp = Path(tempfile.mkdtemp())
        rng, rows = np.random.default_rng(0), []
        (tmp / "bags").mkdir()
        for i in range(40):
            y = int(i % 3 == 0)
            x = rng.random((int(rng.integers(3, 7)), 1, 224, 224), dtype=np.float32) * .8 + .1 * y
            np.savez(tmp / "bags" / f"P{i:02d}_bag.npz", images=x)
            rows += [(f"P{i:02d}", y, k, "test" if k == i % 5 + 1 else "train") for k in range(1, 6)]
        pd.DataFrame(rows, columns=["patient_id", "label", "fold", "role"]).to_csv(tmp / "f.csv", index=False)
        args.bags, args.folds, args.out = tmp / "bags", tmp / "f.csv", tmp / "out"
        t = pd.DataFrame(rows, columns=["patient_id", "label", "fold", "role"]).query("role == 'test'")
        t.assign(probability_positive=rng.random(len(t))).to_csv(tmp / "ecd.csv", index=False)
        args.external, args.ecd_oof, args.epochs = tmp / "bags", tmp / "ecd.csv", 2
    elif DEVICE.type != "cuda":
        raise SystemExit("No CUDA GPU found. Check your PyTorch install before the full run.")

    f = pd.read_csv(args.folds, dtype={"patient_id": str})
    f["role"] = f.role.str.strip().str.lower()
    test_all = f[f.role == "test"]
    if not test_all.patient_id.is_unique:
        raise RuntimeError("A patient appears in two test folds")
    missing = [p for p in test_all.patient_id if not (args.bags / f"{p}_bag.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} bags missing in {args.bags}, e.g. {missing[:3]}")
    args.out.mkdir(parents=True, exist_ok=True)

    for kind in args.models:
        for fold in sorted(f.fold.unique()):
            g = f[f.fold == fold]
            dev, test = g[g.role == "train"], g[g.role == "test"]
            train, val = train_test_split(dev, test_size=0.15, stratify=dev.label,
                                          random_state=args.seed + int(fold))
            assert not set(dev.patient_id) & set(test.patient_id)
            train_fold(kind, int(fold), train, val, test, args.bags, args.out, args)
    report(test_all, args.bags, args.out, args)
    print(f"\nAll outputs are in {args.out}")


if __name__ == "__main__":
    main()
