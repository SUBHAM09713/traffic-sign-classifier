"""Train and compare on the official GTSRB test set.

Experiments (same CNN, same epochs, best epoch chosen on the track-split validation set):
  1. plain:           no augmentation
  2. augmented:       random rotation/scale/shift/brightness/contrast
  3. augmented_bal:   + class-balanced loss (weights ∝ 1/sqrt(class count))
Plus: how much a *random* validation split overstates accuracy (near-duplicate leakage).

Usage:  python -m src.train [--epochs 15]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data import CLASS_NAMES, load_split, random_split, to_tensor, track_split
from src.model import SignNet, augment

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def predict(model, x, dev, bs=1024):
    model.eval()
    return torch.cat([model(x[i:i + bs].to(dev)).argmax(1).cpu() for i in range(0, len(x), bs)]).numpy()


def macro_f1(y, p, k=43):
    f1 = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)), f1


def fit(x, y, xv, yv, dev, epochs, aug, class_weight=None, seed=0, log=print):
    torch.manual_seed(seed)
    model = SignNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * ((len(x) + 127) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    w = None if class_weight is None else class_weight.to(dev)
    best, best_state, hist = -1, None, []
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x))
        losses = []
        for i in range(0, len(x), 128):
            idx = order[i:i + 128]
            xb, yb = x[idx].to(dev), y[idx].to(dev)
            if aug:
                xb = augment(xb)
            loss = F.cross_entropy(model(xb), yb, weight=w, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        va = float((predict(model, xv, dev) == yv.numpy()).mean())
        hist.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "val_acc": round(va, 4)})
        log(hist[-1])
        if va > best:
            best, best_state = va, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist


def degrade(x, kind):
    if kind == "dark":
        return (x * 0.4).clamp(0, 1)
    if kind == "blur":
        k = torch.tensor([1., 4., 6., 4., 1.]); k = (k[:, None] * k[None, :]); k = (k / k.sum()).expand(3, 1, 5, 5)
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), k, groups=3)
    if kind == "noise":
        g = torch.Generator().manual_seed(0)
        return (x + 0.08 * torch.randn(x.shape, generator=g)).clamp(0, 1)
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=15); a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    xtr_np, ytr_np, tracks = load_split("train")
    xte_np, yte_np, _ = load_split("test")
    print(f"loaded train {len(xtr_np)}, test {len(xte_np)} in {time.time() - t0:.0f}s, device {dev}", flush=True)
    X, Y, Xte, Yte = to_tensor(xtr_np), torch.from_numpy(ytr_np), to_tensor(xte_np), yte_np
    tr, va = track_split(tracks)
    counts = np.bincount(ytr_np[tr], minlength=43)
    cw = torch.tensor(1 / np.sqrt(counts), dtype=torch.float32); cw = cw / cw.mean()

    results, hists, models = {}, {}, {}
    for name, aug, w in [("plain", False, None), ("augmented", True, None), ("augmented_balanced", True, cw)]:
        t = time.time()
        m, h = fit(X[tr], Y[tr], X[va], Y[va], dev, a.epochs, aug, w, log=lambda r, n=name: print(n, r, flush=True))
        p = predict(m, Xte, dev)
        f1, per = macro_f1(Yte, p)
        results[name] = {"val_acc_track_split": max(r["val_acc"] for r in h), "test_acc": round(float((p == Yte).mean()), 4),
                         "test_macro_f1": round(f1, 4), "worst_class_f1": round(float(min(per)), 4),
                         "seconds": round(time.time() - t, 1)}
        hists[name], models[name] = h, (m, p, per)
        print(name, results[name], flush=True)

    # leakage check: same recipe as 'augmented', but validation drawn at random from the training set
    rtr, rva = random_split(len(X))
    _, hr = fit(X[rtr], Y[rtr], X[rva], Y[rva], dev, a.epochs, True, log=lambda r: None)
    leak = {"random_split_val_acc": max(r["val_acc"] for r in hr),
            "track_split_val_acc": results["augmented"]["val_acc_track_split"],
            "test_acc_same_recipe": results["augmented"]["test_acc"]}
    print("leakage", leak, flush=True)

    best = max(results, key=lambda k: results[k]["val_acc_track_split"])
    m, p, per = models[best]
    robust = {}
    for kind in ["dark", "blur", "noise"]:
        pd_ = predict(m, degrade(Xte, kind), dev)
        robust[kind] = round(float((pd_ == Yte).mean()), 4)
    cm = np.zeros((43, 43), int); np.add.at(cm, (Yte, p), 1)
    off = cm.copy(); np.fill_diagonal(off, 0)
    top = [(CLASS_NAMES[i], CLASS_NAMES[j], int(off[i, j])) for i, j in
           zip(*np.unravel_index(np.argsort(-off.ravel())[:8], off.shape))]
    per_class = sorted(({"class": CLASS_NAMES[c], "f1": round(per[c], 4), "train_images": int(counts[c])}
                        for c in range(43)), key=lambda d: d["f1"])
    out = {"device": dev, "epochs": a.epochs, "n_train": len(tr), "n_val": len(va), "n_test": len(Yte),
           "params": sum(q.numel() for q in m.parameters()), "models": results, "best_by_validation": best,
           "leakage_check": leak, "robustness_test_acc": robust, "top_confusions": top,
           "worst_classes": per_class[:8], "train_class_counts": {"min": int(counts.min()), "max": int(counts.max())}}
    res = ROOT / "results"; res.mkdir(exist_ok=True)
    (res / "metrics.json").write_text(json.dumps(out, indent=2))
    (res / "history.json").write_text(json.dumps(hists, indent=2))
    torch.save(m.state_dict(), res / "signnet.pt")
    wrong = np.flatnonzero(p != Yte)[:24]
    np.savez_compressed(res / "mistakes.npz", x=xte_np[wrong], y=Yte[wrong], pred=p[wrong])
    np.save(res / "confusion_matrix.npy", cm)
    from src.plots import make_all
    make_all(ROOT, xtr_np, ytr_np, counts)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
