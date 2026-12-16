import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from src.data import CLASS_NAMES

LABELS = {"plain": "No augmentation", "augmented": "Augmentation", "augmented_balanced": "Augmentation + balanced loss"}


def make_all(root, x_train=None, y_train=None, counts=None):
    res, a = root / "results", root / "assets"; a.mkdir(exist_ok=True)
    h = json.loads((res / "history.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), dpi=120)
    for k, v in h.items():
        ax[0].plot([r["epoch"] for r in v], [r["loss"] for r in v], label=LABELS[k])
        ax[1].plot([r["epoch"] for r in v], [100 * r["val_acc"] for r in v], label=LABELS[k])
    ax[0].set(xlabel="epoch", ylabel="training loss"); ax[1].set(xlabel="epoch", ylabel="validation accuracy (%)", ylim=(80, 100))
    for x in ax:
        x.grid(alpha=.3); x.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[1].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(a / "training_curves.png"); plt.close(fig)

    if x_train is not None:
        fig, axes = plt.subplots(4, 11, figsize=(11, 4.4), dpi=110)
        for c, ax_ in enumerate(axes.flat):
            ax_.axis("off")
            if c < 43:
                ax_.imshow(x_train[np.flatnonzero(y_train == c)[15]]); ax_.set_title(str(c), fontsize=7)
        fig.suptitle("One training example of each of the 43 classes", fontsize=9)
        fig.tight_layout(); fig.savefig(a / "classes.png"); plt.close(fig)
    if counts is not None:
        fig, ax = plt.subplots(figsize=(10, 2.8), dpi=120)
        ax.bar(range(43), counts, color="#36a"); ax.set(xlabel="class", ylabel="training images", xlim=(-1, 43))
        ax.set_title(f"Class imbalance: {counts.max():,} training images for the most common class, "
                     f"{counts.min():,} for the rarest ({counts.max() / counts.min():.0f}x)", fontsize=9)
        fig.tight_layout(); fig.savefig(a / "class_counts.png"); plt.close(fig)

    mk = np.load(res / "mistakes.npz")
    fig, axes = plt.subplots(3, 8, figsize=(10, 4.6), dpi=110)
    for ax_, img, t, p in zip(axes.flat, mk["x"], mk["y"], mk["pred"]):
        ax_.imshow(img); ax_.axis("off")
        ax_.set_title(f"{CLASS_NAMES[t][:16]}\n→ {CLASS_NAMES[p][:16]}", fontsize=6)
    fig.suptitle("Test images the model got wrong (true → predicted)", fontsize=9)
    fig.tight_layout(); fig.savefig(a / "mistakes.png"); plt.close(fig)
