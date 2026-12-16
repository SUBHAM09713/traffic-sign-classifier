"""GTSRB: German Traffic Sign Recognition Benchmark (Stallkamp et al., 2012). 43 classes,
26,640 training and 12,630 test photos, downloaded with torchvision from the official archive.

Every physical sign in the training set was filmed as a *track* of ~30 frames, so the training
set is full of near-duplicates. A random validation split leaks them; we split by track."""

import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SIZE = 48
ROOT = Path(__file__).resolve().parent.parent / "data"
TRACK = re.compile(r"(\d{5})_(\d{5})\.ppm$")

CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70",
    "Speed limit 80", "End of speed limit 80", "Speed limit 100", "Speed limit 120", "No passing",
    "No passing for trucks", "Right of way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "No trucks", "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road", "Road narrows on right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout", "End of no passing", "End of no passing for trucks",
]


def to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8)


def load_split(split: str):
    """Returns uint8 images (n, 48, 48, 3), labels, and track ids (train only; -1 for test)."""
    from torchvision.datasets import GTSRB
    ds = GTSRB(ROOT, split=split, download=True)
    xs, ys, tracks = [], [], []
    for path, label in ds._samples:
        xs.append(to_array(Image.open(path)))
        ys.append(label)
        m = TRACK.search(str(path))
        tracks.append(label * 1000 + int(m.group(1)) if (m and split == "train") else -1)
    return np.stack(xs), np.array(ys), np.array(tracks)


def track_split(tracks: np.ndarray, val_frac=0.15, seed=0):
    """Whole tracks go to validation, so no physical sign appears on both sides."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(tracks)
    val_tracks = set(rng.choice(uniq, size=int(len(uniq) * val_frac), replace=False).tolist())
    val = np.array([t in val_tracks for t in tracks])
    return np.flatnonzero(~val), np.flatnonzero(val)


def random_split(n, val_frac=0.15, seed=0):
    order = np.random.default_rng(seed).permutation(n)
    k = int(n * val_frac)
    return order[k:], order[:k]


def to_tensor(x: np.ndarray) -> torch.Tensor:
    """uint8 NHWC -> float NCHW in [0, 1]."""
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255)
