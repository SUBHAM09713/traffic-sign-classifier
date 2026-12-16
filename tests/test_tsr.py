import numpy as np
import torch

from src.data import CLASS_NAMES, random_split, to_tensor, track_split
from src.model import SignNet, augment
from src.train import degrade, fit, macro_f1


def test_class_names():
    assert len(CLASS_NAMES) == 43 and CLASS_NAMES[14] == "Stop"


def test_track_split_keeps_tracks_whole():
    tracks = np.repeat(np.arange(40), 30)
    tr, va = track_split(tracks, val_frac=0.2)
    assert len(set(tracks[tr]) & set(tracks[va])) == 0
    assert len(set(tracks[va])) == 8 and len(tr) + len(va) == 1200


def test_random_split_sizes():
    tr, va = random_split(100, 0.15)
    assert len(va) == 15 and len(set(tr) | set(va)) == 100


def test_model_shapes_and_augment_range():
    x = to_tensor(np.random.default_rng(0).integers(0, 256, (4, 48, 48, 3), dtype=np.uint8))
    assert x.shape == (4, 3, 48, 48) and x.max() <= 1
    assert SignNet()(x).shape == (4, 43)
    xa = augment(x)
    assert xa.shape == x.shape and xa.min() >= 0 and xa.max() <= 1 and not torch.equal(xa, x)
    for k in ["dark", "blur", "noise"]:
        assert degrade(x, k).shape == x.shape


def test_macro_f1():
    y = np.array([0, 0, 1, 1]); p = np.array([0, 1, 1, 1])
    f, per = macro_f1(y, p, k=2)
    assert np.isclose(per[0], 2 / 3) and np.isclose(per[1], 0.8) and np.isclose(f, (2 / 3 + 0.8) / 2)


def test_learns_simple_shapes():
    """Two synthetic 'signs' (red circle vs blue square) are learnt to near 100%."""
    rng = np.random.default_rng(0)
    n = 256
    x = np.zeros((n, 48, 48, 3), np.uint8); y = rng.integers(0, 2, n)
    yy, xx = np.mgrid[:48, :48]
    for i in range(n):
        cx, cy = rng.integers(16, 32, 2)
        if y[i] == 0:
            x[i][(yy - cy) ** 2 + (xx - cx) ** 2 < 100] = [220, 30, 30]
        else:
            x[i][(abs(yy - cy) < 9) & (abs(xx - cx) < 9)] = [30, 30, 220]
    X, Y = to_tensor(x), torch.from_numpy(y)
    m, h = fit(X, Y, X, Y, "cpu", epochs=15, aug=True, log=lambda r: None)
    assert max(r["val_acc"] for r in h) > 0.95
