"""A compact CNN (~0.4M parameters) for 48x48 sign images, and GPU-side augmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = torch.tensor([0.34, 0.31, 0.32]).view(1, 3, 1, 1)
STD = torch.tensor([0.27, 0.26, 0.27]).view(1, 3, 1, 1)


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class SignNet(nn.Module):
    def __init__(self, n_classes=43, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))   # 48 -> 24 -> 12 -> 6
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        return self.head(self.features(x))


def augment(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Random rotation (±15°), scale (0.9-1.1), shift (±10%), brightness and contrast.
    No horizontal flips: a flipped 'Turn left' is a 'Turn right', a different class."""
    n, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
    ang = r(-15, 15) * torch.pi / 180
    sc = r(0.9, 1.1)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, r(-0.1, 0.1)], 1), torch.stack([sin, cos, r(-0.1, 0.1)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    b = r(0.6, 1.4).view(n, 1, 1, 1)
    c = r(0.7, 1.3).view(n, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * c + mean * b).clamp(0, 1)
