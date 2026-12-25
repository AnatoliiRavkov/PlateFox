"""Larger plate detector that starts as an exact copy of the current small one.

The small network stays inside. Residual blocks and a stride 32 branch are added with zero output, so
before training the predictions are identical and nothing has to be learned again.
"""
import torch
from torch import nn
from torch.nn import functional as F

from training.train_detector import Joint, block

# residual blocks at stride 8, stride 16, stride 32, head; channels at stride 32
SIZES = {"s": (1, 2, 1, 0, 96), "m": (2, 3, 2, 1, 128), "l": (3, 5, 3, 2, 192)}


class Residual(nn.Module):
    """Two convolutions added to the input; the second starts at zero."""

    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(block(width, width), nn.Conv2d(width, width, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(width))
        nn.init.zeros_(self.body[-1].weight)

    def forward(self, x):
        return x + self.body(x)


class Large(Joint):
    """The small detector plus depth and a wider view of the frame."""

    def __init__(self, size="m"):
        super().__init__()
        low, deep, wide, head, width = SIZES[size]
        self.more_low = nn.Sequential(*(Residual(32) for _ in range(low)))
        self.more_deep = nn.Sequential(*(Residual(64) for _ in range(deep)))
        self.wide = nn.Sequential(block(64, width, 2), *(Residual(width) for _ in range(wide)),
                                  nn.Conv2d(width, 64, 1))
        self.more_head = nn.Sequential(*(Residual(48) for _ in range(head)))
        nn.init.zeros_(self.wide[-1].weight)
        nn.init.zeros_(self.wide[-1].bias)

    def forward(self, x):
        """Same 13 output maps at stride 8 as the small network."""
        a = self.more_low(self.low(x))
        b = self.deep(a)
        b = self.more_deep(b + F.interpolate(self.wide(b), scale_factor=2))
        y = self.head[0](torch.cat([a, F.interpolate(b, scale_factor=2)], 1))
        return self.head[2](self.head[1](self.more_head(y)))

    def start_from(self, weights):
        """Load the small network and return the names of the added parameters."""
        missing, unexpected = self.load_state_dict(weights, strict=False)
        if unexpected or any(k.startswith(("low.", "deep.", "head.")) for k in missing):
            raise ValueError("Parent weights do not match")
        return {k for k, _ in self.named_parameters()} & set(missing)
