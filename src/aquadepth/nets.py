"""The convolutional network of AquaDepth: a small encoder-decoder with one head per depth."""

import torch
from torch import nn
from torch.nn import functional as F

from oceandata.domain import load_domain


def norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, channels), channels)


class Block(nn.Module):
    """Two 3x3 convolutions with a shortcut."""

    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(
            norm(channels), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            norm(channels), nn.GELU(), nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
        )

    def forward(self, x):
        return x + self.body(x)


class DepthHeads(nn.Module):
    """A separate small regression head for each of the depths.

    With `outputs` > 1 every depth gets that many numbers (for quantiles).
    """

    def __init__(self, channels: int, depths: int, hidden: int = 16, outputs: int = 1):
        super().__init__()
        self.depths, self.outputs = depths, outputs
        self.expand = nn.Conv2d(channels, depths * hidden, 1)
        self.read = nn.Conv2d(depths * hidden, depths * outputs, 1, groups=depths)

    def forward(self, x):
        out = self.read(F.gelu(self.expand(x)))
        if self.outputs == 1:
            return out
        return out.unflatten(1, (self.depths, self.outputs))


class ConvEncoder(nn.Module):
    """Three scales: full resolution, a half and a quarter, joined back with skip connections."""

    def __init__(self, inputs: int, width: int, blocks: int, dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Conv2d(inputs, width, 3, padding=1)
        self.fine = nn.Sequential(*[Block(width, dropout=dropout) for _ in range(blocks // 2)])
        self.to_half = nn.Conv2d(width, 2 * width, 2, stride=2)
        self.middle = nn.Sequential(*[Block(2 * width, dropout=dropout) for _ in range(blocks // 2)])
        self.to_quarter = nn.Conv2d(2 * width, 4 * width, 2, stride=2)
        self.quarter = nn.Sequential(*[Block(4 * width, dilation=1 + k % 2, dropout=dropout)
                                       for k in range(blocks)])

    def forward(self, x):
        fine = self.fine(self.stem(x))
        half = self.middle(self.to_half(fine))
        return fine, half, self.quarter(self.to_quarter(half))


class Decoder(nn.Module):
    def __init__(self, width: int, dropout: float = 0.0):
        super().__init__()
        self.from_quarter = nn.Conv2d(4 * width, 2 * width, 1)
        self.merge_half = nn.Conv2d(4 * width, 2 * width, 1)
        self.middle = Block(2 * width, dropout=dropout)
        self.from_half = nn.Conv2d(2 * width, width, 1)
        self.merge_fine = nn.Conv2d(2 * width, width, 1)
        self.fine = Block(width, dropout=dropout)
        self.out = nn.Sequential(norm(width), nn.GELU())

    def forward(self, fine, half, quarter):
        up = F.interpolate(self.from_quarter(quarter), size=half.shape[-2:], mode="bilinear", align_corners=False)
        half = self.middle(self.merge_half(torch.cat([up, half], dim=1)))
        up = F.interpolate(self.from_half(half), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(self.fine(self.merge_fine(torch.cat([up, fine], dim=1))))


def pad_to(x: torch.Tensor, multiple: int) -> torch.Tensor:
    """Pad bottom and right so the size divides evenly; the caller crops the result back."""
    rows, columns = x.shape[-2:]
    pad = (0, (-columns) % multiple, 0, (-rows) % multiple)
    return F.pad(x, pad, mode="replicate") if any(pad) else x


class CNN(nn.Module):
    """Inputs (batch, channels, lat, lon) to anomalies (batch, depth, lat, lon) in normalised units."""

    multiple = 4

    def __init__(self, inputs: int, width: int = 64, blocks: int = 4, dropout: float = 0.0, outputs: int = 1):
        super().__init__()
        self.encoder = ConvEncoder(inputs, width, blocks, dropout)
        self.decoder = Decoder(width, dropout)
        self.heads = DepthHeads(width, len(load_domain().depths_m), outputs=outputs)

    def features(self, x):
        rows, columns = x.shape[-2:]
        return self.decoder(*self.encoder(pad_to(x, self.multiple)))[..., :rows, :columns]

    def forward(self, x):
        return self.heads(self.features(x))
