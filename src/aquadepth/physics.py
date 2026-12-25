"""Physics-informed regularisation: soft constraints added to the loss of a gridded network.

1. The statistics of the temperature step between depths should match those of the target.
2. Absolute temperature should stay within what these waters can have at that depth.
3. The predicted surface anomaly should agree with the observed sea surface temperature.
None of them forces temperature to fall with depth.
"""

import numpy as np
import torch

from aquadepth import data
from oceandata.domain import load_domain
from oceandata.profiles import RANGE_DEPTH, RANGE_HIGH, RANGE_LOW


def bounds() -> tuple[torch.Tensor, torch.Tensor]:
    depths = load_domain().depths_m
    low = np.interp(depths, RANGE_DEPTH, RANGE_LOW)
    high = np.interp(depths, RANGE_DEPTH, RANGE_HIGH)
    return (torch.tensor(low, dtype=torch.float32)[None, :, None, None],
            torch.tensor(high, dtype=torch.float32)[None, :, None, None])


class Physics:
    """`extra_loss` for `fit_network`."""

    def __init__(self, cubes: data.Cubes, scale: np.ndarray, weights: dict | None = None):
        self.cubes = cubes
        self.weights = weights or data.config()["physics"]
        self.scale = torch.from_numpy(scale)[None, :, None, None]
        self.low, self.high = bounds()
        self.sst = None
        if "sst" in cubes.names and "scale_sst" in cubes.stats:
            position = cubes.names.index("sst")
            mean, spread = cubes.stats["scale_sst"]
            self.sst = (position, len(cubes.names) + position, float(mean), float(spread))

    def statistics(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Mean and spread of the step between neighbouring depths, predicted against target."""
        valid = torch.isfinite(target[:, 1:] - target[:, :-1])
        count = valid.sum(dim=(0, 2, 3)).clamp(min=1)
        out = 0.0
        moments = []
        for values in (predicted[:, 1:] - predicted[:, :-1], torch.nan_to_num(target[:, 1:] - target[:, :-1])):
            mean = (values * valid).sum(dim=(0, 2, 3)) / count
            spread = (((values - mean[None, :, None, None]) ** 2 * valid).sum(dim=(0, 2, 3)) / count + 1e-6).sqrt()
            moments.append((mean, spread))
        for a, b in zip(*moments):
            out = out + ((a - b) ** 2).mean()
        return out

    def out_of_bounds(self, temperature: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        excess = torch.relu(self.low.to(temperature) - temperature) + torch.relu(temperature - self.high.to(temperature))
        return (excess * valid).sum() / valid.sum().clamp(min=1)

    def surface(self, predicted: torch.Tensor, inputs: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        value, mask, mean, spread = self.sst
        observed = inputs[:, value] * spread + mean  # the SST anomaly in degrees C
        seen = (inputs[:, mask] > 0.5) & valid[:, 0]
        return (((predicted[:, 0] - observed) ** 2) * seen).sum() / seen.sum().clamp(min=1)

    def __call__(self, out: torch.Tensor, inputs: torch.Tensor, target: torch.Tensor, patches: list) -> torch.Tensor:
        if out.ndim == 5:  # quantile networks: the constraints apply to the middle estimate
            out = out[:, :, out.shape[2] // 2]
        predicted = out.float() * self.scale.to(out.device)
        valid = torch.isfinite(target)
        normal = []
        for day, (r, c, h, w) in patches:
            normal.append(self.cubes.climatology([day])[0][:, r:r + h, c:c + w])
        normal = torch.nan_to_num(torch.from_numpy(np.stack(normal))).to(out.device)
        total = self.weights["statistics_weight"] * self.statistics(predicted, target)
        total = total + self.weights["bounds_weight"] * self.out_of_bounds(predicted + normal, valid)
        if self.sst:
            total = total + self.weights["sst_weight"] * self.surface(predicted, inputs, valid)
        return total
