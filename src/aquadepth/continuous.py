"""Temperature at any depth, not only at the 15 levels of the grid (Phase 12).

A small decoder reads the trained network's feature maps at a cell, together with a depth, and gives
the anomaly there. Its check is leave-a-level-out: trained without one level, it is judged at that
level against drawing a straight line between the network's estimates above and below.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from aquadepth import baselines, data, registry
from aquadepth.train import Patches, depth_scale, device
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask

DEEPEST = 1000.0


def feature_maps(network: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Full-resolution features of the CNN or the hybrid network."""
    return network.features(x) if hasattr(network, "features") else network.encoder(x)[0]


class DepthDecoder(nn.Module):
    def __init__(self, features: int, hidden: int = 128, bands: int = 4):
        super().__init__()
        self.bands = bands
        self.body = nn.Sequential(nn.Linear(features + 2 + 2 * bands, hidden), nn.GELU(),
                                  nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def encode(self, depth: torch.Tensor) -> torch.Tensor:
        stretched = torch.log1p(depth) / float(np.log1p(DEEPEST))
        angles = [np.pi * 2**k * stretched for k in range(self.bands)]
        waves = [f(a) for a in angles for f in (torch.sin, torch.cos)]
        return torch.stack([stretched, depth / DEEPEST, *waves], dim=1)

    def forward(self, features: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        return self.body(torch.cat([features, self.encode(depth)], dim=1))[:, 0]


def stamp(path: Path) -> str:
    """A decoder belongs to the exact network it was trained on."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class Continuous:
    def __init__(self, backbone, hidden: int = 128, bands: int = 4, held_out: int | None = None, seed: int = 0):
        """`held_out` is a level (metres) left out of training, for the check."""
        self.backbone, self.hidden, self.bands, self.held_out, self.seed = backbone, hidden, bands, held_out, seed
        self.decoder: DepthDecoder | None = None
        self.scale: np.ndarray | None = None

    def fit(self, cubes: data.Cubes, days: np.ndarray, steps: int = 3000, cells: int = 1024, lr: float = 1e-3,
            log=print) -> "Continuous":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        levels = np.asarray(load_domain().depths_m, "float32")
        usable = np.flatnonzero(levels != (self.held_out if self.held_out is not None else -1))
        self.scale = depth_scale(cubes)
        network = self.backbone.network.to(device()).eval()
        patches = Patches(cubes, days, self.backbone.settings["patch"], self.seed)
        optimiser, total = None, 0.0
        for step in range(steps):
            x, y, _, _ = patches.batch(1)
            with torch.no_grad():
                features = feature_maps(network, x.to(device()))[0].float()
            if optimiser is None:
                if self.decoder is None:
                    self.decoder = DepthDecoder(features.shape[0], self.hidden, self.bands)
                self.decoder.to(device()).train()
                optimiser = torch.optim.AdamW(self.decoder.parameters(), lr=lr)
            truth = y[0]
            wet = np.argwhere(np.isfinite(truth[0].numpy()))
            if not len(wet):
                continue
            chosen = wet[rng.integers(len(wet), size=cells)]
            level = usable[rng.integers(len(usable), size=cells)]
            wanted = truth[level, chosen[:, 0], chosen[:, 1]]
            valid = torch.isfinite(wanted)
            picked = features[:, chosen[:, 0], chosen[:, 1]].T[valid.to(device())]
            depth = torch.from_numpy(levels[level])[valid].to(device())
            goal = (wanted[valid] / torch.from_numpy(self.scale[level])[valid]).to(device())
            optimiser.zero_grad(set_to_none=True)
            loss = ((self.decoder(picked, depth) - goal) ** 2).mean()
            loss.backward()
            optimiser.step()
            total += float(loss.detach())
            if (step + 1) % max(steps // 10, 1) == 0:
                log(f"continuous step {step + 1}: loss {total / max(steps // 10, 1):.3f}")
                total = 0.0
        self.decoder.eval()
        return self

    @torch.no_grad()
    def anomaly(self, cubes: data.Cubes, day, depths, cell: tuple | None = None) -> np.ndarray:
        """(len(depths), lat, lon) anomaly at any depths between the surface and 1000 m.

        With `cell` = (row, column) only that column is worked out; the rest stays NaN.
        """
        levels = np.asarray(load_domain().depths_m, "float64")
        depths = np.asarray(depths, "float64")
        if depths.min() < 0 or depths.max() > DEEPEST:
            raise ValueError(f"depths must be between 0 and {DEEPEST:.0f} m")
        network = self.backbone.network.to(device()).eval()
        x = torch.from_numpy(cubes.inputs(day))[None].to(device())
        features = feature_maps(network, x)[0].float()
        water = seafloor_mask()
        out = np.full((len(depths), *water.shape[1:]), np.nan, "float32")
        self.decoder.to(device()).eval()
        for k, z in enumerate(depths):
            wet = water[int(np.searchsorted(levels, z))]  # water down to the level below z
            if cell is not None:
                only = np.zeros_like(wet)
                only[cell] = wet[cell]
                wet = only
            picked = features[:, torch.from_numpy(wet).to(device())].T
            depth = torch.full((len(picked),), float(z), device=device())
            out[k][wet] = self.decoder(picked, depth).cpu().numpy() * np.interp(z, levels, self.scale)
        return out

    def temperature(self, cubes: data.Cubes, day, depths, cell: tuple | None = None) -> np.ndarray:
        """Anomaly plus the climatology, drawn straight between levels."""
        levels = np.asarray(load_domain().depths_m, "float64")
        normal = cubes.climatology([day])[0]
        anomaly = self.anomaly(cubes, day, depths, cell)
        for k, z in enumerate(depths):
            below = int(np.searchsorted(levels, z))
            above = max(below - 1, 0)
            weight = 0.0 if below == above else (z - levels[above]) / (levels[below] - levels[above])
            anomaly[k] += normal[above] + weight * (normal[below] - normal[above])
        return anomaly

    def check(self, cubes: data.Cubes, days: np.ndarray, level: int) -> dict:
        """RMSE at one level, of this decoder and of a straight line between the neighbouring levels."""
        levels = list(load_domain().depths_m)
        k = levels.index(level)
        if not 0 < k < len(levels) - 1:
            raise ValueError("the level to check needs one above and one below")
        weight = (level - levels[k - 1]) / (levels[k + 1] - levels[k - 1])
        errors = {"decoder": [], "linear": []}
        for day in days:
            truth = cubes.target(day)[k]
            field = self.backbone.anomaly(cubes, day)
            found = {"linear": field[k - 1] + weight * (field[k + 1] - field[k - 1]),
                     "decoder": self.anomaly(cubes, day, [level])[0]}
            valid = np.isfinite(truth) & np.isfinite(found["linear"]) & np.isfinite(found["decoder"])
            for name, values in found.items():
                errors[name].append((values[valid] - truth[valid]) ** 2)
        return {name: float(np.sqrt(np.concatenate(v).mean())) for name, v in errors.items()}

    def save(self, path: Path | None = None) -> None:
        path = path or baselines.MODELS / "continuous.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"decoder": {k: v.cpu() for k, v in self.decoder.state_dict().items()},
                    "features": self.decoder.body[0].in_features - 2 - 2 * self.bands, "hidden": self.hidden,
                    "bands": self.bands, "held_out": self.held_out, "scale": torch.from_numpy(self.scale),
                    "family": self.backbone.name, "backbone": self.backbone.path().name,
                    "stamp": stamp(self.backbone.path())}, path)

    @classmethod
    def load(cls, path: Path | None = None) -> "Continuous | None":
        """None when there is no decoder, or its network has been retrained since."""
        path = path or baselines.MODELS / "continuous.pt"
        if not path.exists():
            return None
        stored = torch.load(path, map_location="cpu", weights_only=True)
        weights = baselines.MODELS / stored["backbone"]
        if not weights.exists() or stamp(weights) != stored["stamp"]:
            return None
        backbone = registry.load(stored["family"], stored["backbone"])
        made = cls(backbone, stored["hidden"], stored["bands"], stored["held_out"])
        made.decoder = DepthDecoder(stored["features"], stored["hidden"], stored["bands"])
        made.decoder.load_state_dict(stored["decoder"])
        made.decoder.eval()
        made.scale = stored["scale"].numpy()
        return made
