"""Train and apply the gridded networks (CNN, hybrid CNN-ViT).

The loss is on normalised anomalies, weighted by cell area, over the cells and depths that have a
target. A second term penalises the error of the temperature step between neighbouring depths; it
does not force temperature to fall with depth, because inversions are real.

Training runs on patches with mixed precision, writes a checkpoint after every epoch so that it can
be stopped and resumed, and halves the batch if the GPU runs out of memory.
"""

import math
import time
from pathlib import Path

import numpy as np
import torch

from aquadepth import baselines, data
from aquadepth.baselines import Model
from aquadepth.nets import CNN
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def depth_scale(cubes: data.Cubes) -> np.ndarray:
    """Typical size of the anomaly at each depth, from the training years."""
    return np.maximum(cubes.stats["target_std"], 0.05).astype("float32")


def cell_weights() -> torch.Tensor:
    lat = np.radians(load_domain().lat)
    weights = np.cos(lat) / np.cos(lat).mean()
    return torch.from_numpy(weights.astype("float32"))


def profile_loss(predicted: torch.Tensor, target: torch.Tensor, weights: torch.Tensor,
                 scale: torch.Tensor, gradient_weight: float) -> torch.Tensor:
    """`predicted` normalised, `target` in degrees C, both (batch, depth, lat, lon)."""
    valid = torch.isfinite(target)
    wanted = torch.nan_to_num(target) / scale[None, :, None, None]
    weight = valid * weights[:, None, :, None]
    error = (predicted.float() - wanted) ** 2
    loss = (error * weight).sum() / weight.sum().clamp(min=1e-6)
    if gradient_weight:
        # the step between two depths, in degrees C, scaled by the typical anomaly of the pair
        degrees = predicted.float() * scale[None, :, None, None]
        pair = 0.5 * (scale[1:] + scale[:-1])[None, :, None, None]
        step = (degrees[:, 1:] - degrees[:, :-1] - torch.nan_to_num(target[:, 1:] - target[:, :-1])) / pair
        both = weight[:, 1:] * valid[:, :-1]
        loss = loss + gradient_weight * ((step**2) * both).sum() / both.sum().clamp(min=1e-6)
    return loss


def pinball_loss(predicted: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, scale: torch.Tensor,
                 quantiles: list[float]) -> torch.Tensor:
    """Quantile regression. `predicted` (batch, depth, quantile, lat, lon) in normalised units."""
    valid = torch.isfinite(target)
    wanted = torch.nan_to_num(target) / scale[None, :, None, None]
    weight = (valid * weights[:, None, :, None])[:, :, None]
    levels = torch.tensor(quantiles, device=target.device)[None, None, :, None, None]
    miss = wanted[:, :, None] - predicted.float()
    loss = torch.maximum(levels * miss, (levels - 1) * miss)
    return (loss * weight).sum() / (weight.sum() * len(quantiles)).clamp(min=1e-6)


class Patches:
    """Random training patches: a day and a window that holds enough sea."""

    def __init__(self, cubes: data.Cubes, days: np.ndarray, size: int, seed: int):
        self.cubes, self.days = cubes, days
        water = seafloor_mask()[0]
        self.height, self.width = min(size, water.shape[0]), min(size, water.shape[1])
        counts = np.cumsum(np.cumsum(np.pad(water, ((1, 0), (1, 0))), axis=0), axis=1)
        h, w = self.height, self.width
        sea = counts[h:, w:] - counts[:-h, w:] - counts[h:, :-w] + counts[:-h, :-w]
        self.corners = np.argwhere(sea >= 0.2 * h * w)
        if not len(self.corners):
            self.corners = np.array([[0, 0]])
        self.rng = np.random.default_rng(seed)

    def batch(self, count: int) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, list]:
        """(inputs, targets, grid rows of each patch, (day, window) of each patch)."""
        inputs, targets, rows, taken = [], [], [], []
        for _ in range(count):
            day = self.days[self.rng.integers(len(self.days))]
            r, c = self.corners[self.rng.integers(len(self.corners))]
            window = (int(r), int(c), self.height, self.width)
            inputs.append(self.cubes.inputs(day, window))
            targets.append(self.cubes.target(day, window))
            rows.append(np.arange(r, r + self.height))
            taken.append((day, window))
        return torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(targets)), np.stack(rows), taken


@torch.no_grad()
def validation_rmse(network, cubes: data.Cubes, days: np.ndarray, scale: np.ndarray, every: int = 4) -> float:
    """RMSE (degrees C) against the reanalysis on whole fields of some validation days."""
    network.eval()
    water = torch.from_numpy(seafloor_mask()).to(device())
    factor = torch.from_numpy(scale).to(device())[:, None, None]
    total, count = 0.0, 0
    for day in days[::every]:
        x = torch.from_numpy(cubes.inputs(day))[None].to(device())
        with torch.autocast(device(), dtype=torch.float16, enabled=device() == "cuda"):
            out = network(x)[0]
        if out.ndim == 4:  # quantiles: score the middle one
            out = out[:, out.shape[1] // 2]
        truth = torch.from_numpy(cubes.target(day).copy()).to(device())
        valid = torch.isfinite(truth) & water
        total += float(((out.float() * factor - torch.nan_to_num(truth)) ** 2)[valid].sum())
        count += int(valid.sum())
    return math.sqrt(total / max(count, 1))


def fit_network(network, cubes: data.Cubes, days: np.ndarray, settings: dict, path: Path, seed: int = 0,
                validation: tuple | None = None, log=print, extra_loss=None) -> dict:
    """Train `network` in place. Resumes from `path` + ".resume" if an earlier run was stopped.

    `validation` = (cubes, days); the weights of the best epoch are kept.
    `extra_loss(outputs, inputs, targets, patches)` adds further terms (the physics constraints).
    """
    torch.manual_seed(seed)
    network.to(device())
    scale = depth_scale(cubes)
    factor = torch.from_numpy(scale).to(device())
    weights = cell_weights()
    optimiser = torch.optim.AdamW(network.parameters(), lr=settings["lr"], weight_decay=0.05)
    steps = settings["epochs"] * settings["steps_per_epoch"]
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min((s + 1) / max(steps // 20, 1), 0.5 * (1 + math.cos(math.pi * min(s / steps, 1)))))
    scaler = torch.amp.GradScaler(device(), enabled=device() == "cuda")
    patches = Patches(cubes, days, settings["patch"], seed)
    batch = settings["batch"]
    resume = path.with_suffix(path.suffix + ".resume")
    start, best, history = 0, math.inf, []
    path.parent.mkdir(parents=True, exist_ok=True)
    # the scaling is part of the shape: a best epoch from other scaling must not be carried over
    shape = (cubes.size, len(days), settings["epochs"], cubes.stats["meta"]["fingerprint"])
    if resume.exists():
        state = torch.load(resume, map_location=device(), weights_only=False)
        if state["shape"] == shape:
            network.load_state_dict(state["network"])
            optimiser.load_state_dict(state["optimiser"])
            schedule.load_state_dict(state["schedule"])
            start, best, history = state["epoch"], state["best"], state["history"]
            log(f"resuming at epoch {start + 1}")

    for epoch in range(start, settings["epochs"]):
        network.train()
        began, total = time.time(), 0.0
        step = 0
        while step < settings["steps_per_epoch"]:
            try:
                optimiser.zero_grad(set_to_none=True)
                for _ in range(settings["accumulate"]):
                    x, y, rows, taken = patches.batch(batch)
                    x, y = x.to(device()), y.to(device())
                    with torch.autocast(device(), dtype=torch.float16, enabled=device() == "cuda"):
                        out = network(x)
                    area = weights[torch.from_numpy(rows)].to(device())
                    if settings.get("quantiles"):
                        loss = pinball_loss(out, y, area, factor, settings["quantiles"])
                    else:
                        loss = profile_loss(out, y, area, factor, settings["gradient_weight"])
                    if extra_loss is not None:
                        loss = loss + extra_loss(out, x, y, taken)
                    scaler.scale(loss / settings["accumulate"]).backward()
                    total += float(loss.detach())
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                scaler.step(optimiser)
                scaler.update()
                schedule.step()
                step += 1
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch == 1:
                    time.sleep(60)  # another program may be holding the card for a while
                batch = max(batch // 2, 1)
                log(f"GPU memory full: batch reduced to {batch}")
        record = {"epoch": epoch + 1, "loss": total / (step * settings["accumulate"]),
                  "seconds": round(time.time() - began, 1)}
        if validation and len(validation[1]):
            record["val_rmse"] = validation_rmse(network, validation[0], validation[1], scale)
        history.append(record)
        log("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in record.items()))
        score = record.get("val_rmse", record["loss"])
        if score < best:
            best = score
            torch.save(network.state_dict(), path)
        torch.save({"network": network.state_dict(), "optimiser": optimiser.state_dict(),
                    "schedule": schedule.state_dict(), "epoch": epoch + 1, "best": best, "history": history,
                    "shape": shape}, resume)
    network.load_state_dict(torch.load(path, map_location=device(), weights_only=True))
    resume.unlink(missing_ok=True)
    return {"best": best, "history": history}


def file_state(path: Path) -> str:
    """Tells one saved version of a model file from another."""
    return f"{path.stat().st_mtime_ns}-{path.stat().st_size}" if path.exists() else "unsaved"


class GridModel(Model):
    """A trained gridded network with everything needed to apply it."""

    name = "cnn"

    def __init__(self, seed: int = 0, variant: str | None = None, **overrides):
        self.seed = seed
        self.variant = variant or self.name
        self.settings = dict(data.config()[self.name]) | overrides
        self.channels: list[str] | None = None
        self.scale: np.ndarray | None = None
        self.inputs = 0
        self.network = None
        self.history: list = []

    def build(self, inputs: int):
        return CNN(inputs, self.settings["width"], self.settings["blocks"], self.settings.get("dropout", 0.0),
                   len(self.settings.get("quantiles") or [0]))

    def path(self, seed: int | None = None) -> Path:  # type: ignore[override]
        return baselines.MODELS / f"{self.variant}_seed{self.seed if seed is None else seed}.pt"

    def fit(self, cubes: data.Cubes, days: np.ndarray, validation: tuple | None = None, log=print,
            network=None, extra_loss=None):
        self.channels = cubes.names
        self.inputs = cubes.size
        self.settings["fitted_on"] = data.training_record(cubes, days)
        self.scale = depth_scale(cubes)
        torch.manual_seed(self.seed)
        self.network = network if network is not None else self.build(cubes.size)
        result = fit_network(self.network, cubes, days, self.settings, self.path().with_suffix(".weights"),
                             self.seed, validation, log, extra_loss)
        self.history = result["history"]
        self.save()
        return self

    @torch.no_grad()
    def forward_day(self, cubes: data.Cubes, day) -> torch.Tensor:
        self.network.to(device()).eval()
        x = torch.from_numpy(cubes.inputs(day))[None].to(device())
        with torch.autocast(device(), dtype=torch.float16, enabled=device() == "cuda"):
            return self.network(x)[0].float().cpu()

    def anomaly(self, cubes: data.Cubes, day) -> np.ndarray:
        out = self.forward_day(cubes, day)
        if out.ndim == 4:
            out = out[:, out.shape[1] // 2]
        field = out.numpy() * self.scale[:, None, None]
        field[~seafloor_mask()] = np.nan
        return field.astype("float32")

    def save(self, path: Path | None = None) -> None:
        path = path or self.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"name": self.name, "variant": self.variant, "seed": self.seed, "settings": self.settings,
                    "channels": self.channels, "inputs": self.inputs, "scale": torch.from_numpy(self.scale),
                    "history": self.history,
                    "network": {k: v.cpu() for k, v in self.network.state_dict().items()}}, path)
        if path == self.path():
            self.loaded_state = file_state(path)

    @classmethod
    def load(cls, path: Path):
        stored = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(stored["seed"], stored["variant"])
        model.settings, model.channels = stored["settings"], stored["channels"]
        model.inputs, model.history = stored["inputs"], stored["history"]
        model.scale = stored["scale"].numpy()
        model.network = model.build(model.inputs)
        model.network.load_state_dict(stored["network"])
        model.loaded_state = file_state(path)
        return model

    def cubes(self, years: list[int]) -> data.Cubes:
        """Samples shaped the way this model was trained."""
        return data.Cubes(years, self.channels, tuple(self.settings["lags"]), self.settings.get("target"))
