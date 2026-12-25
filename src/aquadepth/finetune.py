"""Fine-tune a trained network on training-period float profiles, to reduce reanalysis bias.

The reanalysis has errors of its own; the floats measure the ocean. A few epochs at a low learning
rate, with the loss only where a float was, pull the model toward what was measured. Only floats of
the training years are used, and never the floats that are kept for scoring.
"""

import copy

import numpy as np
import pandas as pd
import torch

from aquadepth import data
from aquadepth.train import GridModel, device
from modelmatch import evaluate
from oceandata import profiles
from oceandata.domain import load_domain


def training_profiles(sources=("argo",)) -> pd.DataFrame:
    table = evaluate.argo_samples("train", sources)
    return table[~table.scoring].reset_index(drop=True) if len(table) else table


def window_around(i: int, j: int, size: int, rows: int, columns: int) -> tuple:
    h, w = min(size, rows), min(size, columns)
    r = int(np.clip(i - h // 2, 0, rows - h))
    c = int(np.clip(j - w // 2, 0, columns - w))
    return r, c, h, w


def finetune(model: GridModel, samples: pd.DataFrame | None = None, log=print, **overrides) -> GridModel:
    """A copy of `model` adjusted to the training floats, saved under `<variant>_argo`."""
    settings = data.config()["finetune"] | overrides
    samples = training_profiles() if samples is None else samples
    if not len(samples):
        raise RuntimeError("no training-period float profiles; run scripts/prepare.py after the floats")
    cubes = model.cubes(sorted({int(y) for y in samples.year}))
    available = set(cubes.days(require_target=False).tolist())
    samples = samples[[pd.Timestamp(d).date() in available for d in samples.day]].reset_index(drop=True)
    tuned = model.__class__(model.seed, f"{model.variant}_argo")
    tuned.settings, tuned.channels, tuned.inputs = dict(model.settings) | {"finetuned": True}, model.channels, model.inputs
    tuned.scale, tuned.history = model.scale, list(model.history)
    tuned.network = copy.deepcopy(model.network).to(device())

    domain = load_domain()
    observed = profiles.temperatures(samples)
    normal = data.statistics()["target_cycle"]
    anomaly = np.full_like(observed, np.nan)
    for day, group in samples.groupby("day"):
        cycle = data.evaluate_cycle(normal, np.array([day], "datetime64[D]"))[0]
        rows = group.index.to_numpy()
        anomaly[rows] = observed[rows] - cycle[:, group.i.to_numpy(), group.j.to_numpy()].T
    anomaly /= tuned.scale[None, :]

    optimiser = torch.optim.AdamW(tuned.network.parameters(), lr=settings["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler(device(), enabled=device() == "cuda")
    patch, batch = tuned.settings["patch"], settings["batch"]
    order = np.random.default_rng(model.seed)
    for epoch in range(settings["epochs"]):
        tuned.network.eval()  # keep dropout off: the trained statistics are only nudged
        total, steps = 0.0, 0
        for chosen in np.array_split(order.permutation(len(samples)), max(len(samples) // batch, 1)):
            inputs, targets, spots = [], [], []
            for row in chosen:
                r, c, h, w = window_around(samples.i[row], samples.j[row], patch, domain.lat.size, domain.lon.size)
                inputs.append(cubes.inputs(samples.day[row], (r, c, h, w)))
                spots.append((samples.i[row] - r, samples.j[row] - c))
                targets.append(anomaly[row])
            x = torch.from_numpy(np.stack(inputs)).to(device())
            y = torch.from_numpy(np.stack(targets).astype("float32")).to(device())
            with torch.autocast(device(), dtype=torch.float16, enabled=device() == "cuda"):
                out = tuned.network(x)
            picked = torch.stack([out[k][..., i, j] for k, (i, j) in enumerate(spots)]).float()
            valid = torch.isfinite(y)
            if picked.ndim == 3:  # a quantile network: (batch, depth, quantile), pinball loss at the floats
                levels = torch.tensor(tuned.settings["quantiles"], device=picked.device)
                miss = torch.nan_to_num(y)[:, :, None] - picked
                loss = torch.maximum(levels * miss, (levels - 1) * miss)
                loss = (loss * valid[:, :, None]).sum() / (valid.sum() * len(levels)).clamp(min=1)
            else:
                loss = ((picked - torch.nan_to_num(y)) ** 2 * valid).sum() / valid.sum().clamp(min=1)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total += float(loss.detach())
            steps += 1
        log(f"fine-tuning epoch {epoch + 1}: error at floats {total / max(steps, 1):.4f}")
    tuned.save()
    return tuned
