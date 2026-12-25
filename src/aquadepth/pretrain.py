"""Masked-autoencoder pretraining of the hybrid encoder on satellite surface fields.

Blocks of the maps are hidden exactly as a satellite gap would hide them (value zero, mask off) and
the network has to fill them in. No temperature target is used, so the years without one, back to
1993, can teach the encoder. Only training-period days are ever used.
"""

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from aquadepth import baselines, data
from aquadepth.hybrid import Hybrid
from aquadepth.train import Patches, device
from modelmatch.splits import load_splits


def pretrain_days(cubes: data.Cubes) -> np.ndarray:
    """Every cached day with inputs up to the end of the training period, and none after it."""
    last = np.datetime64(load_splits()["train"][1])
    days = cubes.days(require_target=False)
    return days[days <= last]


def hide_blocks(x: torch.Tensor, channels: int, lags: int, ratio: float, block: int, generator) -> tuple:
    """Zero random blocks of the value and mask maps. Returns (changed input, hidden-cell map)."""
    batch, _, rows, columns = x.shape
    coarse = torch.rand((batch, 1, math.ceil(rows / block), math.ceil(columns / block)), generator=generator)
    hidden = nn.functional.interpolate((coarse < ratio).float(), scale_factor=block, mode="nearest")
    hidden = hidden[..., :rows, :columns].to(x.device).bool()
    out = x.clone()
    for lag in range(lags):
        start = 2 * channels * lag
        span = out[:, start:start + 2 * channels]
        out[:, start:start + 2 * channels] = torch.where(hidden, torch.zeros_like(span), span)
    return out, hidden


def pretrain(cubes: data.Cubes, settings: dict, path: Path | None = None, seed: int = 0, log=print) -> Path:
    """Train the encoder and save its weights. `settings` holds both the `vit` and `pretrain` blocks."""
    torch.manual_seed(seed)
    path = path or baselines.MODELS / f"pretrained_encoder_seed{seed}.pt"
    days = pretrain_days(cubes)
    if not len(days):
        raise RuntimeError("no surface fields in the training period yet")
    plan = settings["pretrain"]
    channels, lags = len(cubes.names), len(cubes.lags)
    context_start = cubes.size - len(data.config()["context"]) if settings["vit"].get("conditioning") else None
    network = Hybrid(cubes.size, settings["vit"], context_start)
    encoder = network.encoder.to(device())
    head = nn.Conv2d(settings["vit"]["width"], channels, 1).to(device())
    parameters = [*encoder.parameters(), *head.parameters()]
    optimiser = torch.optim.AdamW(parameters, lr=plan["lr"], weight_decay=0.05)
    total_steps = plan["epochs"] * plan["steps_per_epoch"]
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, plan["lr"], total_steps=total_steps)
    scaler = torch.amp.GradScaler(device(), enabled=device() == "cuda")
    patches = Patches(cubes, days, settings["vit"]["patch"], seed)
    generator = torch.Generator().manual_seed(seed)
    batch = plan["batch"]
    for epoch in range(plan["epochs"]):
        began, total, step = time.time(), 0.0, 0
        while step < plan["steps_per_epoch"]:
            try:
                x = torch.stack([torch.from_numpy(cubes.inputs(*_pick(patches))) for _ in range(batch)]).to(device())
                hidden_input, hidden = hide_blocks(x, channels, lags, plan["mask_ratio"], plan["block"], generator)
                values, seen = x[:, :channels], x[:, channels:2 * channels]
                with torch.autocast(device(), dtype=torch.float16, enabled=device() == "cuda"):
                    features, _ = encoder(hidden_input)
                    rebuilt = head(features)
                wanted = hidden & (seen > 0.5)  # hidden from the network, but observed
                loss = (((rebuilt.float() - values) ** 2) * wanted).sum() / wanted.sum().clamp(min=1)
                optimiser.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                scaler.step(optimiser)
                scaler.update()
                schedule.step()
                total += float(loss.detach())
                step += 1
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch == 1:
                    time.sleep(60)
                batch = max(batch // 2, 1)
                log(f"GPU memory full: batch reduced to {batch}")
        log(f"pretraining epoch {epoch + 1}: masked error {total / step:.4f} ({time.time() - began:.0f} s)")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in encoder.state_dict().items()}, path)
    return path


def _pick(patches: Patches) -> tuple:
    """A random (day, window) from the patch sampler."""
    day = patches.days[patches.rng.integers(len(patches.days))]
    r, c = patches.corners[patches.rng.integers(len(patches.corners))]
    return day, (int(r), int(c), patches.height, patches.width)
