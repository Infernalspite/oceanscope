"""How far to trust each value: intervals from three methods, calibrated on floats.

Every method gives a centre and a lower and upper value for each cell and depth. Split conformal
calibration on the 2022 floats then widens or narrows them, separately for each depth and basin, so
that a 90% interval really holds about 90% of observations. The calibration is checked on floats of
a year it did not see.
"""

import json

import numpy as np
import pandas as pd
import torch

from aquadepth import baselines, data, registry
from aquadepth.train import device
from modelmatch import evaluate
from oceandata import profiles
from oceandata.domain import load_domain
from oceandata.masks import REGIONS, region_grid, seafloor_mask

Z90 = 1.6449  # half-width of a 90% normal interval, in standard deviations
FLOOR = 0.05  # degrees C: no interval is claimed to be tighter than this
MIN_SAMPLES = 40  # fewer calibration values than this and the basin borrows from all basins


class Ensemble(baselines.Model):
    """Several models trained alike from different random starts. Their mean is an estimate of its
    own, scored like any model; where they disagree, they are unsure."""

    name = "ensemble"
    mode = "scaled"

    def __init__(self, members: list):
        self.members = members

    def cubes(self, years: list[int]) -> data.Cubes:
        return self.members[0].cubes(years)

    def fields(self, cubes: data.Cubes, day) -> np.ndarray:
        """(member, depth, lat, lon) anomalies."""
        return np.stack([m.anomaly(cubes, day) for m in self.members])

    def anomaly(self, cubes: data.Cubes, day) -> np.ndarray:
        return self.fields(cubes, day).mean(axis=0)

    def predict(self, cubes: data.Cubes, day) -> tuple:
        fields = self.fields(cubes, day)
        centre = fields.mean(axis=0) + cubes.climatology([day])[0]
        half = Z90 * np.maximum(fields.std(axis=0), FLOOR)
        return centre, centre - half, centre + half


class MonteCarloDropout:
    """One model with dropout kept on: the spread of many passes."""

    name = "dropout"
    mode = "scaled"

    def __init__(self, model, passes: int = 30):
        self.model, self.passes = model, passes

    def cubes(self, years: list[int]) -> data.Cubes:
        return self.model.cubes(years)

    def predict(self, cubes: data.Cubes, day) -> tuple:
        network = self.model.network.to(device()).eval()
        for module in network.modules():
            if isinstance(module, (torch.nn.Dropout, torch.nn.Dropout2d)):
                module.train()
        x = torch.from_numpy(cubes.inputs(day))[None].to(device())
        torch.manual_seed(int(np.datetime64(day, "D").astype("int64")))
        with torch.no_grad(), torch.autocast(device(), dtype=torch.float16, enabled=device() == "cuda"):
            passes = torch.stack([network(x)[0].float() for _ in range(self.passes)])
        network.eval()
        fields = passes.cpu().numpy() * self.model.scale[None, :, None, None]
        fields[:, ~seafloor_mask()] = np.nan
        centre = fields.mean(axis=0) + cubes.climatology([day])[0]
        half = Z90 * np.maximum(fields.std(axis=0), FLOOR)
        return centre, centre - half, centre + half


class Quantiles:
    """A network trained to output the 5th, 50th and 95th percentile."""

    name = "quantiles"
    mode = "additive"

    def __init__(self, model):
        self.model = model

    def cubes(self, years: list[int]) -> data.Cubes:
        return self.model.cubes(years)

    def predict(self, cubes: data.Cubes, day) -> tuple:
        out = self.model.forward_day(cubes, day).numpy() * self.model.scale[:, None, None, None]
        out = np.sort(out, axis=1)  # the quantiles must not cross
        out = np.where(seafloor_mask()[:, None], out, np.nan)
        normal = cubes.climatology([day])[0]
        return out[:, 1] + normal, out[:, 0] + normal, out[:, 2] + normal


# ---------------------------------------------------------------- sampling at floats
def at_floats(method, samples: pd.DataFrame) -> pd.DataFrame:
    """Centre, bounds and observation at every profile and depth, as a long table."""
    cubes = method.cubes(sorted({int(y) for y in samples.year}))
    available = set(cubes.days(require_target=False).tolist())
    observed = profiles.temperatures(samples)
    water = seafloor_mask()
    depths = np.asarray(load_domain().depths_m)
    parts = []
    for day, group in samples.groupby("day"):
        if pd.Timestamp(day).date() not in available:
            continue
        i, j = group.i.to_numpy(), group.j.to_numpy()
        centre, low, high = (np.where(water, v, np.nan)[:, i, j].T for v in method.predict(cubes, day))
        truth = observed[group.index.to_numpy()]
        count = len(group)
        parts.append(pd.DataFrame({
            "depth": np.tile(depths, count), "region": np.repeat(group.region.to_numpy(), depths.size),
            "centre": centre.ravel(), "low": low.ravel(), "high": high.ravel(), "observed": truth.ravel(),
            "scoring": np.repeat(group.scoring.to_numpy(), depths.size),
        }))
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return table.dropna(subset=["centre", "observed"]) if len(table) else table


# ---------------------------------------------------------------- conformal calibration
def scores(table: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "additive":
        return np.maximum(table.low - table.observed, table.observed - table.high).to_numpy()
    half = ((table.high - table.low) / 2).clip(lower=FLOOR)
    return (np.abs(table.observed - table.centre) / half).to_numpy()


def conformal_quantile(values: np.ndarray, coverage: float) -> float:
    """The value that a new score stays below with the wanted probability (split conformal)."""
    n = len(values)
    level = min(np.ceil((n + 1) * coverage) / n, 1.0)
    return float(np.quantile(values, level, method="higher"))


def calibrate(table: pd.DataFrame, mode: str, coverage: float = 0.9) -> dict:
    """{"depth|region": factor}; "depth|all" covers basins with too few floats."""
    table = table.assign(score=scores(table, mode))
    out = {}
    for depth, group in table.groupby("depth"):
        out[f"{depth}|all"] = conformal_quantile(group.score.to_numpy(), coverage)
        for region, part in group.groupby("region"):
            if len(part) >= MIN_SAMPLES:
                out[f"{depth}|{region}"] = conformal_quantile(part.score.to_numpy(), coverage)
    return out


def factors_for(calibration: dict, depths, regions) -> np.ndarray:
    """The factor of each (depth, region) pair, borrowing where a pair has none."""
    fallback = np.mean([v for k, v in calibration.items() if k.endswith("|all")])
    return np.array([calibration.get(f"{d}|{r}", calibration.get(f"{d}|all", fallback))
                     for d, r in zip(depths, regions)])


def apply(table: pd.DataFrame, calibration: dict, mode: str) -> pd.DataFrame:
    factor = factors_for(calibration, table.depth.to_numpy(), table.region.to_numpy())
    if mode == "additive":
        return table.assign(low=table.low - factor, high=table.high + factor)
    half = ((table.high - table.low) / 2).clip(lower=FLOOR) * factor
    return table.assign(low=table.centre - half, high=table.centre + half)


def coverage_table(table: pd.DataFrame) -> pd.DataFrame:
    """Share of observations inside the interval, and its mean width."""
    inside = table.assign(inside=(table.observed >= table.low) & (table.observed <= table.high),
                          width=table.high - table.low)
    rows = [{"group": "all", "n": len(inside), "coverage": inside.inside.mean(), "width": inside.width.mean()}]
    for column in ("depth", "region"):
        for value, part in inside.groupby(column):
            rows.append({"group": f"{column}:{value}", "n": len(part), "coverage": part.inside.mean(),
                         "width": part.width.mean()})
    return pd.DataFrame(rows)


def reliability(table: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Experiment 3: does a wider interval really mean a larger error?"""
    table = table.assign(half=(table.high - table.low) / 2, error=np.abs(table.observed - table.centre))
    table = table.assign(bin=pd.qcut(table.half.rank(method="first"), bins, labels=False))
    grouped = table.groupby("bin")
    return pd.DataFrame({"predicted_half_width": grouped.half.mean(),
                         "rmse": grouped.error.apply(lambda e: float(np.sqrt(np.mean(e**2)))),
                         "error_90th": grouped.error.quantile(0.9), "n": grouped.size()}).reset_index()


# ---------------------------------------------------------------- the chosen method, on a field
class Calibrated:
    """The method chosen by the experiment, with its calibration, applied to whole fields."""

    def __init__(self, method, calibration: dict):
        self.method, self.calibration = method, calibration

    def field(self, day) -> dict | None:
        """{"centre", "low", "high"} as (depth, lat, lon), or None when there is no input that day."""
        cubes = self.method.cubes([int(str(day)[:4])])
        if np.datetime64(day, "D") not in cubes.days(require_target=False):
            return None
        centre, low, high = self.method.predict(cubes, day)
        depths = np.asarray(load_domain().depths_m)
        names = np.asarray(REGIONS)[region_grid()]
        factor = np.stack([factors_for(self.calibration, np.full(names.size, d), names.ravel()).reshape(names.shape)
                           for d in depths]).astype("float32")
        if self.method.mode == "additive":
            low, high = low - factor, high + factor
        else:
            half = np.maximum((high - low) / 2, FLOOR) * factor
            low, high = centre - half, centre + half
        return {"centre": centre.astype("float32"), "low": low.astype("float32"), "high": high.astype("float32")}


def save(method_name: str, mode: str, calibration: dict, members: list[str], family: str) -> None:
    baselines.MODELS.mkdir(parents=True, exist_ok=True)
    (baselines.MODELS / "uncertainty.json").write_text(json.dumps(
        {"method": method_name, "mode": mode, "family": family, "members": members, "calibration": calibration}),
        encoding="utf-8")


def load() -> Calibrated | None:
    path = baselines.MODELS / "uncertainty.json"
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    members = [registry.load(stored["family"], file) for file in stored["members"]]
    if stored["method"] == "ensemble":
        method = Ensemble(members)
    elif stored["method"] == "dropout":
        method = MonteCarloDropout(members[0], data.config()["uncertainty"]["dropout_passes"])
    else:
        method = Quantiles(members[0])
    return Calibrated(method, stored["calibration"])


def float_samples(split: str) -> pd.DataFrame:
    return evaluate.argo_samples(split)
