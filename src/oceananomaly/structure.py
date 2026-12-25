"""Unusual things about the thermal structure of a day, beyond a value being high or low."""

import numpy as np

from oceananomaly.baseline import Baseline
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceantime import derived

WARMING = (50, 200)  # metres: the layer that subsurface warming refers to
LIMIT = 2.0  # spreads of normal


def _month(day) -> int:
    return int(np.datetime64(day, "M").astype(int) % 12)


def _sea(values: np.ndarray) -> np.ndarray:
    return np.where(seafloor_mask()[0], values, np.nan)


def subsurface_warming(anomaly: np.ndarray, day, baseline: Baseline) -> dict:
    """Mean anomaly of the 50-200 m layer, and where it is both large and unusual."""
    levels = [k for k, z in enumerate(load_domain().depths_m) if WARMING[0] <= z <= WARMING[1]]
    z = baseline.z(anomaly[None], np.atleast_1d(day))[0]
    with np.errstate(invalid="ignore"):
        layer = anomaly[levels].mean(axis=0)
        flag = (z[levels].mean(axis=0) > LIMIT) & (layer > 0.5)
    return {"anomaly_c": _sea(layer), "flag": flag & seafloor_mask()[0]}


def thermocline(temperature: np.ndarray, day, baseline: Baseline) -> dict:
    """D20 against the month's normal, in metres and in spreads. Positive is deeper than normal."""
    month = _month(day)
    d20 = derived.isotherm_depth(temperature, 20.0)
    change = d20 - baseline.monthly["d20_mean"][month]
    spread = np.maximum(baseline.monthly["d20_std"][month], 3.0)
    with np.errstate(invalid="ignore"):
        score = change / spread
        flag = np.abs(score) > LIMIT
    return {"d20_change_m": _sea(change), "score": _sea(score), "flag": flag & seafloor_mask()[0]}


def unusual_gradients(temperature: np.ndarray, day, baseline: Baseline) -> dict:
    """Layers whose temperature step differs strongly from the month's normal, and new inversions."""
    month = _month(day)
    depths = np.asarray(load_domain().depths_m, "float64")
    gradient = np.diff(temperature, axis=0) / np.diff(depths)[:, None, None]
    normal, spread = baseline.monthly["gradient_mean"][month], baseline.monthly["gradient_std"][month]
    upper = depths[1:] <= 300
    with np.errstate(invalid="ignore"):
        score = np.abs(gradient - normal) / np.maximum(spread, 0.005)
        worst = np.fmax.reduce(score[upper], axis=0)
        # warming with depth where the month's normal profile cools: a barrier layer that is not usually there
        inversion = ((gradient > 0.02) & (normal < 0))[upper].any(axis=0)
        flag = worst > 3.0
    return {"score": _sea(worst), "flag": flag & seafloor_mask()[0], "new_inversion": inversion & seafloor_mask()[0]}


def departures(anomaly: np.ndarray, day, baseline: Baseline) -> np.ndarray:
    """(depth, lat, lon): +1 warmer than anything seen around this day, -1 colder, 0 otherwise."""
    day = np.atleast_1d(np.datetime64(day, "D"))
    with np.errstate(invalid="ignore"):
        high = anomaly > baseline.at("high", day)[0]
        low = anomaly < baseline.at("low", day)[0]
    return high.astype("int8") - low.astype("int8")
