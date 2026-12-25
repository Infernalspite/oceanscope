"""Change through time: regional series, one monsoon season against another, thermal structure.

Every function takes `get(day) -> (depth, lat, lon) temperature or None`, so it works on any source.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from aquadepth import data
from oceandata.domain import load_domain
from oceandata.masks import REGIONS, inside_north_indian, region_grid, seafloor_mask
from oceantime import products

Getter = Callable[[np.datetime64], np.ndarray | None]
ALL = "north_indian"


def region_mask(region: str) -> np.ndarray:
    """(lat, lon) sea cells of one region, or of the whole North Indian Ocean."""
    sea = seafloor_mask()[0]
    if region == ALL:
        return sea & inside_north_indian()
    if region not in REGIONS:
        raise ValueError(f"unknown region {region!r}; one of {[ALL, *REGIONS]}")
    return sea & (region_grid() == REGIONS.index(region))


def area_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean over the cells of `mask` (..., lat, lon), weighted by their area."""
    weights = np.cos(np.radians(load_domain().lat))[:, None] * mask
    found = np.isfinite(values)
    total = np.where(found, values, 0.0) * weights
    with np.errstate(invalid="ignore", divide="ignore"):
        return total.sum(axis=(-2, -1)) / (found * weights).sum(axis=(-2, -1))


def quantity(field: np.ndarray, name: str, depth: int = 0) -> np.ndarray:
    """One map from a temperature field: a derived product, or temperature at a depth."""
    if name == "temperature":
        return field[load_domain().depths_m.index(depth)]
    return products.compute(field, names=[name])[name]


def series(get: Getter, days: np.ndarray, region: str, name: str = "temperature", depth: int = 0) -> pd.DataFrame:
    """One value per day: the regional mean of a quantity."""
    mask = region_mask(region)
    rows = []
    for day in days:
        field = get(day)
        if field is not None:
            rows.append((day, float(area_mean(quantity(field, name, depth), mask))))
    return pd.DataFrame(rows, columns=["day", "value"])


def seasons(get: Getter, normal: Getter, years: list[int], region: str, name: str = "temperature",
            depth: int = 0, every: int = 5) -> pd.DataFrame:
    """Each monsoon season of each year: the regional mean and its difference from normal."""
    mask = region_mask(region)
    rows = []
    for year in years:
        days = data.year_days(year)[::every]
        labels = data.day_table(days).season.to_numpy()
        for season in pd.unique(labels):
            values, usual = [], []
            for day in days[labels == season]:
                field, reference = get(day), normal(day)
                if field is None or reference is None:
                    continue
                values.append(area_mean(quantity(field, name, depth), mask))
                usual.append(area_mean(quantity(reference, name, depth), mask))
            if values:
                rows.append({"year": year, "season": season, "value": float(np.nanmean(values)),
                             "anomaly": float(np.nanmean(values) - np.nanmean(usual)), "days": len(values)})
    return pd.DataFrame(rows)


def mean_field(get: Getter, days: np.ndarray) -> np.ndarray | None:
    """Average temperature field over the days that exist."""
    total, count = None, None
    for day in days:
        field = get(day)
        if field is None:
            continue
        found = np.isfinite(field)
        if total is None:
            total, count = np.zeros(field.shape), np.zeros(field.shape)
        total += np.where(found, field, 0.0)
        count += found
    if total is None:
        return None
    with np.errstate(invalid="ignore"):
        return (total / count).astype("float32")


def compare(get: Getter, first: tuple, second: tuple, every: int = 1) -> np.ndarray | None:
    """Mean of the second period minus mean of the first, at every depth and cell."""
    means = [mean_field(get, np.arange(np.datetime64(a, "D"), np.datetime64(b, "D") + 1)[::every])
             for a, b in (first, second)]
    return None if any(m is None for m in means) else means[1] - means[0]


def mean_profile(get: Getter, days: np.ndarray, region: str) -> np.ndarray | None:
    """(depth,) regional mean temperature profile over a period."""
    field = mean_field(get, days)
    return None if field is None else area_mean(field, region_mask(region))
