"""What is normal: statistics of the temperature anomaly for every calendar day, from the training years.

For each cell, depth and day of the year: mean, spread, 90th and 10th percentile over an 11-day
window around that day in all the years, smoothed over 31 days (Hobday et al. 2016), plus the
highest and lowest value seen within 15 days. Monthly mean and spread of D20, D26 and of the
temperature change between levels describe the normal thermal structure.

The record used is GLORYS over the training years. It is shorter than the 30 years Hobday asks for,
so thresholds are less certain than for a standard climatology.
"""

import json
from pathlib import Path

import numpy as np

from aquadepth import data
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceandata.runner import DATA
from oceantime import derived

FOLDER = DATA / "anomaly"
POOL, SMOOTH, RECORDS = 5, 31, 15  # days either side, width of the smoothing, days either side
DAILY = ("mean", "std", "warm", "cold", "high", "low")
MONTH_STARTS = np.cumsum([0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30])


def day_of_year(days) -> np.ndarray:
    """0..365 on a leap-year calendar, so that 1 March is the same number in every year."""
    days = np.asarray(days, "datetime64[D]")
    month = days.astype("datetime64[M]")
    return MONTH_STARTS[month.astype(int) % 12] + (days - month.astype("datetime64[D]")).astype(int)


def circular_mean(values: np.ndarray, width: int) -> np.ndarray:
    """Running mean along the first axis, wrapping from the end of the year to the start."""
    half = width // 2
    padded = np.concatenate([values[-half:], values, values[:half]]).astype("float64")
    total = np.cumsum(np.concatenate([np.zeros((1, *values.shape[1:])), padded]), axis=0)
    return ((total[width:] - total[:-width]) / width).astype("float32")


def reanalysis_year(year: int) -> np.ndarray:
    """(day, depth, lat, lon) reanalysis anomalies of one year from the prepared cubes."""
    return data.Cubes([year]).target_of[year]


def _daily(years: list[int], folder: Path, log) -> None:
    water = seafloor_mask()
    calendar = np.concatenate([data.year_days(y) for y in years])
    position = day_of_year(calendar)
    fields = [reanalysis_year(y) for y in years]
    out = {name: np.lib.format.open_memmap(folder / f"{name}.npy", "w+", "float16", (366, *water.shape))
           for name in DAILY}
    for array in out.values():
        array[:] = np.nan
    for k in range(water.shape[0]):
        wet = water[k]
        series = np.concatenate([np.asarray(f[:, k], "float32")[:, wet] for f in fields])
        present = np.isfinite(series).any(axis=1)
        series, doy = series[present], position[present]
        quantile = np.nanquantile if np.isnan(series).any() else np.quantile
        stats = {name: np.zeros((366, series.shape[1]), "float32") for name in DAILY}
        for day in range(366):
            apart = np.minimum(np.abs(doy - day), 366 - np.abs(doy - day))
            pool = series[apart <= POOL]
            stats["mean"][day] = np.nanmean(pool, axis=0)
            stats["std"][day] = np.nanstd(pool, axis=0)
            stats["cold"][day], stats["warm"][day] = quantile(pool, [0.1, 0.9], axis=0)
            around = series[apart <= RECORDS]
            stats["high"][day], stats["low"][day] = np.nanmax(around, axis=0), np.nanmin(around, axis=0)
        for name in ("mean", "std", "warm", "cold"):
            stats[name] = circular_mean(stats[name], SMOOTH)
        for name, array in out.items():
            plane = np.full((366, *wet.shape), np.nan, "float32")
            plane[:, wet] = stats[name]
            array[:, k] = plane
        log(f"baseline: depth level {k + 1} of {water.shape[0]}")
    for array in out.values():
        array.flush()


def _monthly(years: list[int], folder: Path) -> None:
    """Mean and spread per calendar month of D20, D26 and the change between neighbouring levels."""
    depths = np.asarray(load_domain().depths_m, "float64")
    climatology = data.statistics()["target_cycle"]
    sums: dict[str, np.ndarray] = {}

    def add(name: str, month: int, values: np.ndarray) -> None:
        if name not in sums:
            sums[name] = np.zeros((3, 12, *values.shape[1:]))
        found = np.isfinite(values)
        clean = np.where(found, values, 0.0)
        sums[name][0, month] += found.sum(axis=0)
        sums[name][1, month] += clean.sum(axis=0)
        sums[name][2, month] += (clean**2).sum(axis=0)

    for year in years:
        days, field = data.year_days(year), reanalysis_year(year)
        months = days.astype("datetime64[M]").astype(int) % 12
        for month in range(12):
            chosen = np.flatnonzero(months == month)
            temperature = (np.asarray(field[chosen], "float32")
                           + data.evaluate_cycle(climatology, days[chosen]))
            columns = np.moveaxis(temperature, 1, 0)  # depth first
            add("d20", month, derived.isotherm_depth(columns, 20.0))
            add("d26", month, derived.isotherm_depth(columns, 26.0))
            add("gradient", month, np.diff(temperature, axis=1) / np.diff(depths)[:, None, None])
    result = {}
    for name, (count, total, squares) in sums.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / count
            result[f"{name}_mean"] = mean.astype("float32")
            result[f"{name}_std"] = np.sqrt(np.maximum(squares / count - mean**2, 0)).astype("float32")
    np.savez_compressed(folder / "monthly.npz", **result)


def build(years: list[int] | None = None, folder: Path | None = None, log=print) -> "Baseline":
    folder = folder or FOLDER
    years = sorted(set(years or data.training_years()) & set(data.cached_years()))
    if not years:
        raise RuntimeError("no prepared training years for the baseline; run scripts/prepare.py")
    if set(years) - set(data.training_years()):
        raise ValueError("the baseline may only use training years")
    folder.mkdir(parents=True, exist_ok=True)
    _daily(years, folder, log)
    _monthly(years, folder)
    (folder / "meta.json").write_text(json.dumps({"years": years, "source": "glorys"}), encoding="utf-8")
    return Baseline(folder)


class Baseline:
    def __init__(self, folder: Path | None = None):
        folder = folder or FOLDER
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self._daily = {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in DAILY}
        with np.load(folder / "monthly.npz") as stored:
            self.monthly = dict(stored)

    def at(self, name: str, days) -> np.ndarray:
        """(day, depth, lat, lon) of one statistic."""
        return np.asarray(self._daily[name][day_of_year(np.atleast_1d(days))], "float32")

    def z(self, anomaly: np.ndarray, days) -> np.ndarray:
        """Departures from the normal of the day, in units of its spread."""
        return (anomaly - self.at("mean", days)) / np.maximum(self.at("std", days), 0.1)
