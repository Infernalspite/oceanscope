"""Score temperature fields against Argo floats, and against the reanalysis as a second reference.

A predictor is a function `day -> (depth, lat, lon)` temperature, or None when it has nothing for
the day. Every predictor is compared with the same observations, on cells and depths that are water.
"""

from collections.abc import Callable

import gsw
import numpy as np
import pandas as pd

from aquadepth import data
from modelmatch.metrics import Accumulator
from modelmatch.splits import load_splits
from oceandata import profiles
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask

Predictor = Callable[[np.datetime64], np.ndarray | None]


def argo_samples(split: str | tuple, sources=("argo",), scoring_only: bool = False) -> pd.DataFrame:
    """Profiles of a split that fall in a sea cell of the grid, with their cell and day."""
    first, last = load_splits()[split] if isinstance(split, str) else split
    table = profiles.load_profiles(sources, start=first, end=last)
    if table.empty:
        return table
    domain = load_domain()
    step = float(domain.lat[1] - domain.lat[0])
    table["i"] = np.floor((table.lat - (domain.lat[0] - step / 2)) / step).astype(int)
    table["j"] = np.floor((table.lon - (domain.lon[0] - step / 2)) / step).astype(int)
    inside = table.i.between(0, domain.lat.size - 1) & table.j.between(0, domain.lon.size - 1)
    table = table[inside]
    table = table[seafloor_mask()[0][table.i.to_numpy(), table.j.to_numpy()]]
    if scoring_only:
        table = table[table.scoring]
    table = table.assign(day=table.time.to_numpy().astype("datetime64[D]"))
    season = data.day_table(table.day.to_numpy()).season
    return table.assign(season=season.to_numpy(), year=table.time.dt.year).reset_index(drop=True)


def evaluate(predictor: Predictor, samples: pd.DataFrame) -> tuple[Accumulator, pd.DataFrame]:
    """Scores of one predictor, and the sampled predictions for the days it covers."""
    water = seafloor_mask()
    climatology = data.statistics()["target_cycle"]
    accumulator = Accumulator()
    kept = []
    observed = profiles.temperatures(samples)
    for day, group in samples.groupby("day"):
        field = predictor(np.datetime64(day, "D"))
        if field is None:
            continue
        rows, i, j = group.index.to_numpy(), group.i.to_numpy(), group.j.to_numpy()
        wet = water[:, i, j].T
        predicted = np.where(wet, field[:, i, j].T, np.nan)
        truth = np.where(wet, observed[rows], np.nan)
        normal = data.evaluate_cycle(climatology, np.array([day], "datetime64[D]"))[0][:, i, j].T
        labels = {"region": group.region.to_numpy(), "season": group.season.to_numpy(),
                  "year": group.year.to_numpy()}
        if "distance_bin" in group:
            labels["distance"] = group.distance_bin.to_numpy()
        accumulator.add_labelled(labels, predicted, truth, normal)
        kept.append(group.assign(**{f"p{z}": predicted[:, k] for k, z in enumerate(load_domain().depths_m)}))
    sampled = pd.concat(kept, ignore_index=True) if kept else samples.iloc[:0]
    return accumulator, sampled


def evaluate_grid(predictor: Predictor, days: np.ndarray, every: int = 5) -> Accumulator:
    """Scores against the reanalysis on every sea cell, on every `every`-th day."""
    target = data.config()["target"]
    water = seafloor_mask()
    climatology = data.statistics()["target_cycle"]
    accumulator = Accumulator()
    truth_of: dict[int, np.ndarray | None] = {}
    for day in days[::every]:
        year = int(str(day)[:4])
        if year not in truth_of:
            truth_of = {year: data._read(target["source"], target["variable"], year)}
        found = truth_of[year]
        field = predictor(day)
        if found is None or field is None:
            continue
        position = np.flatnonzero(found[0] == day)
        if position.size == 0:
            continue
        truth = np.where(water, found[1][position[0]], np.nan)
        normal = data.evaluate_cycle(climatology, np.array([day], "datetime64[D]"))[0]
        flat = [v.reshape(v.shape[0], -1).T for v in (np.where(water, field, np.nan), truth, normal)]
        accumulator.add("all", *flat)
    return accumulator


# ---------------------------------------------------------------- reference products
class Reference:
    """A gridded product read from its processed store, for scoring next to the models."""

    def __init__(self, source: str, variable: str, salinity: tuple | None = None):
        self.source, self.variable, self.salinity = source, variable, salinity
        self._year, self._data = None, None

    def __call__(self, day: np.datetime64) -> np.ndarray | None:
        year = int(str(day)[:4])
        if year != self._year:
            field = data._read(self.source, self.variable, year)
            salt = data._read(*self.salinity, year) if self.salinity else None
            self._year, self._data = year, (field, salt)
        field, salt = self._data
        if field is None:
            return None
        position = np.flatnonzero(field[0] == day)
        if position.size == 0:
            return None
        values = field[1][position[0]]
        if self.salinity is None:
            return values
        if salt is None or not (salt[0] == day).any():
            return None
        return to_potential(values, salt[1][np.flatnonzero(salt[0] == day)[0]])


def to_potential(temperature: np.ndarray, salinity: np.ndarray) -> np.ndarray:
    """In-situ temperature on the project grid turned into potential temperature."""
    domain = load_domain()
    depth = np.asarray(domain.depths_m, "float64")[:, None, None]
    lat = domain.lat[None, :, None]
    lon = domain.lon[None, None, :]
    pressure = gsw.p_from_z(-depth, lat)
    absolute = gsw.SA_from_SP(np.where(np.isfinite(salinity), salinity, 35.0), pressure, lon, lat)
    return gsw.pt0_from_t(absolute, temperature, pressure).astype("float32")


def references() -> dict[str, Predictor]:
    """The reanalysis the models learn from, and an existing reconstruction built from observations."""
    return {
        "glorys": Reference("glorys_thetao", "thetao"),
        "armor3d": Reference("armor3d_to", "to", salinity=("armor3d_so", "so")),
    }
