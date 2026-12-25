"""Daily temperature anomalies from a source, as the detectors want them."""

import numpy as np

from aquadepth import data, predictions
from oceandata.domain import load_domain


def _empty(count: int) -> np.ndarray:
    domain = load_domain()
    return np.full((count, len(domain.depths_m), domain.lat.size, domain.lon.size), np.nan, "float32")


def reanalysis(days: np.ndarray) -> np.ndarray:
    """(day, depth, lat, lon) GLORYS anomalies; NaN on days that are not prepared."""
    days = np.asarray(days, "datetime64[D]")
    out = _empty(len(days))
    years = days.astype("datetime64[Y]").astype(int) + 1970
    for year in np.unique(years):
        if int(year) not in data.cached_years():
            continue
        cubes = data.Cubes([int(year)])
        for k in np.flatnonzero(years == year):
            out[k] = cubes.target(days[k])
    return out


def reconstruction(model):
    """A function like `reanalysis` for a model's own estimate."""

    def read(days: np.ndarray) -> np.ndarray:
        days = np.asarray(days, "datetime64[D]")
        out = _empty(len(days))
        climatology = data.statistics()["target_cycle"]
        for k, day in enumerate(days):
            field = predictions.temperature(model, day)
            if field is not None:
                out[k] = field - data.evaluate_cycle(climatology, np.array([day]))[0]
        return out

    return read
