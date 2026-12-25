"""What a cyclone did to the ocean beneath it (IBTrACS tracks)."""

import numpy as np
import pandas as pd

from oceandata import db
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceantime import products

# India Meteorological Department classes, by sustained wind in knots
CLASSES = ((120, "Super cyclonic storm"), (90, "Extremely severe cyclonic storm"),
           (64, "Very severe cyclonic storm"), (48, "Severe cyclonic storm"), (34, "Cyclonic storm"),
           (28, "Deep depression"), (17, "Depression"), (0, "Low pressure area"))


def classify(wind_kt: float) -> str:
    if not np.isfinite(wind_kt):
        return "unclassified"
    return next(name for limit, name in CLASSES if wind_kt >= limit)


def storms(tracks: pd.DataFrame | None = None, first: int = 1993, minimum_kt: float = 34) -> pd.DataFrame:
    """One row per storm that reached cyclonic strength and crossed the project area."""
    tracks = db.read_cyclones() if tracks is None else tracks
    domain = load_domain()
    inside = tracks[tracks.lat.between(domain.lat[0], domain.lat[-1])
                    & tracks.lon.between(domain.lon[0], domain.lon[-1]) & (tracks.time.dt.year >= first)]
    found = inside.groupby("sid").agg(name=("name", "first"), start=("time", "min"), end=("time", "max"),
                                      max_wind_kt=("wind_kt", "max"))
    found = found[found.max_wind_kt >= minimum_kt]
    found["class"] = [classify(w) for w in found.max_wind_kt]
    return found.sort_values("start").reset_index()


def track(sid: str, tracks: pd.DataFrame | None = None) -> pd.DataFrame:
    tracks = db.read_cyclones() if tracks is None else tracks
    chosen = tracks[tracks.sid == sid].sort_values("time")
    if not len(chosen):
        raise KeyError(f"no storm {sid}")
    return chosen.reset_index(drop=True)


def footprint(path: pd.DataFrame, radius_km: float = 200) -> tuple[np.ndarray, np.ndarray]:
    """Cells within `radius_km` of the track, and the day the storm was closest to each."""
    domain = load_domain()
    lat, lon = np.meshgrid(np.radians(domain.lat), np.radians(domain.lon), indexing="ij")
    best = np.full(lat.shape, np.inf)
    day = np.full(lat.shape, np.datetime64("NaT"), "datetime64[D]")
    for point in path.itertuples():
        a, b = np.radians(point.lat), np.radians(point.lon)
        h = np.sin((lat - a) / 2) ** 2 + np.cos(lat) * np.cos(a) * np.sin((lon - b) / 2) ** 2
        distance = 2 * 6371.0 * np.arcsin(np.sqrt(h))
        closer = distance < best
        best[closer] = distance[closer]
        day[closer] = np.datetime64(point.time, "D")
    mask = (best <= radius_km) & seafloor_mask()[0]
    day[~mask] = np.datetime64("NaT")
    return mask, day


def impact(get, path: pd.DataFrame, radius_km: float = 200, before: tuple = (10, 3),
           after: tuple = (1, 7)) -> dict:
    """Change under the track: mean of days after its passing minus mean of days before.

    `get(day) -> (depth, lat, lon)` temperature or None.
    """
    mask, passed = footprint(path, radius_km)
    names = ("tchp", "d26", "ohc300")
    maps = {key: np.full(mask.shape, np.nan, "float32")
            for key in ("sst_change", "subsurface_change_100m", "tchp_before",
                        *[f"{n}_change" for n in names])}
    hundred = load_domain().depths_m.index(100)

    def average(days) -> np.ndarray | None:
        fields = [f for f in (get(d) for d in days) if f is not None]
        return np.mean(fields, axis=0) if fields else None

    for day in np.unique(passed[mask]):
        earlier = average([day - k for k in range(before[1], before[0] + 1)])
        later = average([day + k for k in range(after[0], after[1] + 1)])
        if earlier is None or later is None:
            continue
        cells = mask & (passed == day)
        old, new = products.compute(earlier, names=names), products.compute(later, names=names)
        maps["sst_change"][cells] = (later[0] - earlier[0])[cells]
        maps["subsurface_change_100m"][cells] = (later[hundred] - earlier[hundred])[cells]
        maps["tchp_before"][cells] = old["tchp"][cells]
        for n in names:
            maps[f"{n}_change"][cells] = (new[n] - old[n])[cells]
    covered = np.isfinite(maps["sst_change"])
    mean = lambda key: float(np.nanmean(maps[key][covered])) if covered.any() else float("nan")
    summary = {"cells": int(covered.sum()), "mean_sst_change": mean("sst_change"),
               "strongest_cooling": float(np.nanmin(maps["sst_change"])) if covered.any() else float("nan"),
               "mean_tchp_before": mean("tchp_before"), "mean_tchp_change": mean("tchp_change"),
               "mean_ohc300_change": mean("ohc300_change")}
    return {"maps": maps, "summary": summary, "footprint": mask}


def replay(path: pd.DataFrame, before: int = 5, after: int = 7) -> list[dict]:
    """The days to play back, each with where the storm was at its strongest that day."""
    days = path.time.to_numpy().astype("datetime64[D]")
    out = []
    for day in np.arange(days.min() - before, days.max() + after + 1):
        here = path[days == day]
        frame = {"date": str(day), "position": None}
        if len(here):
            worst = here.loc[here.wind_kt.fillna(0).idxmax()]
            wind = float(worst.wind_kt) if np.isfinite(worst.wind_kt) else None
            frame["position"] = {"lat": float(worst.lat), "lon": float(worst.lon), "wind_kt": wind,
                                 "class": classify(worst.wind_kt)}
        out.append(frame)
    return out
