"""Further quantities the same network can reconstruct: salinity and chlorophyll (Phase 12).

Each has its own climatology and spread from the training years and its own yearly cubes of
anomalies; the inputs are the ones already prepared. Chlorophyll is handled as its logarithm,
because it spans orders of magnitude.
"""

import hashlib
import json

import numpy as np

from aquadepth import data
from oceandata import process
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask

FLOOR = 1e-3  # mg/m3, smallest chlorophyll that is told apart


def settings(name: str) -> dict:
    found = data.config().get("targets", {}).get(name)
    if found is None:
        raise ValueError(f"unknown target {name!r}")
    return found


def year_field(name: str, year: int) -> np.ndarray | None:
    """(days, depth, lat, lon) of one quantity on the project grid, or None without a store."""
    spec = settings(name)
    ds = process.open_year(spec["source"], year)
    if ds is None or spec["variable"] not in ds:
        return None
    with ds:
        days = ds.time.values.astype("datetime64[D]")
        values = ds[spec["variable"]].values.astype("float32")
    field = data._full_year(year, days, values)
    if spec.get("log10"):
        with np.errstate(invalid="ignore"):
            field = np.log10(np.maximum(field, FLOOR))
    field[:, ~seafloor_mask()] = np.nan
    return field


def stats_path(name: str):
    return data.CACHE / f"stats_{name}.npz"


def statistics(name: str) -> dict:
    with np.load(stats_path(name)) as stored:
        return dict(stored)


def meta_path(name: str):
    return data.CACHE / f"stats_{name}.json"


def fingerprint(name: str) -> str:
    """Changes when the training stores, the definition of the target or the climatology settings do."""
    spec = settings(name)
    paths = [(y, process.store_path(spec["source"], y)) for y in data.training_years()]
    stores = [f"{y}:{process.stored_fingerprint(p)}" for y, p in paths if p.exists()]
    text = "|".join(stores) + json.dumps(spec, sort_keys=True) + json.dumps(data.config()["climatology"])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def current(name: str) -> bool:
    if not (stats_path(name).exists() and meta_path(name).exists()):
        return False
    return json.loads(meta_path(name).read_text(encoding="utf-8"))["fingerprint"] == fingerprint(name)


def fitted_years(name: str) -> list[int]:
    return json.loads(meta_path(name).read_text(encoding="utf-8"))["years"]


def fit(name: str) -> list[int]:
    """Climatology and spread at every depth from the processed training years."""
    harmonics = data.config()["climatology"]
    domain = load_domain()
    shape = (len(domain.depths_m), domain.lat.size, domain.lon.size)
    equations = data.NormalEquations(shape, 1 + 2 * harmonics["harmonics"])
    used = []
    for year in data.training_years():
        field = year_field(name, year)
        if field is not None and np.isfinite(field).any():
            equations.add(data.harmonics(data.year_days(year), harmonics["harmonics"]), field)
            used.append(year)
    if not used:
        raise RuntimeError(f"no processed {name} data in the training years yet")
    cycle = equations.solve(harmonics["min_samples"])
    total, number = np.zeros(shape[0]), np.zeros(shape[0])
    for year in used:
        anomaly = year_field(name, year) - data.evaluate_cycle(cycle, data.year_days(year))
        total += np.nansum(anomaly**2, axis=(0, 2, 3))
        number += np.isfinite(anomaly).sum(axis=(0, 2, 3))
    data.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stats_path(name), cycle=cycle, std=np.sqrt(total / np.maximum(number, 1)).astype("float32"))
    meta_path(name).write_text(json.dumps({"years": used, "fingerprint": fingerprint(name)}), encoding="utf-8")
    return used


def cube_path(name: str, year: int):
    return data.CACHE / f"target_{name}_{year}.npy"


def prepare(name: str, years: list[int], log=print) -> list[int]:
    """Fit if the training data changed and write the anomaly cube of every year that has the store."""
    if not current(name):
        log(f"{name}: statistics from training years {fit(name)}")
    cycle = statistics(name)["cycle"]
    done = []
    for year in years:
        field = year_field(name, year)
        if field is None:
            continue
        np.save(cube_path(name, year), (field - data.evaluate_cycle(cycle, data.year_days(year))).astype("float16"))
        done.append(year)
    return done
