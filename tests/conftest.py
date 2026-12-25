"""A small synthetic ocean for testing the model code without any downloaded data.

The grid is 12 x 16 cells with one row of land. Temperature below the surface depends on the surface
temperature and sea level anomalies, so a model that learns anything must beat the climatology.
"""

import shutil
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from oceandata.domain import Domain, load_domain

ROWS, COLUMNS = 12, 16
YEARS = (2010, 2011, 2021)


def small_domain() -> Domain:
    return Domain(lat=10.125 + 0.25 * np.arange(ROWS), lon=60.125 + 0.25 * np.arange(COLUMNS),
                  depths_m=load_domain().depths_m)


def small_water() -> np.ndarray:
    water = np.ones((15, ROWS, COLUMNS), bool)
    water[:, 0] = False  # a coast
    water[12:, 1] = False  # a shelf
    return water


def _smooth_noise(rng, days: int) -> np.ndarray:
    """Noise that persists for a few days and a few cells."""
    coarse = rng.standard_normal((days // 5 + 2, 4, 5))
    t = np.linspace(0, coarse.shape[0] - 1.001, days)
    y = np.linspace(0, 2.999, ROWS)
    x = np.linspace(0, 3.999, COLUMNS)
    out = coarse
    for axis, points in enumerate((t, y, x)):
        low = points.astype(int)
        weight = (points - low).reshape([-1 if a == axis else 1 for a in range(3)])
        out = np.take(out, low, axis=axis) * (1 - weight) + np.take(out, low + 1, axis=axis) * weight
    return out


def synthetic_year(year: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed + year)
    days = np.arange(f"{year}-01-01", f"{year + 1}-01-01", dtype="datetime64[D]")
    season = np.cos(2 * np.pi * np.arange(days.size) / 365.25)[:, None, None]
    a, b = _smooth_noise(rng, days.size), _smooth_noise(rng, days.size)
    depth = np.asarray(load_domain().depths_m, "float64")[None, :, None, None]
    profile = 8 + 20 * np.exp(-depth / 200)
    thetao = (profile + 2 * season[:, None] * np.exp(-depth / 80) + 1.2 * a[:, None] * np.exp(-depth / 60)
              + 1.5 * b[:, None] * np.exp(-((depth - 100) / 100) ** 2))
    water = small_water()
    thetao = np.where(water[None], thetao, np.nan)
    sst = np.where(water[0], 28 + 2 * season + 1.2 * a, np.nan)
    sla = np.where(water[0], 0.08 * b, np.nan)
    return {"days": days, "thetao": thetao.astype("float32"), "sst": sst.astype("float32"),
            "sla": sla.astype("float32")}


@dataclass
class World:
    root: object
    fields: dict
    profiles: pd.DataFrame
    config: dict

    def store(self, source: str, year: int, variables: dict) -> None:
        from oceandata import process

        domain = small_domain()
        data = self.fields[year]
        coords = {"time": data["days"].astype("datetime64[ns]"), "lat": domain.lat, "lon": domain.lon}
        arrays = {}
        for name, values in variables.items():
            dims = ("time", "depth", "lat", "lon") if values.ndim == 4 else ("time", "lat", "lon")
            arrays[name] = (dims, values)
        if any(v.ndim == 4 for v in variables.values()):
            coords["depth"] = np.asarray(domain.depths_m, "float32")
        process.write_store(xr.Dataset(arrays, coords=coords), process.store_path(source, year),
                            f"synthetic-{np.nansum(next(iter(variables.values()))):.3f}")


def _profiles(fields: dict, seed: int = 1) -> pd.DataFrame:
    """A few hundred float profiles a year cut from the fields, with measurement noise."""
    rng = np.random.default_rng(seed)
    domain, water = small_domain(), small_water()
    rows = []
    for year, number in ((y, n) for y in YEARS for n in range(400)):
        data = fields[year]
        day = int(rng.integers(40, 360))
        i, j = int(rng.integers(1, ROWS)), int(rng.integers(0, COLUMNS))
        platform = str(2900000 + number % 25)
        t = data["thetao"][day, :, i, j] + rng.normal(0, 0.05, 15)
        t = np.where(water[:, i, j], t, np.nan)
        from oceandata import profiles

        row = {"source": "argo", "platform": platform, "cycle": number + 1000 * (year - 2010),
               "time": pd.Timestamp(data["days"][day]) + pd.Timedelta(hours=6),
               "lat": float(domain.lat[i]), "lon": float(domain.lon[j]), "mode": "D", "region": "arabian_sea",
               "scoring": profiles.scoring_float(platform), "max_depth": 1000.0, "has_salinity": True}
        row.update({f"t{z}": float(v) for z, v in zip(domain.depths_m, t)})
        row.update({f"s{z}": 35.0 for z in domain.depths_m})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def _point_project_at(patch: pytest.MonkeyPatch, ocean: World) -> None:
    """Redirect the project's folders, grid and inputs to the synthetic ocean."""
    from aquadepth import (
        baselines,
        continuous,
        correction,
        data,
        extensions,
        finetune,
        nets,
        predictions,
        targets,
        train,
        uncertainty,
    )
    from explain import attribution, consistency
    from explain import embedding as explorer
    from modelmatch import evaluate, experiment2, metrics, report
    from oceananomaly import analysis, detectors, series, structure
    from oceananomaly import baseline as normal
    from oceananomaly import evaluate as events
    from oceandata import indices, masks, process, profiles
    from oceantime import check, cyclones, derived, design, download, fisheries, history, products, reports

    root, table, config = ocean.root, ocean.profiles, ocean.config
    patch.setattr(process, "PROCESSED", root / "processed")
    patch.setattr(data, "CACHE", root / "cache")
    patch.setattr(predictions, "FOLDER", root / "predictions")
    patch.setattr(normal, "FOLDER", root / "anomaly")
    patch.setattr(baselines, "MODELS", root / "models")
    patch.setattr(data, "config", lambda: config)
    patch.setattr(report, "REPORTS", root / "reports")
    patch.setattr(data, "training_years", lambda: [2010, 2011])
    modules = (data, baselines, evaluate, metrics, masks, nets, train, finetune, correction, experiment2,
               uncertainty, attribution, consistency, normal, detectors, structure, events, series,
               check, cyclones, design, derived, download, fisheries, history, products, reports,
               targets, continuous, extensions)
    for module in modules:
        patch.setattr(module, "load_domain", small_domain, raising=False)
    for module in (data, baselines, evaluate, train, correction, uncertainty, explorer, normal, detectors,
                   structure, analysis, cyclones, design, fisheries, history, products, reports, targets, continuous):
        patch.setattr(module, "seafloor_mask", small_water)
    patch.setattr(masks, "seafloor_mask", small_water)
    months = pd.date_range("2009-01-15", "2023-12-15", freq="MS") + pd.Timedelta(days=14)
    wave = pd.Series(np.sin(np.arange(months.size) / 7), index=months)
    patch.setattr(indices, "oni", lambda: wave)
    patch.setattr(indices, "dmi", lambda: wave * 0.5)
    patch.setattr(indices, "bathymetry", lambda: np.full((ROWS, COLUMNS), 2000.0, "float32"))
    real_load = profiles.load_profiles

    def synthetic_floats(sources=("argo",), start=None, end=None, folder=None):
        if folder is not None:  # a test that brings its own tables reads them for real
            return real_load(sources, start, end, folder)
        wanted = (table.time >= pd.Timestamp(start or "1990-01-01")) & (
            table.time < pd.Timestamp(end or "2100-01-01") + pd.Timedelta(days=1))
        return table[wanted].reset_index(drop=True)

    patch.setattr(profiles, "load_profiles", synthetic_floats)


@pytest.fixture(scope="session")
def ocean(tmp_path_factory) -> World:
    """The synthetic ocean, written to disk once a session."""
    from aquadepth import data

    fields = {year: synthetic_year(year) for year in YEARS}
    config = {**data.config()}
    config["channels"] = {"sst": {"sources": [["ostia", "sst"]], "anomaly": True},
                          "sla": {"sources": [["duacs", "sla"]], "anomaly": True},
                          "wind_u": {"sources": [["ccmp", "u10"]], "anomaly": True}}
    config["climatology"] = {"harmonics": 2, "min_samples": 90}
    config["groups"] = {"sst": ["sst"], "sea_level": ["sla"], "winds": ["wind_u"]}

    result = World(tmp_path_factory.mktemp("ocean"), fields, _profiles(fields), config)
    with pytest.MonkeyPatch.context() as patch:
        _point_project_at(patch, result)
        for year in YEARS:
            result.store("glorys_thetao", year, {"thetao": fields[year]["thetao"]})
            result.store("ostia", year, {"sst": fields[year]["sst"]})
            result.store("duacs", year, {"sla": fields[year]["sla"]})
        data.statistics.cache_clear()
        data.prepare(list(YEARS), log=lambda *_: None)
    data.statistics.cache_clear()
    return result


@pytest.fixture(scope="module")
def world(ocean):
    """The synthetic ocean, with the project pointed at it while one test file runs.

    The redirection ends with the file, so the checks of real data that run later see the real folders.
    """
    from aquadepth import data

    with pytest.MonkeyPatch.context() as patch:
        _point_project_at(patch, ocean)
        # no test file sees the models and calibrations another one saved (this is the temporary folder)
        shutil.rmtree(ocean.root / "models", ignore_errors=True)
        data.statistics.cache_clear()
        yield ocean
    data.statistics.cache_clear()


@pytest.fixture(scope="module")
def cubes(world):
    from aquadepth import data

    return SimpleNamespace(train=data.Cubes([2010, 2011]), validation=data.Cubes([2021]))
