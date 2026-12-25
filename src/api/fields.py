"""Every field the platform can show, looked up by variable, source and day.

A field is (depth, lat, lon) or (lat, lon) on the project grid, NaN where there is nothing. Fields
come from the processed stores, from the training climatology, or from a trained model.
"""

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import xarray as xr

from oceandata import process
from oceandata.domain import load_domain
from oceandata.masks import seafloor_mask
from oceandata.runner import DATA

PREDICTIONS = DATA / "predictions"


@dataclass(frozen=True)
class Layer:
    variable: str
    source: str
    label: str
    units: str
    has_depth: bool
    store: str | None = None  # processed store and variable name, when read directly
    name: str | None = None
    log10: bool = False  # stored as a logarithm


def _layer(variable, source, label, units, store=None, name=None, depth=True, log10=False) -> Layer:
    return Layer(variable, source, label, units, depth, store, name, log10)


LAYERS = [
    _layer("temperature", "aquadepth", "AquaDepth reconstruction", "°C"),
    _layer("temperature", "glorys", "GLORYS12 reanalysis", "°C", "glorys_thetao", "thetao"),
    _layer("temperature", "armor3d", "ARMOR3D", "°C", "armor3d_to", "to"),
    _layer("temperature", "climatology", "Climatology (training years)", "°C"),
    _layer("anomaly", "aquadepth", "AquaDepth anomaly", "°C"),
    _layer("anomaly", "glorys", "GLORYS12 anomaly", "°C"),
    _layer("salinity", "glorys", "GLORYS12 salinity", "psu", "glorys_so", "so"),
    _layer("salinity", "armor3d", "ARMOR3D salinity", "psu", "armor3d_so", "so"),
    _layer("chlorophyll", "bgc", "Biogeochemistry reanalysis", "mg/m³", "bgc_chl", "chl"),
    _layer("oxygen", "bgc", "Dissolved oxygen", "mmol/m³", "bgc_o2", "o2"),
    _layer("nitrate", "bgc", "Nitrate", "mmol/m³", "bgc_no3", "no3"),
    _layer("u", "glorys", "Eastward current (GLORYS12)", "m/s", "glorys_uo", "uo"),
    _layer("v", "glorys", "Northward current (GLORYS12)", "m/s", "glorys_vo", "vo"),
    _layer("u", "oscar", "Eastward surface current (OSCAR)", "m/s", "oscar", "u", depth=False),
    _layer("v", "oscar", "Northward surface current (OSCAR)", "m/s", "oscar", "v", depth=False),
    _layer("sst", "ostia", "Sea surface temperature (OSTIA)", "°C", "ostia", "sst", depth=False),
    _layer("sst", "mur", "Sea surface temperature (MUR)", "°C", "mur", "sst", depth=False),
    _layer("sss", "smos", "Sea surface salinity (SMOS)", "psu", "smos", "sss", depth=False),
    _layer("sss", "smap", "Sea surface salinity (SMAP)", "psu", "smap", "sss", depth=False),
    _layer("sea_level", "duacs", "Sea level anomaly", "m", "duacs", "sla", depth=False),
    _layer("wind_u", "ccmp", "Eastward wind (CCMP)", "m/s", "ccmp", "u10", depth=False),
    _layer("wind_v", "ccmp", "Northward wind (CCMP)", "m/s", "ccmp", "v10", depth=False),
    _layer("mixed_layer", "glorys", "Mixed layer depth (GLORYS12)", "m", "glorys_surface", "mlotst", depth=False),
    _layer("chlorophyll_surface", "satellite", "Satellite chlorophyll", "mg/m³", "ocean_colour", "logchl",
           depth=False, log10=True),
]
BY_KEY = {(layer.variable, layer.source): layer for layer in LAYERS}


class Fields:
    """Reads fields, remembering the most recent ones."""

    def __init__(self, keep: int = 48):
        self._cache: OrderedDict = OrderedDict()
        self._times: dict = {}
        self._keep = keep
        self._lock = threading.Lock()
        self._model = None
        self.providers: dict = {}  # extra (variable, source) -> function(day), added by other phases

    # -- which days exist --
    def _store_days(self, store: str) -> np.ndarray:
        folder = process.PROCESSED / store
        out = []
        for path in sorted(folder.glob("*.zarr")) if folder.exists() else []:
            key = (str(path), path.stat().st_mtime)
            if key not in self._times:
                with xr.open_zarr(path, consolidated=False) as ds:
                    self._times[key] = ds.time.values.astype("datetime64[D]")
            out.append(self._times[key])
        return np.concatenate(out) if out else np.array([], "datetime64[D]")

    def days(self, variable: str, source: str) -> np.ndarray:
        layer = BY_KEY[(variable, source)]
        if layer.store:
            return self._store_days(layer.store)
        if source == "climatology" or source == "glorys":
            return self._store_days("glorys_thetao")
        model = self.model()
        if model is None:
            return np.array([], "datetime64[D]")
        from aquadepth import data

        days = []
        for year in data.cached_years():
            path = data.CACHE / f"year_{year}.json"
            present = json.loads(path.read_text(encoding="utf-8"))["present"]
            if present:
                days.append(data.year_days(year))
        inputs = self._store_days("duacs")
        everything = np.concatenate(days) if days else np.array([], "datetime64[D]")
        return everything[np.isin(everything, inputs)] if inputs.size else everything

    def layers(self) -> list[dict]:
        out = []
        for layer in LAYERS:
            days = self.days(layer.variable, layer.source)
            if days.size:
                out.append({"variable": layer.variable, "source": layer.source, "label": layer.label,
                            "units": layer.units, "depth": layer.has_depth,
                            "first": str(days.min()), "last": str(days.max())})
        return out

    # -- reading --
    def model(self):
        """The default trained model, or None before one exists."""
        if self._model is None:
            from aquadepth import registry

            self._model = registry.default_model()
        return self._model

    def _from_store(self, store: str, name: str, day: np.datetime64) -> np.ndarray | None:
        path = process.store_path(store, int(str(day)[:4]))
        if not path.exists():
            return None
        with xr.open_zarr(path, consolidated=False) as ds:
            position = np.flatnonzero(ds.time.values.astype("datetime64[D]") == day)
            if position.size == 0 or name not in ds:
                return None
            return ds[name].isel(time=int(position[0])).values.astype("float32")

    def climatology(self, day: np.datetime64) -> np.ndarray | None:
        from aquadepth import data

        if not (data.CACHE / "stats.npz").exists():
            return None
        field = data.evaluate_cycle(data.statistics()["target_cycle"], np.array([day]))[0]
        field[~seafloor_mask()] = np.nan
        return field

    def _predicted(self, day: np.datetime64) -> np.ndarray | None:
        model = self.model()
        if model is None:
            return None
        stored = PREDICTIONS / model.variant / f"{str(day).replace('-', '')}.npz"
        if stored.exists():
            with np.load(stored) as found:
                return found["temperature"]
        try:
            cubes = model.cubes([int(str(day)[:4])])
        except RuntimeError:
            return None
        field = model.predictor(cubes)(day)
        if field is None:
            return None
        stored.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(stored, temperature=field.astype("float32"))
        return field

    def _build(self, variable: str, source: str, day: np.datetime64) -> np.ndarray | None:
        if (variable, source) in self.providers:
            return self.providers[(variable, source)](day)
        layer = BY_KEY[(variable, source)]
        if variable == "anomaly":
            temperature, normal = self.get("temperature", source, day), self.climatology(day)
            return None if temperature is None or normal is None else temperature - normal
        if source == "climatology":
            return self.climatology(day)
        if source == "aquadepth" and variable == "temperature":
            return self._predicted(day)
        if layer.store is None:
            return None
        field = self._from_store(layer.store, layer.name, day)
        if field is not None and layer.log10:
            field = 10.0**field
        return field

    def get(self, variable: str, source: str, day) -> np.ndarray | None:
        day = np.datetime64(day, "D")
        key = (variable, source, day)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        field = self._build(variable, source, day)
        if field is not None:
            with self._lock:
                self._cache[key] = field
                while len(self._cache) > self._keep:
                    self._cache.popitem(last=False)
        return field


def cell(lat: float, lon: float) -> tuple[int, int] | None:
    """Row and column of the grid cell that holds a position."""
    domain = load_domain()
    step = float(domain.lat[1] - domain.lat[0])
    i = int(np.floor((lat - (domain.lat[0] - step / 2)) / step))
    j = int(np.floor((lon - (domain.lon[0] - step / 2)) / step))
    if 0 <= i < domain.lat.size and 0 <= j < domain.lon.size:
        return i, j
    return None


def great_circle_km(lat0, lon0, lat1, lon1):
    lat0, lon0, lat1, lon1 = (np.radians(np.asarray(v, "float64")) for v in (lat0, lon0, lat1, lon1))
    a = np.sin((lat1 - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat1) * np.sin((lon1 - lon0) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))
