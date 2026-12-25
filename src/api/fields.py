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
# computed from the layers above: they appear once what they need exists
DERIVED = {"d20": "Depth of 20 °C", "d26": "Depth of 26 °C", "tchp": "Cyclone heat potential",
           "ohc300": "Heat content 0-300 m", "ild": "Isothermal layer depth", "mld": "Mixed layer depth",
           "thermocline": "Thermocline depth"}
UNITS = {"tchp": "kJ/cm²", "ohc300": "GJ/m²"}
for _source, _name in (("aquadepth", "AquaDepth"), ("glorys", "GLORYS12"), ("climatology", "climatology")):
    LAYERS += [_layer(key, _source, f"{label} ({_name})", UNITS.get(key, "m"), depth=False)
               for key, label in DERIVED.items() if key != "mld" or _source == "glorys"]
LAYERS += [_layer("uncertainty", "aquadepth", "Half-width of the 90% interval", "°C"),
           _layer("salinity", "aquadepth", "AquaDepth salinity", "psu"),
           _layer("chlorophyll", "aquadepth", "AquaDepth chlorophyll", "mg/m³")]
EXTENSIONS = ("salinity", "chlorophyll")  # reconstructed by their own models once trained
for _source, _name in (("aquadepth", "AquaDepth"), ("glorys", "GLORYS12")):
    LAYERS += [_layer("events", _source, f"Unusual conditions ({_name})", "status", depth=False),
               _layer("heatwave", _source, f"Marine heatwave category ({_name})", "category")]
BY_KEY = {(layer.variable, layer.source): layer for layer in LAYERS}


class Fields:
    """Reads fields, remembering the most recent ones."""

    def __init__(self, keep: int = 48):
        self._cache: OrderedDict = OrderedDict()
        self._times: dict = {}
        self._keep = keep
        self._lock = threading.Lock()
        self._model = None
        self._extensions: dict = {}
        self._analysis = None
        self._calibrated = None
        self.providers: dict = {}  # extra (variable, source) -> function(day), added by plug-ins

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
        nothing = np.array([], "datetime64[D]")
        if variable in DERIVED:
            days = self.days("temperature", source)
            return days if variable != "mld" else days[np.isin(days, self._store_days("glorys_so"))]
        if variable in EXTENSIONS and source == "aquadepth":
            return self.days("temperature", source) if self.extension(variable) is not None else nothing
        if variable == "uncertainty":
            return self.days("temperature", source) if self.calibrated() is not None else nothing
        if variable in ("events", "heatwave"):
            return self.days("temperature", source) if self.analysis() is not None else nothing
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

    def extension(self, name: str):
        """The trained salinity or chlorophyll model, or None."""
        from aquadepth import extensions

        if self._extensions.get(name) is None:
            self._extensions[name] = extensions.load(name)
        return self._extensions[name]

    def analysis(self):
        """The fitted anomaly detectors, or None before scripts/anomaly.py has run."""
        from oceananomaly import analysis, baseline

        if self._analysis is None and (baseline.FOLDER / "meta.json").exists():
            self._analysis = analysis.Analysis()
        return self._analysis

    def calibrated(self):
        """The calibrated uncertainty method, or None before scripts/uncertainty.py has run."""
        from aquadepth import uncertainty

        if self._calibrated is None:
            self._calibrated = uncertainty.load()
        return self._calibrated

    def interval(self, day: np.datetime64) -> dict | None:
        """{"centre", "low", "high"} of the AquaDepth estimate."""
        key = ("interval", "aquadepth", day)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        chosen = self.calibrated()
        found = None if chosen is None else chosen.field(day)
        if found is not None:
            with self._lock:
                self._cache[key] = found
        return found

    def unusual(self, source: str, day: np.datetime64, detector: str | None = None) -> dict | None:
        """What the detectors say about one day of one source."""
        from aquadepth import data
        from oceananomaly import series

        analysis = self.analysis()
        model = self.model()
        if analysis is None or (source == "aquadepth" and model is None):
            return None
        key = ("unusual", source, day, detector)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        read = series.reanalysis if source == "glorys" else series.reconstruction(model)
        width = None
        if source == "aquadepth" and (interval := self.interval(day)) is not None:
            width = (interval["high"] - interval["low"]) / 2
        try:
            year = int(str(day)[:4])
            cubes = data.Cubes([year]) if year in data.cached_years() else None
            found = analysis.day(day, read, detector, width, cubes)
        except LookupError:
            return None
        with self._lock:
            self._cache[key] = found
            while len(self._cache) > self._keep:
                self._cache.popitem(last=False)
        return found

    def _computed(self, variable: str, source: str, day: np.datetime64) -> np.ndarray | None:
        """Layers that are worked out from others."""
        if variable == "uncertainty":
            found = self.interval(day)
            return None if found is None else ((found["high"] - found["low"]) / 2).astype("float32")
        if variable in ("events", "heatwave"):
            found = self.unusual(source, day)
            return None if found is None else found["status" if variable == "events" else "heatwave"]
        from oceantime import products

        temperature = self.get("temperature", source, day)
        salinity = self.get("salinity", "glorys", day) if variable == "mld" else None
        if temperature is None or (variable == "mld" and salinity is None):
            return None
        return products.compute(temperature, salinity, names=[variable])[variable]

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
        from aquadepth import predictions

        model = self.model()
        return None if model is None else predictions.temperature(model, day)

    def _build(self, variable: str, source: str, day: np.datetime64) -> np.ndarray | None:
        if (variable, source) in self.providers:
            return self.providers[(variable, source)](day)
        layer = BY_KEY[(variable, source)]
        if variable in EXTENSIONS and source == "aquadepth":
            from aquadepth import predictions

            model = self.extension(variable)
            found = None if model is None else predictions.temperature(model, day)
            if found is not None and variable == "chlorophyll":
                found = (10.0**found).astype("float32")
            return found
        if variable in DERIVED or variable in ("uncertainty", "events", "heatwave"):
            return self._computed(variable, source, day)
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
