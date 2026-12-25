"""Plug-in readers for files a user brings: NetCDF grids and delimited text profiles.

A reader is a class with `suffixes` and `read(path) -> Upload`. The two built-in readers are
registered below. A Python file placed in the `plugins/` folder can add more:

    from oceandata.readers import Upload, register

    @register
    class MyFormat:
        suffixes = (".xyz",)

        def read(self, path):
            return Upload("profiles", profiles=...)

Plug-ins are code and run with the service's rights, so only its operator should add them.
"""

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from oceandata.runner import ROOT

PLUGINS = ROOT / "plugins"
NAMES = {
    "lat": ("lat", "latitude", "nav_lat"),
    "lon": ("lon", "longitude", "nav_lon"),
    "depth": ("depth", "deptht", "lev", "level", "pressure", "pres", "depth_m"),
    "time": ("time", "juld", "date", "datetime"),
    "platform": ("platform", "station", "float", "wmo", "cruise", "id"),
}


@dataclass
class Upload:
    kind: str  # "grid" (a Dataset on time, depth, lat, lon) or "profiles" (one row per measurement)
    grid: xr.Dataset | None = None
    profiles: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)


READERS: list = []


def register(reader: type) -> type:
    READERS.insert(0, reader())  # a later registration wins over a built-in one
    return reader


def suffixes() -> list[str]:
    return sorted({s for r in READERS for s in r.suffixes})


def reader_for(name: str):
    suffix = Path(name).suffix.lower()
    for reader in READERS:
        if suffix in reader.suffixes:
            return reader
    raise ValueError(f"no reader for '{suffix}' files; known: {', '.join(suffixes())}")


def _find(names, kind: str) -> str | None:
    lower = {str(n).lower(): n for n in names}
    return next((lower[c] for c in NAMES[kind] if c in lower), None)


@register
class NetCDFReader:
    suffixes = (".nc", ".nc4", ".cdf")

    def read(self, path: Path) -> Upload:
        with xr.open_dataset(path) as opened:
            ds = opened.load()
        found = {kind: _find([*ds.coords, *ds.dims], kind) for kind in ("lat", "lon", "depth", "time")}
        lat, lon = found["lat"], found["lon"]
        if lat is None or lon is None or ds[lat].ndim != 1 or ds[lon].ndim != 1:
            raise ValueError("a grid needs one-dimensional latitude and longitude coordinates")
        rename = {name: kind for kind, name in found.items() if name is not None and name != kind}
        ds = ds.rename({k: v for k, v in rename.items() if k in ds.variables or k in ds.dims})
        kept, notes = {}, []
        for name, values in ds.data_vars.items():
            if not {"lat", "lon"} <= set(values.dims) or not np.issubdtype(values.dtype, np.number):
                continue
            extra = [d for d in values.dims if d not in ("time", "depth", "lat", "lon")]
            if extra:
                values = values.isel({d: 0 for d in extra})
                notes.append(f"{name}: only the first {', '.join(extra)} is used")
            order = [d for d in ("time", "depth", "lat", "lon") if d in values.dims]
            kept[str(name)] = values.transpose(*order)
        if not kept:
            raise ValueError("no numeric variable on the latitude-longitude grid")
        grid = xr.Dataset(kept).sortby(["lat", "lon"])
        return Upload("grid", grid=grid, notes=notes)


@register
class TextReader:
    suffixes = (".csv", ".txt", ".tsv", ".dat")

    def read(self, path: Path) -> Upload:
        table = pd.read_csv(path, sep=None, engine="python", comment="#", skipinitialspace=True)
        columns = {kind: _find(table.columns, kind) for kind in NAMES}
        if columns["lat"] is None or columns["lon"] is None:
            raise ValueError("a text file needs latitude and longitude columns with a header line")
        out = pd.DataFrame({"lat": pd.to_numeric(table[columns["lat"]], errors="coerce"),
                            "lon": pd.to_numeric(table[columns["lon"]], errors="coerce")})
        depth = columns["depth"]
        out["depth"] = pd.to_numeric(table[depth], errors="coerce") if depth else 0.0
        moment = columns["time"]
        out["time"] = pd.to_datetime(table[moment], errors="coerce", format="mixed") if moment else pd.NaT
        platform = columns["platform"]
        out["platform"] = (table[platform].astype(str) if platform else
                           (out.lat.round(3).astype(str) + " " + out.lon.round(3).astype(str)))
        used = set(columns.values())
        for name in table.columns:
            if name not in used:
                values = pd.to_numeric(table[name], errors="coerce")
                if values.notna().any():
                    out[str(name)] = values
        if out.shape[1] <= 5:
            raise ValueError("no numeric measurement column besides position, depth and time")
        out = out.dropna(subset=["lat", "lon"])
        return Upload("profiles", profiles=out.reset_index(drop=True))


def load_plugins(folder: Path | None = None) -> list[str]:
    """Import every module of the plug-in folder; returns their names."""
    folder = folder or PLUGINS
    loaded = []
    for path in sorted(folder.glob("*.py")) if folder.exists() else []:
        spec = importlib.util.spec_from_file_location(f"oceanscope_plugin_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded.append(path.stem)
    return loaded
