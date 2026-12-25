"""Read the INCOIS grids that were downloaded (gridded Argo and its value-added products)."""

from pathlib import Path

import netCDF4
import numpy as np

from oceandata.runner import DATA

FOLDER = DATA / "raw" / "incois"
TEMPERATURE = (("incois_argo_10d_VAM", "TEMP"), ("incois_argo_mnt_VAM", "TEMP"),
               ("incois_argo_mnt_McCreary", "T_ANALYZED"), ("incois_argo_10day_McCreary", "T_ANALYZED"))
VALUE_ADDED = "incois_valueadded_products_datasets"


def _values(variable) -> np.ndarray:
    out = np.ma.filled(variable[:].astype("float32"), np.nan)
    out[~(np.abs(out) < 1e4)] = np.nan  # fill values that were not declared
    out[out <= -999] = np.nan
    return out


def read(dataset: str, names: tuple, folder: Path | None = None) -> dict | None:
    """{"time", "lat", "lon", "depth" or None, <name>: (time[, depth], lat, lon)} over all years."""
    files = sorted(((folder or FOLDER) / dataset).glob("*.nc"))
    parts: dict[str, list] = {n: [] for n in names}
    times, grid = [], {}
    for path in files:
        with netCDF4.Dataset(path) as ds:
            clock = ds["time"]
            moments = netCDF4.num2date(clock[:], clock.units, only_use_cftime_datetimes=False,
                                       only_use_python_datetimes=True)
            times.append(np.array([np.datetime64(m, "D") for m in np.atleast_1d(moments)]))
            grid["lat"], grid["lon"] = np.asarray(ds["latitude"][:]), np.asarray(ds["longitude"][:])
            level = next((k for k in ("ZAX", "depth", "LEV", "altitude") if k in ds.variables), None)
            grid["depth"] = None if level is None else np.abs(np.asarray(ds[level][:], "float64"))
            for name in names:
                parts[name].append(_values(ds[name]))
    if not times:
        return None
    time = np.concatenate(times)
    order = np.argsort(time)
    out = {"time": time[order], **grid}
    for name in names:
        out[name] = np.concatenate(parts[name])[order]
    return out


def temperature(folder: Path | None = None) -> tuple[str, dict] | None:
    """The first gridded temperature product that has been downloaded."""
    for dataset, variable in TEMPERATURE:
        found = read(dataset, (variable,), folder)
        if found is not None:
            found["temperature"] = found.pop(variable)
            return dataset, found
    return None
