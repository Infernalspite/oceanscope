"""Cut a piece of any field out as CF NetCDF or CSV."""

import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from oceandata.domain import load_domain
from oceantime import NOTICE

# variable -> (CF standard name, units)
CF = {
    "temperature": ("sea_water_potential_temperature", "degree_C"),
    "anomaly": (None, "degree_C"),
    "salinity": ("sea_water_practical_salinity", "1"),
    "sst": ("sea_surface_temperature", "degree_C"),
    "sss": ("sea_surface_salinity", "1"),
    "u": ("eastward_sea_water_velocity", "m s-1"),
    "v": ("northward_sea_water_velocity", "m s-1"),
    "sea_level": ("sea_surface_height_above_sea_level", "m"),
    "wind_u": ("eastward_wind", "m s-1"),
    "wind_v": ("northward_wind", "m s-1"),
    "mixed_layer": ("ocean_mixed_layer_thickness", "m"),
    "chlorophyll": ("mass_concentration_of_chlorophyll_a_in_sea_water", "mg m-3"),
    "chlorophyll_surface": ("mass_concentration_of_chlorophyll_a_in_sea_water", "mg m-3"),
}


def cube(get, days: np.ndarray, variable: str, source: str, depths=None, box=None) -> xr.Dataset:
    """`get(day)` returns (depth, lat, lon) or (lat, lon). `box` = (south, north, west, east)."""
    domain = load_domain()
    south, north, west, east = box or (domain.lat[0], domain.lat[-1], domain.lon[0], domain.lon[-1])
    rows = np.flatnonzero((domain.lat >= south) & (domain.lat <= north))
    columns = np.flatnonzero((domain.lon >= west) & (domain.lon <= east))
    if not rows.size or not columns.size:
        raise ValueError("the box holds no grid cell")
    used, fields = [], []
    for day in days:
        field = get(day)
        if field is None:
            continue
        used.append(day)
        fields.append(field[..., rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1])
    if not fields:
        raise LookupError("no data for those days")
    values = np.stack(fields)
    coords = {"time": np.array(used, "datetime64[ns]"), "lat": domain.lat[rows], "lon": domain.lon[columns]}
    dims = ["time", "lat", "lon"]
    if values.ndim == 4:
        levels = list(domain.depths_m)
        wanted = [levels.index(z) for z in depths] if depths else list(range(len(levels)))
        values = values[:, wanted]
        coords["depth"] = np.array([levels[k] for k in wanted], "float32")
        dims = ["time", "depth", "lat", "lon"]
    standard, units = CF.get(variable, (None, ""))
    attrs = {"units": units, "long_name": f"{variable.replace('_', ' ')} from {source}"}
    if standard:
        attrs["standard_name"] = standard
    ds = xr.Dataset({variable: (dims, values.astype("float32"), attrs)}, coords=coords)
    ds.lat.attrs = {"units": "degrees_north", "standard_name": "latitude", "axis": "Y"}
    ds.lon.attrs = {"units": "degrees_east", "standard_name": "longitude", "axis": "X"}
    if "depth" in ds.coords:
        ds.depth.attrs = {"units": "m", "standard_name": "depth", "positive": "down", "axis": "Z"}
    ds.time.attrs = {"standard_name": "time", "axis": "T"}
    ds.attrs = {"Conventions": "CF-1.8", "title": f"OceanScope {variable} ({source})", "source": source,
                "history": f"{datetime.now(UTC):%Y-%m-%dT%H:%MZ} extracted by OceanScope", "comment": NOTICE}
    return ds


def to_netcdf(ds: xr.Dataset) -> bytes:
    encoding = {name: {"zlib": True, "complevel": 4, "_FillValue": np.float32(9.96921e36)} for name in ds.data_vars}
    encoding["time"] = {"units": "days since 1950-01-01", "dtype": "float64"}
    # netCDF4 cannot write into memory through xarray, so go through a temporary file
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "extract.nc"
        ds.to_netcdf(path, engine="netcdf4", encoding=encoding)
        return path.read_bytes()


def to_csv(ds: xr.Dataset) -> str:
    """One row per value that exists, with its position, depth and day."""
    table: pd.DataFrame = ds.to_dataframe().dropna().reset_index()
    table["time"] = table.time.dt.strftime("%Y-%m-%d")
    return f"# {NOTICE}\n" + table.to_csv(index=False, float_format="%.4f")
